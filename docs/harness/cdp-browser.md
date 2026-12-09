---
title: CDP Browser
description: "Give a Pydantic AI agent a throwaway Chrome tab it drives with raw Chrome DevTools Protocol commands, best paired with Code Mode for scraping and page automation."
---

# CDP Browser

`CDPBrowser` gives an agent a Chrome tab driven with raw
[Chrome DevTools Protocol](https://chromedevtools.github.io/devtools-protocol/) (CDP) commands, through one
`browser_cdp` tool. Each run launches its own Chrome with a throwaway profile and closes it when the run ends.

Raw CDP is a low-level API: a click is several commands, and extracting data means evaluating JavaScript. Models do
best with it when they write code that calls `browser_cdp` in loops, so pair it with [Code Mode](code-mode.md). For
typed, one-action-per-call browsing, use [Playwright Browser](playwright.md) instead.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/cdp_browser/)

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

```mermaid
flowchart TB
    accTitle: CDP Browser: drive a throwaway Chrome tab with raw CDP commands
    accDescr: The model, directly or through a CodeMode script, calls browser_cdp on CDPBrowser with a CDP method and params and receives the command result, event, or screenshot. Commands outside allowed_methods, such as Browser.*, Target.*, Fetch.*, and Network.*, are refused with a retry. Allowed commands go to a Chrome tab running with a throwaway profile for the duration of the run. HTTP requests and WebSockets from the targets Chrome opens pass through the egress guard (CDP Fetch interception and local proxies), which lets allowed sites on the web through while refusing navigation and data requests to other domains (allowed_domains) and loopback, private, and metadata addresses (block_private_addresses).
    model(["model<br/>directly or via CodeMode"])
    tool["CDPBrowser()<br/>browser_cdp(method, params)"]:::capability
    disallowed["Browser.*, Target.*,<br/>Fetch.*, Network.* and<br/>other commands"]:::blocked
    chrome["Chrome tab<br/>throwaway profile,<br/>one per run"]:::external
    guard["egress guard<br/>CDP Fetch +<br/>local proxies"]:::capability
    web["allowed sites<br/>on the web"]:::external
    offdomain["navigation and<br/>data requests<br/>to other domains"]:::blocked
    private["loopback, private<br/>and metadata<br/>addresses"]:::blocked
    model <-->|"CDP command,<br/>result or screenshot"| tool
    tool -.-x|"allowed_methods"| disallowed
    tool <-->|"allowed CDP<br/>commands"| chrome
    chrome -->|"HTTP and<br/>WebSockets"| guard
    guard --> web
    guard -.-x|"allowed_domains"| offdomain
    guard -.-x|"block_private_addresses"| private
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Installation

The `cdp-browser` extra pulls in the websocket client. Chrome or Chromium is a separate install:

```bash
pip/uv-add "pydantic-ai-harness[cdp-browser]"
```

The capability finds Chrome in the usual install locations, or at `CHROME_PATH`. Pass `chrome_path` to choose the
binary yourself.

## Usage

```python {test="skip - drives a local Chrome browser"}
from pydantic_ai import Agent
from pydantic_ai_harness import CDPBrowser, CodeMode

agent = Agent('{{ anthropic:medium }}', capabilities=[CDPBrowser(), CodeMode()])
result = agent.run_sync('List the titles of the books in the Mystery category on books.toscrape.com.')
print(result.output)
```

`CDPBrowser` is a [capability](../capabilities/overview.md): it registers the `browser_cdp` tool, adds short
instructions on extracting data with `Runtime.evaluate`, and owns the Chrome process for the run.

## The tool

`browser_cdp(method, params, wait_for_event, timeout)` sends one CDP command to the tab and returns its result.
With `wait_for_event`, such as `'Page.loadEventFired'`, it waits for that event after the command and returns
`{'result': ..., 'event': ...}`. `timeout` (30 seconds by default) bounds the command and the event together.

- Only the commands in `allowed_methods` can be sent; anything else is a retry naming the allowed ones. The
  defaults, `DEFAULT_ALLOWED_CDP_METHODS`, read and interact with the page through `Page`, `Runtime`, `DOM` and
  `Input` commands. They leave out `Browser.*` and `Target.*`, which reach beyond the tab, `Fetch.*` and
  `Network.*`, which could lift the egress guard, and `FILE_UPLOAD_CDP_METHODS`, the commands for file uploads
  (`DOM.setFileInputFiles` sets a file input, `Page.setInterceptFileChooserDialog` intercepts the file chooser so one
  can be set, `Input.dispatchDragEvent` drops files): a page can send an uploaded file anywhere it may reach. Add those
  to `allowed_methods` to allow uploads, and check each call before it runs with `await uploads_outside(method, params,
  root=root)`, which returns an `OutsideUpload` (the path as written, and the file Chrome would read) for each file from
  outside `root`. It follows symlinks, retries relative paths (Chrome resolves them against its host process's
  directory) and paths holding a NUL, and counts a network path as outside without resolving it, since that would
  contact its server.
- `Page.navigate` only opens `http://` and `https://` URLs, and a URL the egress policy refuses is a retry that
  names the reason.
- `Page.captureScreenshot` returns the image as image content, so a vision model sees the page rather than a base64
  string. A capture over 5 MB comes back as an error asking for a smaller one.
- A command that does not answer in time is a retry. The page's running script is stopped with
  `Runtime.terminateExecution` first, so a page stuck in `while (true) {}` answers the next command.
- A protocol error, such as an unknown node id, is a retry carrying Chrome's message.
- Page dialogs (`alert`, `confirm`, `prompt`) are dismissed as they open, since an open dialog blocks every
  command. A `beforeunload` prompt is accepted, so the navigation that raised it goes through.
- Downloads are denied.
- Results come back whole. Under Code Mode they stay in the script; without it, add
  [Tool Output Limits](tool-output-limits.md) to cap what reaches the model.

To allow uploads only from a workspace, refuse other files in a `before_tool_execute` hook (or raise
`ApprovalRequired` instead, to let a person decide):

```python {title="cdp_browser_uploads.py"}
from pathlib import Path

from pydantic_ai import Agent, ModelRetry, RunContext, ToolDefinition
from pydantic_ai.capabilities import Hooks, ValidatedToolArgs
from pydantic_ai.messages import ToolCallPart
from pydantic_ai_harness import CDPBrowser
from pydantic_ai_harness.cdp_browser import DEFAULT_ALLOWED_CDP_METHODS, FILE_UPLOAD_CDP_METHODS, uploads_outside

hooks = Hooks()


@hooks.on.before_tool_execute(tools=['browser_cdp'])
async def workspace_uploads_only(
    ctx: RunContext, *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
) -> ValidatedToolArgs:
    if outside := await uploads_outside(str(args.get('method')), args.get('params'), root=Path('workspace')):
        raise ModelRetry(f'Upload only files from the workspace, not {", ".join(u.written for u in outside)}')
    return args


browser = CDPBrowser(allowed_methods=(*DEFAULT_ALLOWED_CDP_METHODS, *FILE_UPLOAD_CDP_METHODS))
agent = Agent('{{ anthropic:medium }}', capabilities=[browser, hooks])
```

The tool allows three retries in a row, since CDP mistakes are common and the model corrects them from the message.

## Options

| Option | Default | Purpose |
|---|---|---|
| `headless` | `True` | Run Chrome without a window. A headed run shares the desktop's clipboard, and the model can paste from it. |
| `chrome_path` | `None` | The Chrome or Chromium binary. `None` reads `CHROME_PATH`, then searches the usual install locations. Do not use `chrome-headless-shell`, which keeps network prediction on (see [Egress](#egress-and-ssrf)). |
| `chrome_sandbox` | `True` | Run Chrome with its renderer sandbox. Turn it off only where the sandbox cannot start (see [Limitations](#limitations)). |
| `allowed_methods` | `DEFAULT_ALLOWED_CDP_METHODS` | The CDP commands the model may send. |
| `allowed_domains` | `None` | Egress allowlist for navigation and data requests; `None` allows every public host (see [Egress](#egress-and-ssrf)). |
| `block_private_addresses` | `True` | Refuse private, loopback, link-local and other reserved addresses, written as an IP or reached through a hostname that resolves to one. |
| `policy` | `None` | Full `EgressPolicy`, for rules the two shorthands cannot express. Mutually exclusive with them. |
| `overlay` | `False` | Draw a cursor and labelled box on each action for a viewer; requires `headless=False` (see [Overlay](#overlay)). |
| `driver` | `None` | Decision model or `CDPDriver` that adds `browser_drive` (see [Driving toward a goal](#driving-toward-a-goal)). |
| `session_scope` | `'run'` | `'agent'` keeps one Chrome across the agent's runs (see [Session reuse](#session-reuse)). |

## Driving toward a goal

Pass `driver` a decision model (or a `CDPDriver` to configure its models and limits) to add
`browser_drive(goal, url, max_steps)` next to `browser_cdp`:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import CDPBrowser, CDPDriver

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[CDPBrowser(driver=CDPDriver('system-one:nimble', max_steps=15))],
)
```

Each step reads visible page text and interactive controls, and the decision model picks one action: click, type, choose
an option, scroll, press Enter, or stop (`done` or `stuck`). Actions run over CDP on the same tab and egress policy as
`browser_cdp`; `browser_cdp` waits while `browser_drive` runs. A `url` argument gets the same navigation check as
`Page.navigate`.

`browser_drive` sends a fixed command set regardless of `allowed_methods`: `Page.getFrameTree`,
`Page.createIsolatedWorld`, `Page.navigate`, `Page.stopLoading`, `Page.handleJavaScriptDialog`,
`Runtime.callFunctionOn`, `Runtime.terminateExecution`, `Input.dispatchMouseEvent`, `Input.dispatchKeyEvent`, and
`Input.insertText`. Its models choose only among actions those commands implement.

A language model is called only to write the text for a field, and to pick between close candidates when the decision
model is unsure (top probability under `tiebreak_below`, default `0.5`, or a lead over the runner-up under
`tiebreak_margin`, default `0.2`; calibrate both for your decision model). `text_model` and `tiebreak_model` default to
the run's model with its model settings. During a drive, `alert` is accepted, the decision model answers `confirm` and
`beforeunload`, and other dialogs are dismissed.

`browser_drive` returns a report with its status (`done`, `stuck`, `max_steps`, or `error`), steps taken, and page text
cut to `max_page_chars`. Unclickable or unfillable controls are noted and the drive continues. Browser or model errors
return an `error` report; a `UserError` (such as an unknown model name) fails the run. `CDPDriver.max_steps` (1 to 40)
caps every call (the model can ask for fewer steps, not more). Every model request counts toward run usage and request
limits; the drive stops as `stuck` when the limit leaves no room for another request plus the outer model's request to
read the report.

Page text and control labels are untrusted. Instructions tell driver models to treat them as data, but a page can still
influence what they pick.

## Overlay

`overlay=True` injects a page script that moves a cursor to each action, draws a labelled box around the element, and
pauses briefly for a viewer. It requires `headless=False` (headless raises `UserError`) and hides during
`Page.captureScreenshot` so screenshots stay clean. Because it runs in the page, page scripts can see it. The overlay
sends its own commands regardless of `allowed_methods`: `Page.addScriptToEvaluateOnNewDocument`, `Runtime.evaluate`, and
`DOM.getContentQuads`.

## Two of them

`CDPBrowser` declares the default `id` `'cdp_browser'`. Two `CDPBrowser`s on one agent that share it are one
browser stated twice: they become one when they agree, and the agent raises a `UserError` when it's built if they
differ, since merging them could widen the commands or the egress one of them was given. To keep two, give each its
own `id` and wrap them in [PrefixTools](../capabilities/prefix-tools.md), since both register `browser_cdp`.

## Egress and SSRF

`CDPBrowser` takes the same egress settings as [Playwright Browser](playwright.md#egress-and-ssrf), and the same
`EgressPolicy` object. By default every public host is reachable, and private, loopback, link-local and other
reserved addresses are refused, including `169.254.169.254`, the cloud metadata endpoint. A hostname is resolved
first, so a name pointing at one of those addresses is refused too, as is one whose lookup does not answer within
two seconds.

`allowed_domains` limits top-level navigation and the requests page scripts use to move data (`fetch`, XHR,
EventSource, `sendBeacon`, WebSocket) to the listed hosts and their subdomains. Passive subresources and sub-frame documents
stay reachable, so a permitted page keeps its assets and its identity-provider frames. The private-address block
applies to every request. For a denylist, apex-only matching or other kinds of request, pass an `EgressPolicy`:

```python
from pydantic_ai_harness.cdp_browser import CDPBrowser, EgressPolicy

browser = CDPBrowser(policy=EgressPolicy(allowed_domains=['example.com'], blocked_domains=['ads.example.com']))
```

The guard sits in Chrome itself. Every target Chrome opens, the tab and its out-of-process frames, popups and
workers, is held until CDP's `Fetch` interception is on for it, and each request it makes is paused until the
policy allows or refuses it. That covers navigations a page script starts and requests the page makes on its own,
not only `Page.navigate`. A refused request fails with `net::ERR_BLOCKED_BY_CLIENT`, and pages cannot register
service workers. A target whose requests cannot be intercepted is never resumed, so it makes none.

With the private-address block on, Chrome also sends its `http` and `https` connections through a local SOCKS5
proxy, so it does not resolve names itself. The proxy resolves each name, reusing the answer the guard looked up,
and connects only to addresses that pass the block, so a record that changes between the guard's lookup and the
connection (DNS rebinding) cannot reach a private address. A connection it refuses fails with
`net::ERR_SOCKS_CONNECTION_FAILED`. The proxy applies the address block alone: Chrome shares one connection between
requests of different kinds to a host, so the domain lists stay with the guard, which sees each request. It checks
every name it connects to, whatever `resolved_kinds` holds, and a custom `EgressPolicy.refuse` that admits a private
address does not reach it over `http` or `https`; set `block_private_addresses=False` for that.

Chrome sends some requests outside any page, where `Fetch` interception does not see them, so `CDPBrowser` turns off
the features that send them in the Chrome it launches, whatever the policy: FedCM, the Reporting API, Network Error
Logging, Web Payments, and network prediction, which covers prefetch, prerender and preconnect. A
`<link rel="prefetch">` still loads, and the egress policy applies to it as to other requests. Pages that rely on the
turned-off features, such as a FedCM sign-in or a `PaymentRequest` checkout, do not work. Network prediction is turned
off by a profile preference that `chrome-headless-shell` does not read, so there a page's prefetch or prerender can
reach a host the policy refuses. Use Chrome or Chromium.

What the guard does not cover:

- Speculative connections: Chrome can open a TCP connection to a host the domain lists refuse before the request is
  refused, without sending it. With the private-address block off, that includes private addresses.
- 103 Early Hints: a permitted server's `103 Early Hints` response can make Chrome send a preload request, or open a
  connection, to a host the policy refuses. The guard does not see it. To block it, enforce egress at the network
  level.
- Traffic other than HTTP requests and WebSockets: block it with an egress firewall.

Set `allowed_domains` when the agent acts on untrusted input, and run it on a network where these gaps are
acceptable.

### WebSockets

`Fetch` interception does not pause WebSocket handshakes, so Chrome sends every WebSocket to a local proxy of its
own. That proxy applies the whole policy to the socket's host and port, and connects to the addresses it checked. A
socket it refuses fails to connect. A custom `EgressPolicy.refuse` sees the socket as
`ws://host:port/`, without its real scheme or path. Chrome's own proxy settings are replaced, so a system proxy is
not used.

## Lifecycle

With `defer_loading=False` (default), Chrome launches at run start before the first model request and fails the run if
it cannot start; unlike Playwright Browser, runs that never call the tool still launch Chrome. With
`defer_loading=True`, Chrome launches lazily on the first `browser_cdp` call, so runs that never load or use the
capability start no browser, and a launch failure is returned to the model as a retry instead of failing the run. In
`'run'` scope (the default), in both modes, when the run ends, Chrome is asked to close, its process group is killed,
and its profile directory is removed once Chrome's processes release it. Concurrent runs each get their own Chrome; for
`'agent'` scope see [Session reuse](#session-reuse).

If Chrome's DevTools connection is lost, Chrome is killed at once in either scope, since its paused requests would
otherwise resume without the egress guard.

An agent with a durability capability (such as [Temporal](../durable_execution/temporal.md)'s `TemporalDurability`) is
rejected at construction, and so is wrapping the agent in a deprecated wrapper agent such as `TemporalAgent`: a live
browser cannot survive activity replay or a worker restart.

## Session reuse

`session_scope` controls how long a Chrome lives:

- `'run'` (the default): each run launches its own Chrome and closes it when the run ends.
- `'agent'`: every run of the agent, concurrent ones included, shares one Chrome and its tab, sign-ins and page state,
  one command at a time, until `aclose()` is called or the capability's `async with` block ends. A Chrome that exits,
  such as a window someone closed, is relaunched by the next call, which asks the model to retry since its page is
  gone. (In `'run'` scope, calls after Chrome exits fail.) Closing is final, as for `BrowserUse`: a run started later
  raises, even if none had started Chrome, and runs already in progress keep Chrome until the last of them ends. As
  every run shares the sign-ins, a page one run visits can act on accounts another signed in to, so use `'agent'` scope
  on an agent that serves a single user.

```python {test="skip - drives a local Chrome browser"}
from pydantic_ai import Agent
from pydantic_ai_harness import CDPBrowser


async def main():
    async with CDPBrowser(session_scope='agent') as browser:
        agent = Agent('{{ anthropic:medium }}', capabilities=[browser])
        first = await agent.run('Sign in to app.example.com with the test account.')
        await agent.run('Now open the latest report.', message_history=first.all_messages())
```

## Choosing a browser capability

| Capability | What the model gets | Best with |
|---|---|---|
| CDP Browser | A `browser_cdp` tool for raw CDP commands, plus `browser_drive` for goal-level steps when `driver` is set | Code Mode, which calls the tool from Python |
| [Playwright Browser](playwright.md) | 18 typed tools: navigate, snapshot, click, type, screenshot, and more | Direct tool calls, one action per call |
| [Browser Use](browser-use.md) | One `browse_web` tool that hands a goal to a browser-use agent | Open-ended tasks the host model should not drive step by step |

A benchmark run on 2026-11-23 compared the raw-CDP approach, Playwright Browser, and browser-use's own agent loop:

| Harness | Score | Pass rate | Cost per run | Median time | Mean input tokens |
|---|---|---|---|---|---|
| Raw CDP under Code Mode | 0.99 | 97% | $0.036 | 39s | 116k |
| browser-use agent loop | 0.98 | 97% | $0.042 | 56s | 134k |
| Playwright Browser under Code Mode | 0.99 | 99% | $0.050 | 54s | 207k |

The three were equally accurate: the gap between them is within the 2 to 4 point spread between repeats. The
raw-CDP harness was the cheapest and the fastest, and read about 44% fewer input tokens than Playwright Browser.

How it was run: 270 runs, the three harnesses on 15 scraping tasks (5 easy, 10 hard ones that ask for full datasets
as files) with three models, DeepSeek V4.1 Flash, GPT-6.1 Terra and GPT-6.1 Sol, twice each. The raw-CDP harness
was the `browser_cdp` tool this capability was ported from, with the same instructions. Playwright Browser ran under
Code Mode too, with the same instructions minus the CDP advice, so only the browser tools differed. browser-use ran
its own loop, not this package's [Browser Use](browser-use.md) capability. Claude Opus 5.5 graded each run against
answers computed without a browser, giving a score from 0 to 1 with partial credit; the pass rate is the share of
runs it graded fully correct. Cost comes from each run's token counts priced with
[genai-prices](https://github.com/pydantic/genai-prices), the same way for every harness.

## Limitations

- `chrome_sandbox=True` needs a sandbox Chrome can start. Where it cannot, such as a container without the kernel
  privileges it needs, or a Linux host that restricts unprivileged user namespaces for a Chromium build without an
  AppArmor profile of its own, Chrome exits at launch with "No usable sandbox!". `chrome_sandbox=False` runs it
  without one, and a renderer exploit then runs with the agent's own access.
- There is one tab: the model cannot read a popup the page opens, though the egress guard covers it.
- Uploads and downloads are not available: downloads are denied, and the commands that take host file paths are
  left out of the defaults.
- On Windows, which has no process groups, teardown kills Chrome's own process only.
- The capability does not bound Chrome's memory or CPU use. Where that matters, run it under container or cgroup
  limits.
- Chrome's DevTools endpoint listens on a 127.0.0.1 port for the whole run (in `'agent'` scope, until `aclose()`) and
  takes no authentication. Any local process can drive the browser through it, outside `allowed_methods`, the egress
  policy and the download denial.
  Don't run it on a host shared with untrusted users, and don't give the same agent a tool that reaches the host's
  loopback, such as `Shell` on `BubblewrapWorkspace(network=True)`. The pipe transport is tracked in
  [#14329](https://github.com/pydantic/pydantic-ai/issues/14329).
- It cannot attach to a browser that is already running; that is tracked in
  [#14246](https://github.com/pydantic/pydantic-ai/issues/14246).

## Telemetry

`browser_cdp` adds no spans of its own: Core's tool-call spans record each `browser_cdp` call, with its arguments and result under the usual content settings. Requests the egress policy refuses get no span: Chrome reports them on its event stream outside any tool call, and a refused navigation already shows in its tool result as `net::ERR_BLOCKED_BY_CLIENT`.

Each `browser_drive` call is one `cdp_browser.drive` span, recording how it ended (`cdp_browser.drive.status`), the steps it took (`cdp_browser.drive.steps`) and its step limit (`cdp_browser.drive.max_steps`), plus the goal (`cdp_browser.drive.goal`) when the run includes content. The model runs it makes, named `cdp_driver`, `cdp_driver_text`, `cdp_driver_tiebreak` and `cdp_driver_dialog`, are agent runs inside that span. They use the instrumentation settings of the run that called `browser_drive`, including its tracer provider and `include_content`, since they read page text and write field values. A run without instrumentation leaves them untraced, whatever `Agent.instrument_all()` says.

Chrome launches when the run starts, even when the run never calls its tools, and closes when the run ends (see [Lifecycle](#lifecycle)). That launch is not traced.

## API reference

::: pydantic_ai_harness.cdp_browser.CDPBrowser

::: pydantic_ai_harness.cdp_browser.CDPDriver

::: pydantic_ai_harness.cdp_browser.CDPBrowserToolset
