---
title: CDP Browser
description: "Give a Pydantic AI agent a throwaway Chrome tab it drives with raw Chrome DevTools Protocol commands, best paired with Code Mode for scraping and page automation."
---

# CDP Browser

`CDPBrowser` gives an agent a Chrome tab driven with raw
[Chrome DevTools Protocol](https://chromedevtools.github.io/devtools-protocol/) (CDP) commands, through one
`browser_cdp` tool. Each run launches its own Chrome with a throwaway profile and closes it when the run ends, unless
you name a profile to keep (see [Keeping a profile](#keeping-a-profile)).

Raw CDP is a low-level API: a click is several commands, and extracting data means evaluating JavaScript. Models do
best with it when they write code that calls `browser_cdp` in loops, so pair it with [Code Mode](code-mode.md). For
typed, one-action-per-call browsing, use [Playwright Browser](playwright.md) instead.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/cdp_browser/)

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

```mermaid
flowchart TB
    accTitle: CDP Browser: drive a throwaway Chrome tab with raw CDP commands
    accDescr: The model, directly or through a CodeMode script, calls browser_cdp on CDPBrowser with a CDP method and params and receives the command result, event, or screenshot. Commands outside allowed_methods, such as Browser.*, Target.*, Fetch.*, and Network.*, are refused with a retry. Allowed commands go to a Chrome tab running with a throwaway profile for the duration of the run. Every HTTP request and WebSocket from Chrome passes through the egress guard (CDP Fetch interception and local WebSocket proxy), which lets allowed sites on the web through while refusing navigation and data requests to other domains (allowed_domains) and loopback, private, and metadata addresses (block_private_addresses).
    model(["model<br/>directly or via CodeMode"])
    tool["CDPBrowser()<br/>browser_cdp(method, params)"]:::capability
    disallowed["Browser.*, Target.*,<br/>Fetch.*, Network.* and<br/>other commands"]:::blocked
    chrome["Chrome tab<br/>throwaway profile,<br/>one per run"]:::external
    guard["egress guard<br/>CDP Fetch +<br/>WebSocket proxy"]:::capability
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

```python {test="skip"}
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
  `Network.*`, which could lift the egress guard, and `DOM.setFileInputFiles` and `Input.dispatchDragEvent`,
  which take host file paths.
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
- With `allow_headless_override` or `allow_keep_open`, it also takes `headless` or `keep_open` (see
  [Showing the window and keeping it open](#showing-the-window-and-keeping-it-open)).
- Results come back whole. Under Code Mode they stay in the script; without it, add
  [Tool Output Limits](tool-output-limits.md) to cap what reaches the model.

The tool allows three retries in a row, since CDP mistakes are common and the model corrects them from the message.

## Options

| Option | Default | Purpose |
|---|---|---|
| `headless` | `True` | Run Chrome without a window. A headed run shares the desktop's clipboard, and the model can paste from it. |
| `allow_headless_override` | `False` | Let the model pass `headless` to a tool call to show or hide the window (see [Showing the window and keeping it open](#showing-the-window-and-keeping-it-open)). |
| `allow_keep_open` | `False` | Let the model pass `keep_open=True` to reopen its page's site in a plain window when the run ends; needs `user_data_dir`. |
| `chrome_path` | `None` | The Chrome or Chromium binary. `None` reads `CHROME_PATH`, then searches the usual install locations. |
| `chrome_sandbox` | `True` | Run Chrome with its renderer sandbox. Turn it off only where the sandbox cannot start (see [Limitations](#limitations)). |
| `user_data_dir` | `None` | A Chrome profile directory to use and keep across runs; `None` gives each run a throwaway one (see [Keeping a profile](#keeping-a-profile)). |
| `extra_args` | `()` | More Chrome flags, added after the ones `CDPBrowser` always passes. Flags it sets itself, such as `--proxy-server`, `--user-data-dir` or `--disable-features`, flags that open pages or leave the profile, such as `--app` or `--incognito`, and anything not starting with `--` raise `UserError`. |
| `allowed_methods` | `DEFAULT_ALLOWED_CDP_METHODS` | The CDP commands the model may send. |
| `allowed_domains` | `None` | Egress allowlist for navigation and data requests; `None` allows every public host (see [Egress](#egress-and-ssrf)). |
| `block_private_addresses` | `True` | Refuse private, loopback, link-local and other reserved addresses, written as an IP or reached through a hostname that resolves to one. |
| `policy` | `None` | Full `EgressPolicy`, for rules the two shorthands cannot express. Mutually exclusive with them. |
| `overlay` | `False` | Show a cursor and a labelled box where each command acts, for a person watching; needs `headless=False` (see [Overlay](#overlay)). |
| `driver` | `None` | A decision model, or a `CDPDriver`, that adds the `browser_drive` tool (see [Driving toward a goal](#driving-toward-a-goal)). |

## Driving toward a goal

Pass `driver` a decision model, or a `CDPDriver` to set its other models and limits, and the agent gets a second
tool, `browser_drive(goal, url, max_steps)`, next to `browser_cdp`:

```python {test="skip"}
from pydantic_ai import Agent
from pydantic_ai_harness import CDPBrowser, CDPDriver

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[CDPBrowser(driver=CDPDriver('system-one:nimble', max_steps=15))],
)
```

Each step reads the page's visible text and interactive controls, and the decision model picks one action: click, type
into a field, choose an option, scroll, press Enter, or stop as done or stuck. The action runs over CDP on the same tab,
under the same egress policy, as `browser_cdp`, and a `browser_cdp` call waits while a `browser_drive` is running. A
`url` passed to `browser_drive` gets the same navigation check as `Page.navigate` through `browser_cdp`.

`browser_drive` sends its own fixed set of commands whatever `allowed_methods` lists: `Page.getFrameTree`,
`Page.createIsolatedWorld`, `Page.navigate`, `Page.stopLoading`, `Page.handleJavaScriptDialog`,
`Runtime.callFunctionOn`, `Runtime.terminateExecution`, `Input.dispatchMouseEvent`, `Input.dispatchKeyEvent` and
`Input.insertText`. Its models choose only among the actions those commands implement.

A language model is asked only to write the text for a field, and to choose between close candidates when the decision
model reports it is unsure. `text_model` and `tiebreak_model` default to the run's own model, which then gets the run's
model settings. Unsure means the top choice's probability is under `tiebreak_below` (0.5), or leads the runner-up by
less than `tiebreak_margin` (0.2); calibrate both for the decision model you use. While `browser_drive` runs, an `alert`
is accepted, the decision model answers `confirm` and `beforeunload` dialogs, and any other dialog is dismissed.

`browser_drive` returns a report: how it ended (`done`, `stuck`, `max_steps` or `error`), the steps it took, and the
page text, cut to `max_page_chars`. A control it cannot click or fill is noted in the steps and the drive goes on. A
browser or model error ends it with an `error` report instead of failing the run, while a `UserError`, such as an
unknown model name, fails the run. `CDPDriver.max_steps` (1 to 40) caps every call: the model can ask for fewer steps,
not more. Every model request counts toward the run's usage and request limit, and the drive stops as `stuck` when the
limit leaves no room for another request plus the one the outer model needs to read the report.

Page text and control labels are untrusted. The driver's instructions tell its models to treat them as data, but a page
can still influence what they pick, as it can for any model that reads it.

## Overlay

`overlay=True` adds a script to every page of the tab that moves a cursor to where each command acts and draws a
labelled box around the element, pausing each interaction briefly so a person watching can follow it. It needs
`headless=False`: with a headless browser it raises `UserError`, since nobody could see it. It is hidden while
`Page.captureScreenshot` runs, so screenshots do not show it. The script runs in the page, so the page's own scripts can
see it. The overlay sends its own commands whatever `allowed_methods` lists: `Page.addScriptToEvaluateOnNewDocument`,
`Runtime.evaluate` and `DOM.getContentQuads`.

## Keeping a profile

`user_data_dir` names a profile directory that Chrome uses and keeps, so a site's cookies, sign-ins and storage carry
over from one run to the next. A missing directory is created readable by its owner only. The first run needs a new
or empty directory, which it marks as `CDPBrowser`'s; a directory that holds anything else, such as your own Chrome
profile, fails the run with a `RuntimeError`. Without it, each run gets a throwaway profile, removed when the run
ends.

```python
from pydantic_ai_harness.cdp_browser import CDPBrowser

browser = CDPBrowser(user_data_dir='~/.cache/my-agent/chrome-profile')
```

Chrome runs one process per profile. A run whose `user_data_dir` a running Chrome already uses, such as a
concurrent run of the same agent, opens a tab of its own in that Chrome and closes only that tab, and the popups it
opened, when it ends. It
finds the Chrome through the `DevToolsActivePort` file in the profile, and launches a new one when the file is
missing or nothing answers on its port. The shared Chrome keeps the launch options (`headless`, `chrome_path`,
`chrome_sandbox`, `extra_args`) and the WebSocket proxy of the run that started it, and closes when that run ends,
taking the other runs' tabs with it.

A run attaches only to a Chrome that `CDPBrowser` launched with the same egress settings, `chrome_sandbox`,
`headless` and `extra_args`, whose launching process is still running, since
the WebSocket proxy is the launching run's. The launch records them, with the Chrome's DevTools address, in
`pydantic-ai-cdp-browser.json` in the profile. Any other Chrome running on the profile, such as one a person
started, fails the run with a `RuntimeError`, as does a profile directory another user owns or can write to, or
one under a directory another user can change. A
`policy` subclass can refuse on state its fields do not show, so its Chrome is shared only with runs holding
the same policy object, in the same process. Each run on a kept profile drives a new tab of its own, never a tab
the profile restored.

A kept profile holds whatever the agent signed in to. Anyone who can read the directory can reuse those sessions,
so keep it private to the user the agent runs as.

Chrome runs with extensions turned off, since an extension's proxy setting would take precedence over the egress
guard's. Each launch resets the profile's site settings: permissions and their defaults, remembered approvals to open
desktop apps, and the pages to open at startup. It also removes the stored service workers (with the sites' offline
data and Background Fetch jobs), pending downloads and reports, and learned preconnects, whose requests Chrome
would send outside the egress guard. A linked sub-profile such as `Default` fails the run. Tabs also skip service
workers, which takes the `Network` domain, whose events can carry cookies, so `wait_for_event` then takes only events
of a domain `allowed_methods` has commands for.

## Showing the window and keeping it open

Two options hand a choice about the browser window to the model. Without them, the tools' schemas and instructions
leave these arguments out, and a call that passes one anyway is a retry.

- `allow_headless_override=True` adds `headless` to `browser_cdp` and `browser_drive`. `headless=False` shows the
  browser in a window, for example so a person can watch a drive, and `headless=True` hides it again. Switching
  closes Chrome and starts it again on a blank page, once calls already using the tab finish. A run that attached
  to another run's Chrome cannot switch. A window shares the desktop's clipboard, so this flag also lets the model,
  and any page text that steers it, paste from the clipboard and read what it pasted.
- `allow_keep_open=True` adds `keep_open` to both tools. Once a call passes `keep_open=True`, the run's Chrome closes
  as usual when the run ends, and a plain Chrome window then opens the site of the run's page on the same
  `user_data_dir`, so a person can use it, for example to sign in, and the next run keeps what they did there. It
  needs `user_data_dir`, and raises `UserError` without one.

```python
from pydantic_ai_harness.cdp_browser import CDPBrowser

browser = CDPBrowser(
    user_data_dir='~/.cache/my-agent/chrome-profile', allow_headless_override=True, allow_keep_open=True
)
```

That window is an ordinary Chrome for the person: it has no DevTools port, so no run can control or read it, and
none of the run's guards apply to it, nor to where the site sends it. It opens only the page's origin, since its URL
goes on Chrome's command line, which other local users can read, and only if the egress policy allows that URL, and
`about:blank` otherwise, and runs with Chrome's sandbox even under `chrome_sandbox=False`. While it is open it
holds the profile, so a run on the same `user_data_dir` fails until the person closes it. A run that attached to
another run's Chrome cannot keep it open.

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

What the guard does not cover:

- DNS rebinding on HTTP requests: Chrome resolves a name again before it connects, so a record that changes between
  the two lookups gets past the block.
- Speculative connections: Chrome can open a TCP connection to a refused host before the request is refused,
  without sending it.
- Traffic other than HTTP requests and WebSockets: block it with an egress firewall.

Set `allowed_domains` when the agent acts on untrusted input, and run it on a network where these gaps are
acceptable.

### WebSockets

`Fetch` interception does not pause WebSocket handshakes, so Chrome is launched with a local proxy that carries
every WebSocket and nothing else. The proxy applies the same policy to the socket's host and port, and connects to
the addresses it checked. A socket it refuses fails to connect. A custom `EgressPolicy.refuse` sees the socket as
`ws://host:port/`, without its real scheme or path. Chrome's own proxy settings are replaced, so a system proxy is
not used.

## Lifecycle

When eager (the default, `defer_loading=False`), Chrome launches when the run starts, before the first model request,
and the run fails if it cannot start; unlike Playwright Browser, an eager run that never calls the tool still launches
one. When deferred (`defer_loading=True`), Chrome launches lazily on the first `browser_cdp` call instead, so runs that
never load or use the capability start no browser, and a launch failure is returned to the model as a retry rather than
failing the run. In both modes, when the run ends, Chrome is asked to close, its process group is killed, and a
throwaway profile directory is removed once Chrome's processes release it. Concurrent runs each get their own
Chrome, unless they share a `user_data_dir` (see [Keeping a profile](#keeping-a-profile)).

An agent with a durability capability (such as [Temporal](../durable_execution/temporal.md)'s `TemporalDurability`) is
rejected at construction, and so is wrapping the agent in a deprecated wrapper agent such as `TemporalAgent`: a live
browser cannot survive activity replay or a worker restart.

`browser_cdp` adds no spans of its own: Core's tool-call spans record each `browser_cdp` call, with its arguments and
result under the usual content settings. Requests the egress policy refuses get no span: Chrome reports them on its
event stream outside any tool call, and a refused navigation already shows in its tool result as
`net::ERR_BLOCKED_BY_CLIENT`.

Each `browser_drive` call is one `cdp_browser.drive` span, recording how it ended (`cdp_browser.drive.status`), the
steps it took (`cdp_browser.drive.steps`) and its step limit (`cdp_browser.drive.max_steps`), plus the goal
(`cdp_browser.drive.goal`) when the run includes content. The model runs it makes, named `cdp_driver`,
`cdp_driver_text`, `cdp_driver_tiebreak` and `cdp_driver_dialog`, are agent runs inside that span. They use the
instrumentation settings of the run that called `browser_drive`, including its tracer provider and `include_content`,
since they read page text and write field values. A run without instrumentation leaves them untraced, whatever
`Agent.instrument_all()` says.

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
- Chrome's DevTools endpoint listens on a 127.0.0.1 port for the whole run and takes no authentication. Any local
  process can drive the browser through it, outside `allowed_methods`, the egress policy and the download denial.
  Don't run it on a host shared with untrusted users, and don't give the same agent a tool that reaches the host's
  loopback, such as `Shell` on `BubblewrapWorkspace(network=True)`. The pipe transport is tracked in
  [#14329](https://github.com/pydantic/pydantic-ai/issues/14329).
- It attaches to a running browser only when that Chrome uses the same `user_data_dir`; attaching to any other
  browser is tracked in [#14246](https://github.com/pydantic/pydantic-ai/issues/14246).
- Runs sharing a Chrome through `user_data_dir` each intercept the requests of every tab in it, the others' tabs
  included, and each answers dialogs on the others' tabs too. Give them the same egress settings.
  A run that attached loses its tab when the run that launched Chrome ends. The download denial is the launching
  run's setting, which Chrome keeps only while that run's connection is open.
- Runs sharing a Chrome are not isolated from each other: they share its cookies and storage, and a run's CDP
  commands can read pages in another run's tab, for example through DOM node ids. Give runs that must not see
  each other's pages separate `user_data_dir`s, or none.
- With `keep_open=True`, the window left for the person is outside the egress policy, and runs on its profile fail
  until it is closed (see [Showing the window and keeping it open](#showing-the-window-and-keeping-it-open)).
- On Windows, runs never attach to another run's Chrome: `CDPBrowser` cannot tell there whether the launching process is
  still running, so a second run on a profile in use fails instead. A `user_data_dir` there must be under the home
  folder, since Windows has no owner and mode bits to check that it is private.
- Runs in one process find or launch the Chrome on a profile one at a time. Runs in separate processes that start
  on the same idle profile at once can both launch one, and the second Chrome hands over to the first.

## API reference

::: pydantic_ai_harness.cdp_browser.CDPBrowser

::: pydantic_ai_harness.cdp_browser.CDPDriver

::: pydantic_ai_harness.cdp_browser.CDPBrowserToolset
