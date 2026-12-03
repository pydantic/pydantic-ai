---
title: CDP Browser
description: "Give a Pydantic AI agent a throwaway Chrome tab it drives with raw Chrome DevTools Protocol commands, best paired with Code Mode for scraping and page automation."
---

# CDP Browser

`CDPBrowser` gives an agent a Chrome tab driven with raw
[Chrome DevTools Protocol](https://chromedevtools.github.io/devtools-protocol/) (CDP) commands, through one
`browser_cdp` tool. Each run launches its own Chrome with a throwaway profile and closes it when the run ends.
It can also [attach to a browser that is already running](#attaching-to-a-running-browser), such as one a
managed-browser provider hosts, or drive a tab of
[your own browser](#your-own-browser-through-the-extension) through an extension.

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
- Results come back whole. Under Code Mode they stay in the script; without it, add
  [Tool Output Limits](tool-output-limits.md) to cap what reaches the model.

The tool allows three retries in a row, since CDP mistakes are common and the model corrects them from the message.

## Options

| Option | Default | Purpose |
|---|---|---|
| `headless` | `True` | Run Chrome without a window. A headed run shares the desktop's clipboard, and the model can paste from it. |
| `chrome_path` | `None` | The Chrome or Chromium binary. `None` reads `CHROME_PATH`, then searches the usual install locations. |
| `chrome_sandbox` | `True` | Run Chrome with its renderer sandbox. Turn it off only where the sandbox cannot start (see [Limitations](#limitations)). |
| `user_data_dir` | `None` | Persistent Chrome profile directory reused across launches (`--user-data-dir`). When `None`, each run uses a throwaway profile deleted on exit. |
| `cdp_url` | `None` | Attach to a Chrome already running at this CDP endpoint, or at the one a function of the run context returns, instead of launching one; see [Attaching to a running browser](#attaching-to-a-running-browser). |
| `cdp_context` | `'new'` | With `cdp_url`: `'new'` opens the tab in a browser context of its own, `'default'` in the browser's default context, with its sign-ins. |
| `extension` | `False` | Drive a tab of your everyday browser through the Pydantic AI Browser Control extension instead of launching one; see [Your own browser, through the extension](#your-own-browser-through-the-extension). |
| `allowed_methods` | `DEFAULT_ALLOWED_CDP_METHODS` | The CDP commands the model may send. |
| `allowed_domains` | `None` | Egress allowlist for navigation and data requests; `None` allows every public host (see [Egress](#egress-and-ssrf)). |
| `block_private_addresses` | `True` | Refuse private, loopback, link-local and other reserved addresses, written as an IP or reached through a hostname that resolves to one. |
| `policy` | `None` | Full `EgressPolicy`, for rules the two shorthands cannot express. Mutually exclusive with them. |
| `driver` | `None` | Optional decision model (e.g. `'system-one:nimble'`) or `CDPDriver(...)` config enabling the `drive` tool alongside `browser_cdp`. |

## Decision-model driver

Pass `driver` with a decision model (or `CDPDriver(...)`) to register a `drive(goal, url, max_steps)` tool alongside
`browser_cdp`:

```python {test="skip"}
from pydantic_ai import Agent
from pydantic_ai_harness import CDPBrowser, CDPDriver

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[CDPBrowser(driver=CDPDriver('system-one:nimble', max_steps=15))],
)
```

At each step, `drive` snapshots the page's visible text and interactive controls, asks the decision model to choose the
next action (`click`, `type`, `select`, `scroll`, `press_enter`, `done`, or `stuck`), and executes it over CDP. A
language model (`text_model`, defaulting to the outer run's model) is called only to compose text for input fields and
to break close ties when the decision model is uncertain. While `drive` is running, JS `alert` dialogs are accepted and
`confirm`/`beforeunload` dialogs are answered by the decision model.

The `drive` tool shares the same Chrome tab and egress policy as `browser_cdp`, so the agent can use `drive` for
multi-step navigation and forms and switch to `browser_cdp` for screenshots or exact JavaScript extraction.

## Attaching to a running browser

Set `cdp_url` to attach to a Chrome that is already running instead of launching one. It takes the browser's
websocket endpoint (`ws://` or `wss://`), or the `http(s)://` address of its DevTools server, whose `/json/version`
names that endpoint:

```python {test="skip"}
from pydantic_ai import Agent
from pydantic_ai_harness import CDPBrowser, CodeMode

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[CDPBrowser(cdp_url='http://localhost:9222'), CodeMode()],
)
```

Each run opens its own tab, closes it when the run ends, and disconnects. The browser keeps running: stopping it
is up to whoever started it. The endpoint can carry credentials, so it is left out of the capability's `repr` and
of error messages; keep it out of source control and logs yourself.

By default (`cdp_context='new'`) the tab opens in a browser context created for the run, with its own cookies and
storage, which is disposed of at the end. Only that context's tabs, frames and workers are put under the egress
guard and denied downloads. The browser's other tabs are left as they are.

Set `cdp_context='default'` to open the tab in the browser's default context instead. The agent then acts with the
sign-ins of the profile the browser runs on, so one prompt injection reaches every account signed in there: attach
to a browser dedicated to the agent, not your everyday one. In this mode every tab of the browser is under the
egress guard for the length of the run, and the browser's own download setting applies. Only the run's own tab is
closed at the end: a popup a page opened stays open in the browser.

The launch options (`chrome_path`, `user_data_dir`, `extra_args`, `allow_headless_override` and `allow_keep_open`)
raise a `UserError` when combined with `cdp_url`. `chrome_sandbox` does not apply, since the browser is already
running under its own, and `headless` only sets the `overlay` default.

The egress guard is weaker on an attached browser than on a launched one:

- WebSockets are not covered. The proxy that guards them is a launch flag, so a page in an attached browser can
  open a WebSocket to any host the browser can reach, whatever `allowed_domains` says.
- A hostname is checked against `block_private_addresses` by resolving it where the agent runs. A remote browser
  resolves it again on its own network, where the answer can differ.

### Provisioning a browser per run

Pass a function of the run context, sync or async, as `cdp_url` to create or resume a provider's browser for each
run. It is called once per run, before the browser is first needed, and an exception it raises ends the run. At
run end the capability only disconnects, so record what the function created on the run's deps, and stop it once
`agent.run` returns. A spec cannot carry a function, so `from_spec` takes only an endpoint string.

### Browser Use Cloud

[Browser Use Cloud](https://docs.browser-use.com/cloud/browser/quickstart) hosts Chrome browsers you reach over
CDP. Create one through its API from a `cdp_url` function, and stop it when the run is over:

```python {test="skip"}
import os
from dataclasses import dataclass, field

import httpx2

from pydantic_ai import Agent, RunContext
from pydantic_ai_harness import CDPBrowser, CodeMode

BROWSERS_URL = 'https://api.browser-use.com/api/v4/browsers'
HEADERS = {'X-Browser-Use-API-Key': os.environ['BROWSER_USE_API_KEY']}


@dataclass
class Deps:
    http: httpx2.AsyncClient
    browser_ids: list[str] = field(default_factory=list[str])


async def cloud_browser(ctx: RunContext[Deps]) -> str:
    response = await ctx.deps.http.post(BROWSERS_URL, headers=HEADERS, json={'timeout': 15})
    response.raise_for_status()
    browser = response.json()
    ctx.deps.browser_ids.append(browser['id'])
    return browser['cdpUrl']


agent = Agent(
    '{{ anthropic:medium }}',
    deps_type=Deps,
    capabilities=[CDPBrowser(cdp_url=cloud_browser, cdp_context='default'), CodeMode()],
)


async def main():
    async with httpx2.AsyncClient(timeout=60) as http:
        deps = Deps(http)
        try:
            result = await agent.run('What are the top three stories on news.ycombinator.com?', deps=deps)
            print(result.output)
        finally:
            for browser_id in deps.browser_ids:
                await http.patch(f'{BROWSERS_URL}/{browser_id}', headers=HEADERS, json={'action': 'stop'})
```

The example uses `cdp_context='default'` because Browser Use's own examples drive the browser's default context,
which is where a [profile](https://docs.browser-use.com/cloud/guides/authentication) passed as `profileId` loads its
sign-ins. The browser is created for the run, so no one else's sign-ins are in it. A cloud browser is billed until it is stopped or its `timeout` (in minutes) passes, whether or not
anything is connected to it.

## Your own browser, through the extension

Set `extension=True` to have the agent work in a tab of the browser you use every day, signed in as you. The
Pydantic AI Browser Control extension serves that browser's tabs over CDP, so it needs no remote debugging port,
no setting at `chrome://inspect`, and no approval for each connection. It works in Chrome, Chromium, Edge, Brave,
Arc and Vivaldi (version 125 or later) on macOS, Linux and Windows.

Install the Pydantic AI Browser Control extension from the Chrome Web Store, then register its relay, the program
the extension talks to, once:

```bash
python -m pydantic_ai_harness.cdp_browser install-relay
```

Click the extension's toolbar button to see whether it is connected, and how many agents are using it.

```python {test="skip"}
from pydantic_ai import Agent
from pydantic_ai_harness import CDPBrowser, CodeMode

agent = Agent('{{ anthropic:medium }}', capabilities=[CDPBrowser(extension=True), CodeMode()])
```

Each run opens its own tab in the browser's default context, closes it when the run ends, and disconnects. While
the tab is attached, the browser shows "Pydantic AI Browser Control started debugging this browser"; pressing
Cancel there detaches it, and the agent's commands then fail. `extension` cannot be combined with `cdp_url` or the
launch options, and a run fails when no browser with the extension is open.

Giving an agent your browser lets it act as you: it holds every sign-in of that browser, so one prompt injection
reaches every account signed in there. The egress policy is still applied, but through the extension it has gaps
that cannot be closed, so do not rely on `allowed_domains` or `block_private_addresses` to contain the agent here.
If you need to give an agent safe access to a browser, use a standalone Chrome, which is what `CDPBrowser` launches
by default, or better, a hosted one such as [Browser Use Cloud](#browser-use-cloud).

What the egress policy does not cover through the extension:

- A tab the agent's tab opens is put under the guard once it exists, so it can make requests first. Over its own
  debugging port Chrome holds a new tab until it is guarded; an extension cannot. It is closed when the run ends.
- Shared workers, and service workers a site registered before the run, are not under the guard. The tab, its
  frames and its dedicated workers are.
- WebSockets are not covered, and a hostname is resolved where the agent runs, as on a browser attached with
  `cdp_url`. Here the two are the same machine.
- The browser's other tabs are left as they are, and its own download setting applies.

### How the extension connects

```text
agent --CDP over WebSocket--> relay --native messaging (stdio)--> extension --chrome.debugger--> tab
```

- An extension can only start a program that a manifest outside the browser names. `install-relay` copies
  the relay to `~/.local/state/browser-agent/` (`%LOCALAPPDATA%\browser-agent` on Windows),
  writes a wrapper that runs the relay with a Python outside any virtual environment, and writes the manifest
  into each browser's `NativeMessagingHosts` directory, or its registry key on Windows. No admin rights are
  needed. The manifest allows only this extension's id. `--browser chrome` registers with
  that browser alone instead of every one found, `--browser-dir` with a browser the command does
  not know, or one started with `--user-data-dir`; `--python` chooses the Python that runs the relay. Run it again
  after an upgrade to update the relay, and `uninstall-relay` to remove what it wrote.
- The browser starts the relay when the extension connects, and it runs until the browser quits. It uses only the
  standard library. It listens on `127.0.0.1` on a random port, and writes the port and a random token to a file
  in the state directory that only you can read; `CDPBrowser(extension=True)` reads it. A connection with the wrong
  token, or with an `Origin` header (every web page's has one), is refused. Any program running as you can read the
  file and drive the browser, outside `allowed_methods` and the egress policy.
- The extension passes each agent's commands to its tab with `chrome.debugger`, and the tab's events back.
  Extensions cannot use most `Target.*` commands, so the ones `CDPBrowser` sends to the browser are emulated with
  `chrome.tabs`.

Its limits:

- A command larger than 1 MB, such as a `Runtime.evaluate` with a very long expression, fails: native messaging
  caps what the browser accepts. Results and events can be up to 64 MiB.
- `chrome://` pages, other extensions' pages and the Chrome Web Store cannot be attached to.
- Snap and Flatpak browsers on Linux cannot start the relay, as their sandbox does not allow it.
- On macOS, run `install-relay` at the Mac, not over SSH: macOS can refuse writes into the browsers'
  directories in `~/Library/Application Support` from an SSH session. Afterwards, agents over SSH work.
- The extension's source is in [`browser-extension/`](https://github.com/pydantic/pydantic-ai/tree/main/browser-extension)
  in the repository, which can be loaded unpacked at `chrome://extensions` to work on it.

The relay logs to `cdp-relay.log` in the state directory.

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
failing the run. In both modes, when the run ends, Chrome is asked to close, its process group is killed, and its
profile directory is removed once Chrome's processes release it. Concurrent runs each get their own Chrome.

With `cdp_url` nothing is launched: the run connects at the same point, a failed connection fails the run or is a
retry in the same way, and at the end the run's tab or browser context is closed and the connection dropped.

An agent with a durability capability (such as [Temporal](../durable_execution/temporal.md)'s `TemporalDurability`) is
rejected at construction, and so is wrapping the agent in a deprecated wrapper agent such as `TemporalAgent`: a live
browser cannot survive activity replay or a worker restart.

`CDPBrowser` emits no spans of its own. Core's tool-call spans record each `browser_cdp` call, with its arguments and
result under the usual content settings. Requests the egress policy refuses get no span: Chrome reports them on its
event stream outside any tool call, and a refused navigation already shows in its tool result as
`net::ERR_BLOCKED_BY_CLIENT`.

## Choosing a browser capability

| Capability | What the model gets | Best with |
|---|---|---|
| CDP Browser | One `browser_cdp` tool that sends raw CDP commands | Code Mode, which calls the tool from Python |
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
- On a browser attached with `cdp_url`, WebSockets are outside the egress guard; see
  [Attaching to a running browser](#attaching-to-a-running-browser).
- With `extension=True` the agent acts as you, and the egress policy has gaps that cannot be closed: a tab the
  agent's tab opens can make requests before the guard reaches it, and shared workers are outside it. See
  [Your own browser, through the extension](#your-own-browser-through-the-extension).

## API reference

::: pydantic_ai_harness.cdp_browser.CDPBrowser

::: pydantic_ai_harness.cdp_browser.CDPDriver

::: pydantic_ai_harness.cdp_browser.CDPBrowserToolset
