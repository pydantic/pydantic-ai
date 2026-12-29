---
description: "Every network request Pydantic AI makes on its own, such as the version check and web chat downloads: when it runs, what it sends and how to turn it off."
---

# Network Requests

This page lists every request Pydantic AI makes on its own initiative, what each one carries, and how to turn it off. It doesn't cover the requests you configure: to model providers, MCP servers, or the services your tools and capabilities call.

## The version check

So that you hear when a new release is out, Pydantic AI checks for one while you're developing and shows what it finds in its [banner](logfire.md#the-first-run-banner):

```text
pydantic-ai v2.80.1 • Python 3.13.11
  update available: pydantic-ai v2.81.0
```

The version check is not telemetry. It downloads one public file listing the latest release of each Pydantic package, the same file for everyone, and sends nothing about what you do with Pydantic AI: no identifier of you or your machine, and no models, prompts, tools, paths, or anything else from your code or your machine beyond the [`User-Agent`](#what-the-request-contains) below. Pydantic counts those `User-Agent`s in aggregate, to learn which versions, Python versions, and platforms Pydantic AI runs on. It also records the network each request comes from (its autonomous system number, the network operator's name, and the country), to learn which organizations use Pydantic AI.

### When it runs

The check only runs where a banner is shown, which in practice means on a developer's machine:

- **At a terminal or for a coding agent**: the banner is shown when `stderr` is a terminal, or when a coding agent such as Claude Code or Codex is running the process and reads back what it writes.
- **Never in CI, tests, or production**: there's no banner, and so no check, when `CI` is set, under `pytest`, once [instrumentation](logfire.md) is configured (except in `clai`, whose banner stays), or when `stderr` isn't a terminal and no coding agent is detected. A deployed service, and a Docker container started without `-t` (no TTY), therefore never make the request. A run that an installed package starts by calling the agent itself doesn't show the banner either, so a library or platform built on Pydantic AI doesn't make the request for its users.
- **Not on the first banner**: the first banner only announces the check and says how to turn it off. The request is made from the next banner on, at most once every 24 hours per user cache directory, and a newer release it finds is shown in the banner after that. A container started with a fresh home directory every time, even with a terminal attached, therefore never makes the request.

The request is made in a background thread with a 5 second timeout, and never delays or fails an agent run.

[Pax](harness/pax.md), the coding agent for your terminal, uses the same check for the update status in its status row and **About Pax** menu when it's installed with `uv tool`, under the same limits: only after a banner has announced the check, and only when no banner or Pax made it in the last 24 hours, so one request per user cache directory per day covers both. Pax doesn't show Pydantic AI's banner, so its own launch banner shows the same announcement on its first run. Pax's other update lookups, including every `/update` and `pax update` install, ask PyPI (or, on its `main` update channel, GitHub) directly. With the check turned off, Pax never looks for an update on its own, and asks PyPI or GitHub only when you run `/update` or `pax update`, or open **About Pax** (**Settings > About** in the web UI).

### What the request contains

The request is a `GET` of `https://info.pydantic.dev/versions.json`, with no query parameters or body. Its only header of its own is a pip-style `User-Agent`, for example:

```text
pydantic-ai/{version} (CPython {python_version}; Linux; x86_64) pydantic-ai-harness/{version} genai-prices/{version} pydantic-ai-pax/{version} installer/uv-tool agent/claude-code
```

It contains:

- the installed Pydantic AI version;
- the Python implementation (such as `CPython` or `PyPy`) and version, the operating system, and the machine architecture;
- the installed Pydantic AI Harness, `genai-prices`, and Pax versions, for those that are installed;
- how Pydantic AI was installed, when the install records it: `pip`, `uv`, `uvx`, or `uv-tool` for `uv tool install`; and
- when a coding agent is detected, its name when it's one Pydantic AI recognizes, or the generic `agent` otherwise. A name provided through the environment that Pydantic AI doesn't recognize is never sent. Pax's own update check reports `agent/pax`, even when another coding agent launched Pax.

The response is cached in `pydantic-ai/version-check.json` under the user cache directory: `$XDG_CACHE_HOME` or `~/.cache` on POSIX, and `%LOCALAPPDATA%` or `~/AppData/Local` on Windows. The file holds when the last check was made and the latest versions it found, and is never sent anywhere.

### Turning the version check off {#turning-the-version-check-off}

Set `PYDANTIC_AI_NO_VERSION_CHECK` to any value (for example, `PYDANTIC_AI_NO_VERSION_CHECK=1`) to turn the check off without hiding the banner. A non-empty `DO_NOT_TRACK` value other than `0` or `false` also turns it off. Anything that keeps the banner from being shown, such as `PYDANTIC_AI_NO_BANNER`, also keeps the check from running: see [the first-run banner](logfire.md#the-first-run-banner).

## Pydantic AI Harness and Pax

Pydantic AI Harness makes no requests of its own (the version check only reports its version): each capability contacts only the service it's for, once you add it to an agent. Two go a step further than their names might suggest. [`PydanticAIDocs`](harness/pydantic-ai-docs.md#resolution-order) fetches a page from the Pydantic AI repository on GitHub when no local docs checkout has it, and [`PlaywrightBrowser`](harness/playwright.md) downloads Chromium when the browser is missing only if you set `auto_install_chromium=True`.

Pax makes the update lookups described [above](#when-it-runs), and otherwise contacts only the model providers, MCP servers, and plugins you set up in it.

## Model provider requests

Requests to model providers are ones you configure, but they carry this header by default:

```text
User-Agent: pydantic-ai/{version}
```

[Bedrock](models/bedrock.md) requests are the exception: `botocore` sets its own `User-Agent`.

## Model price updates

Pydantic AI updates model prices only when you call [`pydantic_ai.prices.update_in_background()`][pydantic_ai.prices.update_in_background]. It fetches the `genai-prices` data file from `https://raw.githubusercontent.com/pydantic/genai-prices/refs/heads/main/prices/new_data/v2/data.json` immediately and then hourly in the background.

## Web chat UI assets

[`Agent.to_web()`][pydantic_ai.Agent.to_web] and `clai web` download the web chat UI HTML from jsDelivr and cache it under the user cache directory. The HTML can load its stylesheet and application chunks from the same CDN.

To avoid this download, save the offline HTML locally and pass its path as `html_source` to `Agent.to_web()`, or use `clai web --html-source PATH`. See [Custom HTML Source](web.md#custom-html-source) for the download command and other source options.
