---
title: TinyFish Search
description: "Give a Pydantic AI agent web research tools backed by the TinyFish Search and Fetch APIs: excerpted search and browser-rendered page reads, with no extra to install."
---

# TinyFish Search

`TinyFishSearch` gives an agent web research tools backed by
[TinyFish](https://www.tinyfish.ai): search that returns a short excerpt of each
hit, and page reads that render the URL in a browser, so pages built with
JavaScript come back with their content.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/tinyfish/)

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

```mermaid
flowchart TB
    accTitle: TinyFish Search: survey with excerpts, then read chosen pages
    accDescr: The model calls web_search for titles, URLs and bounded excerpts, or get_page for one page as markdown, inside TinyFishSearch. web_search calls the TinyFish Search API and get_page the TinyFish Fetch API, and both pass metadata['sources'] to your app. A 401, 402 or 403 response from either API stops the run.
    model(["model"])
    subgraph tinyfish["TinyFishSearch()"]
        direction LR
        search["web_search<br/>titles, URLs,<br/>bounded excerpts"]:::capability
        page["get_page<br/>one page as<br/>markdown"]:::capability
    end
    searchapi["TinyFish Search API"]:::external
    fetchapi["TinyFish Fetch API<br/>renders the page"]:::external
    app["your app"]
    stopped["run stops"]:::blocked
    model <-->|"tool call, result"| tinyfish
    search <--> searchapi
    page <--> fetchapi
    tinyfish -.->|"metadata['sources']"| app
    fetchapi -.-x|"401, 402, 403"| stopped
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Usage

`TinyFishSearch` is a [capability](../capabilities/overview.md) that adds
`web_search` and `get_page`, caps what each returns, and adds short research
guidance to the system prompt. It needs a TinyFish API key in `TINYFISH_API_KEY`
(see [Authentication](#authentication)). The capability uses `httpx2`, already
a `pydantic-ai-harness` dependency, so nothing extra needs to be installed. The
examples use an Anthropic model, so set `ANTHROPIC_API_KEY` as well.

```python {title="tinyfish_search.py" lint="skip"}
from pydantic_ai import Agent
from pydantic_ai_harness import TinyFishSearch

agent = Agent('{{ anthropic:medium }}', capabilities=[TinyFishSearch()])
result = agent.run_sync('Which durable execution engines does Pydantic AI support? Cite your sources.')
print(result.output)
#> Temporal, DBOS and Prefect (pydantic.dev/docs/ai/durable_execution/overview).
```

The capability adds two tools:

- `web_search(query)`: the matching pages, each with title, URL, and a short
  excerpt. Titles are cut at 300 characters, and a result whose URL is longer
  than 2,048 characters or has whitespace inside is left out.
- `get_page(url)`: one page, rendered in a browser by TinyFish Fetch, as markdown.

Both return a [`ToolReturn`][pydantic_ai.messages.ToolReturn] whose
`metadata['sources']` lists the URLs and titles behind the result, so an
application can render citations from
[`ToolReturnPart.metadata`][pydantic_ai.messages.ToolReturnPart] without
parsing the text. For `get_page`, the source is the URL the page ended up at
after any redirects.

## Configuration

```python {title="tinyfish_search_configured.py" lint="skip"}
from pydantic_ai import Agent
from pydantic_ai_harness import TinyFishSearch

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[
        TinyFishSearch(
            max_results=10,
            max_snippet_chars=800,
            max_page_chars=20_000,
        )
    ],
)
```

| Field | Default | What it does |
|---|---|---|
| `max_results` | `5` | How many results `web_search` returns, from 1 to 10: one TinyFish search returns at most 10. |
| `max_snippet_chars` | `500` | Excerpt budget per search result. |
| `max_page_chars` | `10_000` | Page budget for `get_page`; longer pages are truncated and marked, with the marker counted against the budget. A budget too small to hold the marker ends the page with `…` instead. |
| `guidance` | `None` | Replaces the default research instructions, including their untrusted-content rule; `''` contributes none. |
| `client` | `None` | A `TinyFishClient` to use instead of the default HTTP client. |

## Authentication

TinyFish needs an API key. Create one at
[agent.tinyfish.ai/api-keys](https://agent.tinyfish.ai/api-keys) and set it in
the environment:

```bash
export TINYFISH_API_KEY='...'
```

Without a key, building the agent raises
[`UserError`][pydantic_ai.exceptions.UserError].

Search and Fetch are separate services with their own hosts. Set
`TINYFISH_SEARCH_API_URL` or `TINYFISH_FETCH_API_URL` to point at a different
deployment of either. Each must be `https`, except against loopback for local
development, and carry no query or fragment.

To configure these explicitly rather than through the environment, pass a
client:

```python {title="tinyfish_client.py" lint="skip"}
from pydantic_ai_harness.tinyfish import HttpTinyFishClient, TinyFishSearch

TinyFishSearch(client=HttpTinyFishClient(api_key='...'))
```

`HttpTinyFishClient` takes `base_url` for the Search API and `fetch_base_url`
for the Fetch API. Any object satisfying the
[`TinyFishClient`][pydantic_ai_harness.tinyfish.TinyFishClient] protocol
works, which is also how tests substitute a fake.

To reuse connections, or to send requests through a proxy, custom TLS, or a
retrying transport, pass your own `httpx2.AsyncClient` as
`HttpTinyFishClient(http_client=...)`. Its timeouts apply alongside the
60-second request deadline, and it stays open for you to close. Without one,
each request opens and closes its own client. Requests never follow redirects,
whatever the client is configured to do, so the API key stays with the
configured hosts.

For a proxy, a different deployment, or a `TinyFishClient` of your own, this is
what the default client sends. `search` sends `GET /` to the Search API with the
query in the `query` parameter and returns the response's `results` list; the
toolset reads each result's `url`, `title`, and `snippet`. `fetch` posts
`{"urls": [url], "format": "markdown"}` to `/` on the Fetch API and returns the
response object; the toolset reads the first entry of its `results` (`text`,
`title`, `final_url`) or, when the page could not be read, the first entry of
its `errors`. Every request carries the key in an `X-API-Key` header and an
`X-TF-Client-Name: pydantic-ai-harness` header. Each request must finish within
60 seconds, and a response body over 10 MiB is abandoned before parsing.

## Errors

Any HTTP error status other than `401`, `402`, and `403` becomes
[`ModelRetry`][pydantic_ai.exceptions.ModelRetry], as do network failures, a
request past its deadline, and a `2xx` whose body is too large, not JSON, or
missing the lists the API always sends, so the model can wait, rephrase, or try
another URL rather than abort the run. When TinyFish answers that it could not
read a page, `get_page` raises `ModelRetry` with its reason and status, such as
`page_not_found (HTTP 404)` or `invalid_url`; a page that comes back with no
text is a `ModelRetry` too. A `401`, `402`, or `403` propagates as
`httpx2.HTTPStatusError`: a rejected key or an exhausted account is
configuration the model cannot fix.

## Multiple instances

Two instances register the same tool names and share the default `id`
(`tinyfish_search`), so two that differ raise an error. To run a second setup in
one agent, give it a distinct `id` and wrap it in core's [`PrefixTools`][pydantic_ai.capabilities.PrefixTools]
capability, which puts a prefix in front of its tool names.

Core `WebSearch`, `ExaSearch`, `YouSearch`, `KeenableSearch`, and
`FirecrawlSearch` name their tools the same way (`web_search`, plus `get_page`
for the harness ones), and an agent cannot have two tools with the same name,
so adding one of them next to `TinyFishSearch` fails on the agent's first run.
Give an agent one web search capability, or wrap the extra one in
[`PrefixTools`][pydantic_ai.capabilities.PrefixTools] to rename its tools.

To use the provider's native search where there is one and TinyFish's
elsewhere, pass its tool to core `WebSearch` instead of adding the capability.
This adds only `web_search`, not `get_page`, so the agent needs another tool to
read the pages it finds.

```python {title="tinyfish_fallback.py" lint="skip"}
from pydantic_ai.capabilities import WebSearch
from pydantic_ai_harness import TinyFishSearch

WebSearch(local=TinyFishSearch().web_search_tool())
```

## Durable execution

Under [durable execution](../durable_execution/overview.md), each TinyFish request is recorded, so a
recovered run reuses the result instead of making the request again. Temporal
and Prefect record each tool call in its own activity or task. DBOS runs
function tools in workflow code, so there the request runs as its own step.

The records are named after the capability's `id`, which defaults to
`tinyfish_search`, so durable execution needs no configuration. Changing an
`id` renames the records, which in-flight runs then cannot find.

## Agent spec (YAML/JSON)

`TinyFishSearch` works with Pydantic AI's
[agent spec](../agent-spec.md), so you can declare it in a config
file instead of Python:

```yaml
# agent.yaml
model: {{ anthropic:medium }}
capabilities:
  - TinyFishSearch:
      max_results: 10
```

```python {test="skip - loads agent.yaml from disk"}
from pydantic_ai import Agent
from pydantic_ai_harness import TinyFishSearch

agent = Agent.from_file('agent.yaml', custom_capability_types=[TinyFishSearch])
```

The `client` field is not spec-serializable; spec-loaded instances always
build the default [`HttpTinyFishClient`][pydantic_ai_harness.tinyfish.HttpTinyFishClient], which reads `TINYFISH_API_KEY`,
`TINYFISH_SEARCH_API_URL`, and `TINYFISH_FETCH_API_URL` from the environment.

## Telemetry

`TinyFishSearch` emits no spans of its own. Core's tool-call spans cover each
search and page read.

## API reference

::: pydantic_ai_harness.TinyFishSearch

::: pydantic_ai_harness.tinyfish.TinyFishSearchToolset

::: pydantic_ai_harness.tinyfish.HttpTinyFishClient

::: pydantic_ai_harness.tinyfish.TinyFishClient

::: pydantic_ai_harness.tinyfish.TinyFishSource
