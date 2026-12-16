---
title: Keenable Search
description: "Give a Pydantic AI agent web research tools backed by the Keenable search API: excerpted search and full-page retrieval, keyless by default and with no extra to install."
---

# Keenable Search

`KeenableSearch` gives an agent web research tools backed by the
[Keenable](https://keenable.ai) search API: search that returns a short excerpt
of each hit, and full-page retrieval for digging into a specific URL.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/keenable/)

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

```mermaid
flowchart TB
    accTitle: Keenable Search: survey with excerpts, then read chosen pages
    accDescr: The model calls web_search for titles, URLs and bounded excerpts, or get_page for one page as markdown, inside KeenableSearch. Both tools call the keyless-by-default Keenable API and pass metadata['sources'] to your app. A 401, 402 or 403 response from the API stops the run.
    model(["model"])
    subgraph keenable["KeenableSearch()"]
        direction LR
        search["web_search<br/>titles, URLs,<br/>bounded excerpts"]:::capability
        page["get_page<br/>one page as<br/>markdown"]:::capability
    end
    api["Keenable API<br/>keyless by default"]:::external
    app["your app"]
    stopped["run stops"]:::blocked
    model <-->|"tool call, result"| keenable
    keenable <--> api
    keenable -.->|"metadata['sources']"| app
    api -.-x|"401, 402, 403"| stopped
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Usage

`KeenableSearch` is a [capability](../capabilities/overview.md) that adds
`web_search` and `get_page`, caps what each returns, and adds short research
guidance to the system prompt. Keenable's endpoints are keyless by default, and
the capability uses `httpx2` (already a `pydantic-ai-harness` dependency), so
nothing extra needs to be installed or configured. The examples use an Anthropic
model, so set `ANTHROPIC_API_KEY`.

```python {title="keenable_search.py" lint="skip"}
from pydantic_ai import Agent
from pydantic_ai_harness import KeenableSearch

agent = Agent('{{ anthropic:medium }}', capabilities=[KeenableSearch()])
result = agent.run_sync('What changed in the EU AI Act this year? Cite your sources.')
print(result.output)
#> General-purpose AI obligations took effect in August (artificialintelligenceact.eu).
```

The capability adds two tools:

- `web_search(query)`: the matching pages, each with title, URL, and a short
  excerpt. Titles are cut at 300 characters, and a result whose URL is longer
  than 2,048 characters or has whitespace inside is left out.
- `get_page(url)`: one page as markdown.

Both return a [`ToolReturn`][pydantic_ai.messages.ToolReturn] whose
`metadata['sources']` lists the URLs and titles behind the result, so an
application can render citations from
[`ToolReturnPart.metadata`][pydantic_ai.messages.ToolReturnPart] without
parsing the text.

## Configuration

```python {title="keenable_search_configured.py" lint="skip"}
from pydantic_ai import Agent
from pydantic_ai_harness import KeenableSearch

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[
        KeenableSearch(
            max_results=10,
            max_snippet_chars=800,
            max_page_chars=20_000,
        )
    ],
)
```

| Field | Default | What it does |
|---|---|---|
| `max_results` | `5` | How many results `web_search` returns, from 1 to 50. |
| `max_snippet_chars` | `500` | Excerpt budget per search result. |
| `max_page_chars` | `10_000` | Page budget for `get_page`; longer pages are truncated and marked, with the marker counted against the budget. A budget too small to hold the marker ends the page with `…` instead. |
| `guidance` | `None` | Replaces the default research instructions, including their untrusted-content rule; `''` contributes none. |
| `client` | `None` | A `KeenableClient` to use instead of the default HTTP client. |

`num_results` is the deprecated name of `max_results` and still works, with a warning.

`max_snippet_chars` exists because Keenable's snippets run to thousands of
characters, far more than the excerpt a typical search API returns. Left
unbounded, a single `web_search` would spend the context window
on pages the agent has not chosen to read yet; `get_page` is how it opts into
one.

## Authentication

Keenable is keyless by default, so nothing is required to get started. An API
key raises rate limits; keyed calls draw on your Keenable credits, and searches
run in Keenable's default `pro` mode:

```bash
export KEENABLE_API_KEY='keen_...'
```

Set `KEENABLE_API_URL` to point at a different Keenable deployment. It must be
`https`, except against loopback for local development, and carry no query or
fragment: the endpoint path is appended to it.

To configure either explicitly rather than through the environment, pass a
client:

```python {title="keenable_client.py" lint="skip"}
from pydantic_ai_harness.keenable import HttpKeenableClient, KeenableSearch

KeenableSearch(client=HttpKeenableClient(api_key='keen_...'))
```

Any object satisfying the [`KeenableClient`][pydantic_ai_harness.keenable.KeenableClient] protocol works, which is also how
tests substitute a fake.

To reuse connections, or to send requests through a proxy, custom TLS, or a
retrying transport, pass your own `httpx2.AsyncClient` as
`HttpKeenableClient(http_client=...)`. Its timeouts apply alongside the
30-second request deadline, and it stays open for you to close. Without one,
each request opens and closes its own client. Requests never follow redirects,
whatever the client is configured to do, so the API key stays with the
configured host.

For a proxy, a self-hosted deployment, or a `KeenableClient` of your own, this
is what the default client sends. `search` posts a JSON body
`{"query": ..., "max_results": ...}` to `/v1/search`, or to
`/v1/search/public` when there is no key, and returns the response's `results`
list. `fetch` sends
`GET /v1/fetch`, or `/v1/fetch/public` when keyless, with the page address in
the `url` query parameter, and returns the response object; the toolset reads
its `content`, `title`, and `url`. Every request carries an `X-Keenable-Title: Pydantic AI
Harness` header and adds `X-API-Key` when a key is set. Each request must finish
within 30 seconds, and a response body over 10 MiB is abandoned before parsing.

## Errors

Any HTTP error status other than `401`, `402`, and `403` becomes
[`ModelRetry`][pydantic_ai.exceptions.ModelRetry], as do network failures, a
request past its deadline, and a `2xx` whose body is too large, not JSON, or a
search response without its `results` list, so the model can wait, rephrase,
or try another URL rather than abort the run. A
`get_page` call that comes back with no readable content is a `ModelRetry` too. `get_page` reads Keenable's indexed copy
of a page, and Keenable documents that fetching a URL it has not indexed fails;
the model sees that failure as a `ModelRetry` as well. A `401`, `402`, or
`403` propagates as `httpx2.HTTPStatusError`: a rejected key or an exhausted
account is configuration the model cannot fix.

## Multiple instances

Two instances register the same tool names and share the default `id`
(`keenable_search`), so two that differ raise an error. To run a second setup in
one agent, give it a distinct `id` and wrap it in core's [`PrefixTools`][pydantic_ai.capabilities.PrefixTools]
capability, which puts a prefix in front of its tool names.

Core `WebSearch`, `ExaSearch`, and `YouSearch` name their tools the same way
(`web_search`, plus `get_page` for the two harness ones), and an agent cannot
have two tools with the same name, so adding one of them next to
`KeenableSearch` fails on the agent's first run. Give an agent one web search
capability, or wrap the extra one in [`PrefixTools`][pydantic_ai.capabilities.PrefixTools] to rename its tools.

To use the provider's native search where there is one and Keenable's
elsewhere, pass its tools to core `WebSearch` and `WebFetch` instead of adding the capability;
the model then sees `web_search` and `web_fetch` on every model:

```python {title="keenable_fallback.py" lint="skip"}
from pydantic_ai.capabilities import WebFetch, WebSearch
from pydantic_ai_harness import KeenableSearch

search = KeenableSearch()
capabilities = [WebSearch(local=search.web_search_tool()), WebFetch(local=search.web_fetch_tool())]
```

## Durable execution

Under [durable execution](../durable_execution/overview.md), each Keenable request is recorded, so a
recovered run reuses the result instead of making the request again. Temporal
and Prefect record each tool call in its own activity or task. DBOS runs
function tools in workflow code, so there the request runs as its own step.

The records are named after the capability's `id`, which defaults to
`keenable_search`, so durable execution needs no configuration. Changing an
`id` renames the records, which in-flight runs then cannot find.

## Agent spec (YAML/JSON)

`KeenableSearch` works with Pydantic AI's
[agent spec](../agent-spec.md), so you can declare it in a config
file instead of Python:

```yaml
# agent.yaml
model: {{ anthropic:medium }}
capabilities:
  - KeenableSearch:
      max_results: 10
```

```python {test="skip - loads agent.yaml from disk"}
from pydantic_ai import Agent
from pydantic_ai_harness import KeenableSearch

agent = Agent.from_file('agent.yaml', custom_capability_types=[KeenableSearch])
```

The `client` field is not spec-serializable; spec-loaded instances always
build the default [`HttpKeenableClient`][pydantic_ai_harness.keenable.HttpKeenableClient], which reads `KEENABLE_API_KEY` and
`KEENABLE_API_URL` from the environment.

## Telemetry

`KeenableSearch` emits no spans of its own. Core's tool-call spans cover each
search and page read.

## API reference

::: pydantic_ai_harness.KeenableSearch

::: pydantic_ai_harness.keenable.KeenableSearchToolset

::: pydantic_ai_harness.keenable.HttpKeenableClient

::: pydantic_ai_harness.keenable.KeenableClient

::: pydantic_ai_harness.keenable.KeenableSource
