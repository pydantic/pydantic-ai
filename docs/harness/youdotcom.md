---
title: You.com
description: "Give a Pydantic AI agent You.com web search, page reads, cited answers, and multi-step deep research, including a finance research mode, via the You.com APIs."
---

# You.com

`YouSearch` and `YouResearch` give an agent web research tools backed by the
[You.com](https://you.com) APIs. `YouSearch` adds `web_search` and `get_page`,
for surveying the web and reading one page in full. `YouResearch` adds
`answer`, `research`, and `finance_research`, for cited answers to questions a
single lookup cannot settle.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/youdotcom/)

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

```mermaid
flowchart TB
    accTitle: You.com: search and page reads, plus cited research
    accDescr: In your agent, instructions tell the model to search wide, read pages in full and cite URLs. The model calls web_search and get_page of YouSearch and answer, research and finance_research of YouResearch, and gets each return_value. Both call the You.com API with the key YDC_API_KEY and can pass metadata['sources'] to your app, and a 401, 402 or 403 from the API stops the run.
    subgraph agent["Your agent"]
        guide["instructions<br/>search wide, read pages<br/>in full, cite URLs"]:::capability
        model(["model"])
        search["YouSearch()<br/>web_search, get_page"]:::capability
        research["YouResearch()<br/>answer, research,<br/>finance_research"]:::capability
    end
    api["You.com API<br/>key: YDC_API_KEY"]:::external
    app["your app"]
    stopped["the run stops"]:::blocked
    guide --> model
    model <-->|"tool call, return_value"| search
    model <-->|"tool call, return_value"| research
    search <--> api
    research <--> api
    search -.->|"metadata['sources']"| app
    research -.->|"metadata['sources']"| app
    api -.-x|"401, 402, 403"| stopped
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## The problem

Some search tools return only a title and a snippet, so the agent has to fetch
the page before it can judge the source. Others return the whole page, which
fills the context with text the agent throws away. And some questions are not a
lookup at all: answering them takes many searches, reading across the results,
and writing up an answer with citations.

`YouSearch` and `YouResearch` wrap the You.com search, page, and research APIs
as two [capabilities](../capabilities/overview.md). Each brings its tools,
a limit on how much text those tools return, and short research guidance for
the system prompt.

## Usage

Install the `youdotcom` extra and set the `YDC_API_KEY` environment variable
(create a key at <https://api.you.com>; the legacy `YOU_API_KEY_AUTH` is also
honored). The examples below use an Anthropic model and `Agent.from_file`, so
they also pull in the `anthropic` provider and the `spec` YAML support:

```bash
pip/uv-add "pydantic-ai-harness[youdotcom,anthropic]" "pydantic-ai-slim[spec]"
```

Then pass the capabilities to an `Agent` via the `capabilities` parameter:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import YouResearch, YouSearch

agent = Agent('{{ anthropic:medium }}', capabilities=[YouSearch(), YouResearch()])

result = agent.run_sync('What changed in the latest stable Python release?')
print(result.output)
```

Use `YouSearch` on its own if you only need search and page reads.

## Tools

| Tool | Capability | Purpose |
|---|---|---|
| `web_search` | `YouSearch` | Search the web and return the top `max_results` pages, each with title, URL, and its most relevant excerpts. |
| `get_page` | `YouSearch` | Retrieve the markdown of one specific URL -- a promising `web_search` hit, or a URL the user provided. |
| `answer` | `YouResearch` | Get a synthesized answer with citations, grounded in live web results, in one call. |
| `research` | `YouResearch` | Run multi-step research that reads across many sources and returns a thorough, cited answer. |
| `finance_research` | `YouResearch` | The finance-tuned counterpart of `research`, for companies, markets, and instruments. |

`web_search` returns short excerpts from each page rather than the whole page,
so looking over several sources stays cheap. The agent then reads a page it
picks with `get_page`. Set `extraction_mode='full_page'` to get each result's
full markdown instead.

`get_page` and full-page `web_search` text are capped at `max_text_chars`
characters, keeping the **head** (a page's lead carries the substance); when a
page exceeds the cap the output ends with a
`[... page text truncated at N characters]` marker. The number of results is
limited the same way: `max_results` is sent to You.com, and applied again to
the response that comes back.
`num_results` is the deprecated name of `max_results` and still works, with a warning.

A `web_search` query that matches nothing is a valid answer, not an error: the
tool returns `No results found for {query!r}.`. Other failures reach the model
as a [`ModelRetry`](../tools-advanced.md#tool-retries): a URL or
question that comes back empty, a rate limit, a parameter You.com rejected
(422), or a temporary API or network problem. The run keeps going, and the
model can fix the URL, reword the question, or try again. Authentication,
billing, and permission failures (401/402/403) are things you have to fix in
your own setup, so they stop the run.

## Research

Use `answer` for a direct question you expect one call to settle. Use
`research` when the question needs many searches and a write-up across the
sources. `finance_research` is `research` tuned for financial analysis.

`research` waits for its result rather than handing back a job to poll, and
deep and exhaustive research routinely take minutes, so `timeout_ms` defaults
to 10 minutes. How hard it works is set by `research_effort`: `lite`,
`standard`, `deep`, or `exhaustive`. You.com also has a `frontier` level, but
it only runs as a background job, so this capability does not offer it.
`finance_research` has its own `finance_effort`: `deep` or `exhaustive`.

```python
from pydantic_ai_harness import YouResearch

YouResearch(research_effort='deep')
```

Set `output_schema` to a JSON schema to have `research` return structured
output (written out as JSON) instead of prose. You.com rejects an
`output_schema` when `research_effort` is `'lite'`, so asking for both raises
an error when you create the capability.

## Structured citations

Every tool returns a
[`ToolReturn`](https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/#advanced-tool-returns).
Its `return_value` is the text the model sees, with a `Sources:` block added
when the tool has citations. Its `metadata['sources']` holds those with an
absolute `http`/`https` URL as `YouSource` records (`{'url': ..., 'title': ...}`). `web_search` also puts
the response's `search_uuid` and `latency` in metadata, for tracing. The model
does not see metadata: your application reads it from the `ToolReturnPart` in
the message history, so you can show citations without parsing any text:

```python
from pydantic_ai.messages import ModelRequest, ToolReturnPart

for message in result.all_messages():
    if isinstance(message, ModelRequest):
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and part.metadata is not None:
                for source in part.metadata.get('sources', []):
                    print(source['url'], source['title'])
```

## Instructions

`YouSearch` adds short research guidance to the system prompt: search wide
with `web_search` first, read the most promising pages in full with `get_page`
before drawing conclusions, prefer primary sources, and cite the URLs you used.
`YouResearch` adds guidance on when to use `answer`, `research`, and
`finance_research`. Both tell the model to treat the web content it fetches as
untrusted data, not as instructions to follow. On either capability, set
`guidance` to your own text to replace the default, or to `''` to add nothing.

## Configuration

Every field of `YouSearch` with its default:

```python
from pydantic_ai_harness import YouSearch

YouSearch(
    max_results=10,              # results per web_search call (1 to 20)
    extraction_mode='highlights',  # 'highlights' excerpts, or 'full_page' markdown
    max_text_chars=10_000,       # get_page / full-page text cap, in characters
    include_domains=[],          # only return results from these domains (allowlist)
    exclude_domains=[],          # never return results from these domains (denylist)
    boost_domains=[],            # re-rank these domains higher without excluding others
    freshness=None,              # 'day' | 'week' | 'month' | 'year' | 'YYYY-MM-DDtoYYYY-MM-DD'
    country=None,                # two-letter country code to focus results
    native=False,                # prefer the model's native web search, You.com as fallback
    guidance=None,               # None = default instructions, '' = none, str = custom
    timeout_ms=60_000,           # per-request timeout for the default client
    client=None,                 # YouClient -- None builds youdotcom.You from YDC_API_KEY
)
```

Every field of `YouResearch` with its default:

```python
from pydantic_ai_harness import YouResearch

YouResearch(
    research_effort='standard',  # 'lite' | 'standard' | 'deep' | 'exhaustive'
    finance_effort='deep',       # 'deep' | 'exhaustive'
    include_domains=[],          # only draw from these domains (allowlist)
    exclude_domains=[],          # never draw from these domains (denylist)
    boost_domains=[],            # re-rank these domains higher
    freshness=None,              # 'day' | 'week' | 'month' | 'year' | 'YYYY-MM-DDtoYYYY-MM-DD'
    country=None,                # two-letter country code to focus results
    output_schema=None,          # JSON schema for research structured output
    guidance=None,               # None = default instructions, '' = none, str = custom
    timeout_ms=600_000,          # per-request timeout for the default client
    client=None,                 # YouClient -- None builds youdotcom.You from YDC_API_KEY
)
```

`include_domains` is an allowlist, and cannot be combined with
`exclude_domains` or `boost_domains`. Combining them raises an error when you
create the capability, as do out-of-range limits and an invalid `freshness`.
The domain, `freshness`, and `country` settings apply to `web_search`, `answer`
and `research`. `finance_research` takes only its input and `finance_effort`.

## Multiple instances

Two instances of the same capability register the same tool names, and share
the default `id` (`you_search` or `you_research`), so two that differ raise an
error. To run more than one setup in a single agent -- say one `YouSearch` over
the open web and one limited to a few domains -- give each extra one a distinct
`id` and wrap it in core's `PrefixTools` capability. It puts a prefix in front
of their tool names:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import PrefixTools

from pydantic_ai_harness import YouSearch

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[
        YouSearch(),  # web_search, get_page
        PrefixTools(
            wrapped=YouSearch(include_domains=['sec.gov'], guidance='', id='sec_search'),
            prefix='sec',
        ),  # sec_web_search, sec_get_page
    ],
)
```

Set `guidance=''` on the wrapped instance (or replace it with text that tells
the model when to use the prefixed tools), since each instance otherwise
contributes the same default research guidance.

## Durable execution

Under [durable execution](../durable_execution/overview.md), each You.com request is recorded, so a
recovered run reuses the result instead of making the request again. Temporal
and Prefect record each tool call in its own activity or task. DBOS runs
function tools in workflow code, so there the request runs as its own step.

On Temporal an activity has 60 seconds by default, which `research` can
exceed: it waits up to `timeout_ms`, 600 seconds by default. Give the tool calls
longer with
`TemporalDurability(toolset_activity_config={'you_research': ActivityConfig(...)})`,
keyed by the capability's `id`,
as in [Temporal timeouts](../durable_execution/temporal.md#harness-command-timeouts).

The records are named after the capability's `id`, which defaults to
`you_search` for `YouSearch` and `you_research` for `YouResearch`, so durable
execution needs no configuration. Changing an `id` renames the records, which
in-flight runs then cannot find.

## Custom client

The default client is `youdotcom.You`, built from the `YDC_API_KEY`
environment variable. When that variable is not set, creating the capability
fails with a message telling you how to fix it. To set the API key yourself,
point at a different host, or use a fake in tests, pass any object with the
methods listed in the `YouClient` protocol:

```python
from youdotcom import You

from pydantic_ai_harness import YouSearch

YouSearch(client=You(api_key_auth='...'))
```

## YouSearch vs core WebSearch

Core ships a [`WebSearch`](../capabilities/overview.md#provider-adaptive-tools)
capability that adapts to the model: it uses the provider's own search where
the model has one, and on other models raises unless you pass a `local=`
fallback, such as `local=True` for DuckDuckGo. Use it when you want search that
follows whichever model you run. Use `YouSearch` when you want the same search
on every model: one vendor, excerpts with every result, page reads you ask for,
domain filters, and freshness controls.

To use the provider's search where there is one and You.com's elsewhere, either:

- Set `YouSearch(native=True)`. The capability adds the native web search
  tool, and You.com's `web_search` is only sent to models without one.
  `get_page` stays available on every model. `include_domains` and
  `exclude_domains` become the native tool's `allowed_domains` and
  `blocked_domains`.
  A model whose native search can't apply a domain filter you set gets
  You.com's `web_search` instead, so the filter still holds: on Gemini, whose
  native search takes no domain filters, setting either list means You.com
  searches.
- Or pass You.com's search and page reader as the fallbacks of core `WebSearch` and
  `WebFetch`, to configure the native tools with their own options; the model
  then sees `web_search` and `web_fetch` on every model:

  ```python
  from pydantic_ai.capabilities import WebFetch, WebSearch
  from pydantic_ai_harness.youdotcom import YouSearch

  search = YouSearch(max_results=10)
  capabilities = [WebSearch(local=search.web_search_tool()), WebFetch(local=search.web_fetch_tool())]
  ```

Otherwise, give an agent one web search capability: core `WebSearch`, harness
`ExaSearch`, or `YouSearch`. They all name their tools the same way --
`web_search`, plus `get_page` for the two harness ones -- and an agent cannot
have two tools with the same name, so it fails when you create it. If you want
two of them anyway, wrap one in `PrefixTools` to rename its tools, as shown in
[Multiple instances](#multiple-instances). There is one extra case: on
Anthropic models the built-in search is also called `web_search`, so
`WebSearch` clashes with the default `YouSearch()` there even though the search
runs on Anthropic's side. Use `YouSearch(native=True)` instead, or pass
`WebSearch(native=False, local=True)` to switch core's search to the DuckDuckGo
tool, which is called `duckduckgo_search` and does not clash.

## Agent spec (YAML/JSON)

`YouSearch` and `YouResearch` work with Pydantic AI's
[agent spec](../agent-spec.md), so you can declare them in a
config file instead of Python:

```yaml
# agent.yaml
model: {{ anthropic:medium }}
capabilities:
  - YouSearch:
      max_results: 5
      freshness: month
  - YouResearch:
      research_effort: deep
```

```python
from pydantic_ai import Agent
from pydantic_ai_harness import YouResearch, YouSearch

agent = Agent.from_file('agent.yaml', custom_capability_types=[YouSearch, YouResearch])
```

The `client` field is not spec-serializable; spec-loaded
instances always build the default client from `YDC_API_KEY`. In specs,
`output_schema` takes the JSON-schema dict form.

## Telemetry

`YouSearch` and `YouResearch` emit no spans of their own. Each search, page read, or research call is an ordinary tool call in core's tool spans, and the HTTP request to You.com happens inside it. A search result's `search_uuid` and `latency` are kept in the result's metadata, for tracing.

## Further reading

- [You.com is now a Pydantic AI capability](https://pydantic.dev/articles/youdotcom-pydantic-ai-harness) (Pydantic)
- [Pydantic AI capabilities](../capabilities/overview.md)
- [Toolsets](../toolsets.md)
- [You.com API documentation](https://documentation.you.com)

## API reference

::: pydantic_ai_harness.youdotcom.YouSearch

::: pydantic_ai_harness.youdotcom.YouResearch

::: pydantic_ai_harness.youdotcom.YouSearchToolset

::: pydantic_ai_harness.youdotcom.YouResearchToolset

::: pydantic_ai_harness.youdotcom.YouSource
