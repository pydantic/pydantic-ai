---
title: Pixeltable
description: Give a Pydantic AI agent read-only, allowlisted tools over existing Pixeltable tables and embedding indexes, and keep Harness Memory in a Pixeltable table.
---

# Pixeltable

`Pixeltable` gives an agent read-only tools over existing [Pixeltable](https://pixeltable.com) tables
and views: `list_tables`, `describe_table`, `query_table` (equality filters), and `similarity_search`
over an embedding index. `PixeltableMemoryStore` keeps [Memory](memory.md) in a Pixeltable table, so
the agent's notes sit in the same catalog as the data it searches. Each works without the other.

[Catalog source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/pixeltable/)
and [memory store source](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_harness/pydantic_ai_harness/memory/_pixeltable.py)

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

```mermaid
flowchart TB
    accTitle: Pixeltable: read-only catalog tools and optional memory table
    accDescr: The model calls Pixeltable's four read-only tools (list_tables, describe_table, query_table, similarity_search) to read allowlisted tables and views in the Pixeltable catalog; tables outside the allowlist and version handles are refused. Optionally, Memory with PixeltableMemoryStore reads and writes the agent's notes in a memory table in the same catalog.
    model(["model"])
    pxt["Pixeltable(tables)<br/>list_tables, describe_table,<br/>query_table, similarity_search"]:::capability
    mem["Memory(PixeltableMemoryStore())<br/>optional notes across runs"]:::capability
    catalog[("Pixeltable catalog")]:::external
    refused["tables outside allowlist,<br/>version handles"]:::blocked
    model <-->|"tool calls, results"| pxt
    model <-->|"memory tools"| mem
    pxt -->|"read allowlisted<br/>tables and views"| catalog
    pxt -.-x|"refused"| refused
    mem <-->|"read and write<br/>memory table"| catalog
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Usage

Install the `pixeltable` extra (Python 3.11 to 3.14; Pixeltable 0.7.21 or later). The example uses an OpenAI model and OpenAI
embeddings, so it also pulls in the `openai` provider, plus `spec` for the YAML agent spec below:

```bash
pip/uv-add "pydantic-ai-harness[pixeltable]" "pydantic-ai-slim[openai,spec]"
```

A table with an embedding index, created once (in an application, declare it on a Pixeltable
`TableModel` and apply it with `pxt schema update`):

```python {test="skip - creates Pixeltable tables in Pixeltable's local database" py="3.11"}
import pixeltable as pxt
from pixeltable.functions.openai import embeddings

pxt.create_dir('hr', if_exists='ignore')
handbook = pxt.create_table('hr.handbook', {'topic': pxt.String, 'text': pxt.String}, if_exists='ignore')
handbook.insert([{'topic': 'expenses', 'text': 'Meals during business travel are reimbursed up to 60 EUR per day.'}])
handbook.add_embedding_index('text', embedding=embeddings.using(model='{{ openai:embedding.name }}'), if_exists='ignore')
```

An agent that searches it and keeps notes across runs:

```python {test="skip - queries the Pixeltable tables created above" py="3.11"}
from pydantic_ai import Agent
from pydantic_ai_harness import Memory, Pixeltable
from pydantic_ai_harness.memory import PixeltableMemoryStore

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[
        Pixeltable(['hr.handbook']),
        Memory(PixeltableMemoryStore(table_name='hr.memory')),
    ],
)
result = agent.run_sync('Can I expense a 75 EUR dinner? Remember that I travel monthly.')
print(result.output)
#> ...
```

## Video, audio, and images

Download the [video example](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_harness/examples/pixeltable_video.py)
and run it once with a short expense-policy video containing speech and `OPENAI_API_KEY` set:

```bash
py-cli python pixeltable_video.py training.mp4
```

On insertion, Pixeltable calls OpenAI to transcribe 30-second audio segments, caption one frame
every 10 seconds, and index the stored text. Searches embed the query and retrieve that text with
timestamps; media columns are omitted. The agent also saves a preference for visual examples and
recalls it in a second run without the first run's chat history.

## Catalog tools

| Tool | What it does |
|---|---|
| `list_tables` | The allowed table and view paths. |
| `describe_table` | Kind, comment, columns (type, `is_computed`, `is_stored`), and indexes. |
| `query_table` | Rows matching equality filters (`{"status": "open"}`); timestamp, date, and UUID values are ISO strings. |
| `similarity_search` | Nearest rows by `column.similarity(string=query)`, with a similarity score in the result. Each call embeds the query with the index's embedding function, which may be a paid provider call. |

- `tables` requires table paths or directory prefixes; `['*']` allows the whole catalog, including
  memory tables. Allowed views expose their base table's columns. Version handles (`'dir.tbl:3'`)
  are refused because they expose deleted rows and dropped columns.
- Default projections skip media, array, binary, unstored computed columns, and unstored iterator
  outputs, including indexed media in similarity search. Explicit projections reject the same
  columns: media because it exposes local file paths, and unstored computed or iterator columns
  because they rerun their functions (possibly model calls) on read. Filters reject the same
  columns, including `None` filters on media, which would open every file before filtering.
- `query_table` and `similarity_search` return `{"table", "rows", "truncated"}`, bounded by `max_rows`
  (default 20) and `max_chars` (default 8000). Oversized strings end in `...`; other oversized values
  become `null`, and `truncated` reports applied bounds. A cap below the minimal result envelope
  still returns that envelope. `list_tables` and `describe_table` are sized by the allowlist and schema.
- Invalid requests, missing tables, and transient provider errors become
  [`ModelRetry`](../tools-advanced.md#tool-retries); infrastructure and authorization failures
  propagate to the application.
- The default instructions tell the model to describe unfamiliar tables first and to treat table
  contents as untrusted data. Pass `guidance='...'` to replace them, or `guidance=''` to add none.

## Memory store

`PixeltableMemoryStore(table_name='harness.memory')` implements `MemoryStore` and
`SearchableMemoryStore`. The table is created on first use.

- Writes use compare-and-set versions and operation receipts so a retried tool call replays its
  mutation instead of applying it twice. This holds across concurrent writers (one or multiple
  processes) and crashes: each operation applies at most once.
- Paths are limited to 255 characters and operation ids to 248; the `__op__` path root is reserved.
- It does not implement `MetadataMemoryStore`, so `Memory(write_metadata=...)` raises `UserError`.
- `search_memory` uses the same lexical scoring and prefix isolation as the other stores.
- `store.table` supports queries, joins, and computed columns; filter to `kind == 'file'` for memory
  rows. Route writes and deletes through the store to preserve versions and receipts.
- Each write adds multiple table versions and receipts stay stored for replay, so the table grows
  with both operations and row versions.
- Deleted or overwritten memories stay readable through earlier table versions (for example
  `pxt.get_table('hr.memory:3')`). Pixeltable has no API to prune history, so the only way to purge a memory is to drop
  the table. Do not store data in it that must be erasable.
- Each insert prints a status line such as `Inserted 1 row with 0 errors`; set
  `PIXELTABLE_VERBOSITY=0` to silence it in CLIs and TUIs.

## Multiple instances

Two `Pixeltable` capabilities on one agent share `id='pixeltable'`. The same configuration stated
twice is one; two that differ raise `UserError`, because `tables` is an access boundary. Give each
its own `id` and wrap them in `PrefixTools` to keep both. A capability passed to a single run
replaces the agent's instead of merging with it, so it can widen what that run reaches.

## Telemetry

The package adds no spans; core records tool calls and `Memory` emits `memory.*` spans.

## Agent spec (YAML/JSON)

`Pixeltable` works with Pydantic AI's [agent spec](../agent-spec.md). The allowlist is
its one positional argument, so the short form passes it alone:

```yaml
# agent.yaml
model: {{ openai:medium }}
capabilities:
  - Pixeltable: ['hr.handbook']
```

```python {test="skip - loads agent.yaml from disk" py="3.11"}
from pydantic_ai import Agent
from pydantic_ai_harness import Pixeltable

agent = Agent.from_file('agent.yaml', custom_capability_types=[Pixeltable])
```

Pass `custom_capability_types` so the spec loader knows how to instantiate it.
`PixeltableMemoryStore` is Python-only; the `Memory` spec backends are `memory`, `file`, and `sqlite`.

## API reference

::: pydantic_ai_harness.pixeltable.Pixeltable

::: pydantic_ai_harness.pixeltable.PixeltableToolset

::: pydantic_ai_harness.memory.PixeltableMemoryStore
