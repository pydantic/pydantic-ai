---
title: Conversation Search
description: "Let a Pydantic AI agent search its past conversation history, including messages compaction removed from context, with BM25 over Step Persistence snapshots."
---

# Conversation Search

Give the model a `search_conversation_history` tool that BM25-ranks the history a `StepPersistence` capability already persists: earlier turns that compaction dropped from the live context, and past runs in the same conversation by default.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/conversation_search/)

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

```mermaid
flowchart TB
    accTitle: Conversation Search: recall what compaction dropped
    accDescr: The model sends a query to search_conversation_history, the tool of the ConversationSearch capability, and gets BM25-ranked excerpts. StepPersistence saves the full history to a step store, which holds snapshots of each step, from before compaction too, and ConversationSearch replays complete snapshots from it. With scope='conversation', other conversations are not searched.
    model(["model"])
    search["ConversationSearch()<br/>search_conversation_history"]:::capability
    persist["StepPersistence"]
    store[("step store<br/>snapshots of each step,<br/>before compaction too")]:::external
    other["other conversations<br/>scope='conversation'"]:::blocked
    model <-->|"query,<br/>BM25-ranked excerpts"| search
    persist -->|"saves the full history"| store
    search -->|"replays complete<br/>snapshots"| store
    search -.-x|"not searched"| other
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Usage

```python
from pydantic_ai import Agent
from pydantic_ai_harness import ConversationSearch, SlidingWindowCompaction, StepPersistence
from pydantic_ai_harness.conversation_search import SnapshotHistorySource
from pydantic_ai_harness.step_persistence import SqliteStepStore

store = SqliteStepStore(database='sessions.db')
agent = Agent(
    '{{ openai:medium }}',
    capabilities=[
        StepPersistence(store=store),
        ConversationSearch(SnapshotHistorySource(store), scope='conversation'),
        SlidingWindowCompaction(max_messages=40),
    ],
)


async def ask(question: str, conversation_id: str) -> str:
    result = await agent.run(question, conversation_id=conversation_id)
    return result.output
```

## Why

Compaction keeps the live history inside the context window, so an exact detail (a file path, a value, a decision) can end up only in a summary's paraphrase, and nothing from earlier runs is in context at all. `ConversationSearch` persists no history of its own. It reads what `StepPersistence` stored, through a `HistorySource`, and lets the model pull exact excerpts back on demand; over a `SqliteStepStore` it keeps a search index in the same file. Give both capabilities the same store instance; they can be listed in any order.

- Ranking is BM25, implemented in pure Python with no extra dependencies. Rare terms score higher, and each word of a multi-word query is scored independently. Over a `SqliteStepStore`, a SQLite FTS5 index finds the matching messages first; see [Full-text index on SQLite](#full-text-index-on-sqlite).
- A scan ranks on the event loop (the full-text index ranks on a worker thread), so one search is bounded. A query over 1,000 characters or 32 unique terms goes back to the model to retry, and only the newest `max_scanned_messages` in-scope messages (2,000 by default) are scored. When older messages fall outside that window the result says so (`in the newest 2000 of 5000 persisted messages; older messages were not searched`). A `run_id` search scores the newest messages of that one run, so it still reaches an older run. The result repeats at most 200 characters of the query.
- Each result names its run (`run: ... | conversation: ...`). The tool's optional `run_id` argument searches one run's full record, so a run a compaction receipt references is directly resolvable.
- The tool reads the store when called, so it sees everything persisted so far, including earlier steps of the current run.
- History a run inherits through `message_history` is indexed under the run that first persisted it, so threaded runs do not return the same message once per run (with the instruction-change exception under [Limitations](#limitations)). The context lines around a hit stay within the hit's run and do not reach back into the history it inherited.
- Instruction changes recorded in history (`on_change='append'`) are searchable as system text; the initial instructions are not indexed.
- What a capability added to the conversation, such as a sub-agent's report or a background tool's result, is searchable, labeled with the part's `kind` rather than as user text. A part scoped to a single request (`scope='request'`) is not indexed.
- Long messages are clipped to 500 characters for display (200 for system text and tool-call arguments). When the matched term lies past the cutoff, the excerpt shows the text around it instead of the start. The index always holds the full text.

## Conversation Search or Work Log

[Work Log](work-log.md) answers a nearby question. `ConversationSearch` searches the history `StepPersistence` saved, so it finds what the conversation held: user turns, replies, and tool results as the model saw them, after any `ToolOutputLimits` reduction. `WorkLog` keeps a log of its own: each tool call with its full result, including the calls a Code Mode script makes inside `run_code`, which never enter the history, and the model's replies, but no user prompts. Use `ConversationSearch` to recall what was said, and `WorkLog` to recall what tools returned; [`ResetCompaction`](compaction.md#resetcompaction-clear-the-context-keep-the-work-log) points the model at the work log when it clears the history. The two can run on one agent.

## How recovery works

`StepPersistence` saves the full history at every step. A compaction that persists its edits (like `SummarizingCompaction`) changes later snapshots only, so the earlier snapshots of the same run still hold the originals.

`SnapshotHistorySource` replays a run's `complete` snapshots in order, drops summary artifacts, and appends only what each snapshot adds past its longest overlap with what it has collected so far. `interrupted` snapshots (unsettled tool work, synthesized tool returns) stay out. Overlap is matched on a content hash of each message, because durable executors (Temporal, DBOS) re-instantiate messages between steps. The hash leaves out what core adds to a message after it is first saved (timestamps, run ids, instruction changes appended by `on_change='append'`, and the instruction baseline core records when an instruction window opens or closes), and the later copy is kept.

`SnapshotHistorySource` is one implementation of `HistorySource`. A store that keeps an append-only message log can implement `HistorySource` by replaying that log instead; the search works unchanged.

## Scope

`scope='conversation'` restricts the corpus to runs whose `conversation_id` matches the calling run's. The tool description tells the model so, and the `run_id` argument cannot reach past it: an out-of-scope run gets the same "no persisted history" answer as one that does not exist.

A run's `conversation_id` is the explicit `conversation_id=` argument, else the most recent one on `message_history`, else a fresh UUID7 (`conversation_id='new'` forces a fresh one). Threading `message_history` therefore keeps runs in one corpus, and a run with neither reaches only itself. A run whose `RunContext` has no `conversation_id` searches nothing and the tool says why, rather than pooling every unlabelled run in the store.

The value is trusted as given. UI adapters set it from client input (AG-UI's thread ID, Vercel AI's chat ID), so in a multi-tenant app derive it on the server from the authenticated user; see the [threat model](https://github.com/pydantic/pydantic-ai/blob/main/THREAT_MODEL.md#persistent-state-and-tenant-identity):

```python
import json


async def ask(question: str, user_id: str, chat_id: str) -> str:
    # Bind the conversation to the authenticated user, not a raw client-supplied id.
    # A JSON pair keeps every (user, chat) pair distinct; joining with a separator would give
    # user 'a' with chat 'b:c' the same id as user 'a:b' with chat 'c'.
    result = await agent.run(question, conversation_id=json.dumps([user_id, chat_id]))
    return result.output
```

Scoping applies to the `RunRecord`s a `HistorySource` returns, so a custom source must populate `conversation_id` on them. `scope='all'` searches every run the source enumerates and returns verbatim excerpts from any of them; use it only when the store holds a single principal's history.

## Full-text index on SQLite

When the source is a `SnapshotHistorySource` over a `SqliteStepStore`, the search keeps a SQLite [FTS5](https://www.sqlite.org/fts5.html) index in the same database file: the tables `conversation_search_runs` and `conversation_search_messages` and the FTS5 table `conversation_search_fts`, which hold each message's rendered text and words. Every other store, a `SqliteStepStore` whose `media_store` keeps large text outside the database (so the index never copies it in), a `SqliteStepStore` on a caller's `connection=` (where the index's transactions would take in other runs' saves on that connection), any custom `HistorySource`, and subclasses of either class (which can change what a run's history holds) scan the history on each call, as described above.

- **Answers are the same.** The index holds each run's record as the scan builds it, one row per message, with the words the scan splits it into. FTS5 `MATCH` over those words only finds the messages that hold a query word; BM25 then scores them with the statistics of the in-scope messages alone, using `bm25_k1` and `bm25_b`. FTS5's own `bm25()` is not used, because it counts every conversation in the table, which would let other conversations change the scores. Scope, `run_id`, the inherited-history dedup, and excerpt clipping work as in the scan.
- **Kept current on search.** Each search re-indexes the in-scope runs whose `complete` snapshots changed since they were indexed, so it sees everything persisted so far. The first search on an existing database indexes its in-scope runs once. Each run is written in its own short transaction, so indexing holds the database's write lock only briefly. Deleting a run's row removes its messages from the index.
- **Query syntax is not interpreted.** The query is split into words exactly as the scan splits it, and each word is matched as a quoted FTS5 string. FTS5 operators (`AND`, `OR`, `NOT`, `NEAR`, `*`, `^`, quotes, column filters) are searched as ordinary words or skipped as punctuation, the same as in the scan.
- **Falls back to the scan.** When Python's SQLite library was built without FTS5, the search logs a warning and scans, and that toolset stops trying the index. Any other SQLite error, such as `database is locked` after SQLite's busy timeout or a read-only file, makes that one search scan instead, and the next search tries the index again.

### Migrating from the `scope='all'` default

`scope` used to default to `'all'` and now defaults to `'conversation'`. Leaving it unset emits one `HarnessDeprecationWarning` per instance; the warning will be removed in the next breaking release. Pass `scope='all'` to keep store-wide search or `scope='conversation'` to accept the new default. To silence every harness deprecation at once:

```python
import warnings

from pydantic_ai_harness import HarnessDeprecationWarning

warnings.filterwarnings('ignore', category=HarnessDeprecationWarning)
```

## Key options

| Option | Default | Purpose |
| --- | --- | --- |
| `source` | (required) | Where the corpus comes from. Use `SnapshotHistorySource(store)` over the store `StepPersistence` writes to. |
| `scope` | `'conversation'` (unset warns) | Restricts search to the calling run's `conversation_id`. Use `'all'` only for a store isolated to one principal. |
| `max_matches` | `10` | Maximum matching excerpts the search tool returns. |
| `context_lines` | `5` | Messages shown around each match, within the match's run and not reaching into history it inherited. |
| `bm25_k1` | `1.5` | BM25 term-frequency saturation. Lucene's `BM25Similarity` uses `1.2`. |
| `bm25_b` | `0.75` | BM25 length normalization (Lucene default). |
| `add_instructions` | `True` | Emit a short note telling the model the recall tool exists. |
| `max_scanned_messages` | `2000` | How many of the newest in-scope messages one search scores. Raise it to search further back; each scan then holds the event loop longer. |
| `tool_id` | `conversation-search` | Toolset id for the search tool. |

## Telemetry

Each search is a tool call, so core's tool-execution span already records its duration, the query, and the result (content behind the usual instrumentation settings). `ConversationSearch` adds one zero-duration span, `conversation_search index fallback`, when a search over a `SqliteStepStore` cannot use the full-text index and scans instead. Its `conversation_search.fallback_reason` attribute names the error class (`Fts5Unavailable` or a `sqlite3` error such as `OperationalError`) and quotes no content.

## Multiple instances

`ConversationSearch` has the default `id` `'conversation_search'`, which keys its instructions and lets
`defer_loading=True` work without setting one. The `id` is separate from `tool_id`, which names the toolset.

Two `ConversationSearch` capabilities with the same `id` must match: identical ones become one, and differing ones
raise a `UserError` when the agent is built, since merging them could widen the corpus one of them was given. To
use two, give each its own `id` and wrap them in [PrefixTools](../capabilities/prefix-tools.md), since both register `search_conversation_history`.

## Limitations

- Search only reaches what was persisted: history inherited from runs that never ran with `StepPersistence` (for example a long `message_history` from an unpersisted session) is lost if compaction drops it before the first snapshot.
- Recovering compaction-dropped originals needs the pre-compaction snapshots. A store with bounded snapshot retention (a per-run snapshot cap) can prune them; the search then returns what the surviving snapshots carry.
- If a snapshot that dropped a prefix also repeats the exchange that ends the accumulated history, the repeat is absorbed into the overlap and indexed once.
- An inherited request that gets an instruction change in a later run is indexed again with that change, so its other parts can match twice. A run that branches from before such a change, followed by one that continues past it, indexes from the changed request onward once more.
- The tokenizer splits on word characters, so scripts written without spaces (Chinese, Japanese, Thai) match only a whole unbroken run, not a word inside it.
- Without the full-text index, the corpus is rebuilt on each call from every in-scope run's snapshots, and every run record in the store is listed to apply the scope. A large store or history makes each search proportionally slower, even though only the newest `max_scanned_messages` are scored ([#9361](https://github.com/pydantic/pydantic-ai/issues/9361)). With it, a search reads only the snapshots of runs that changed since the last one.
- Reading snapshots restores externalized media even though the index only names files; stores with remote media backends pay that fetch per search (such a store never uses the full-text index).
- Once the full-text index exists, deleting a run's row needs FTS5, so a process whose SQLite lacks FTS5 cannot delete runs from that database.
- Deleting a run removes its messages from search, but FTS5 can keep words of them in its own tables until it merges them away. `secure-delete` would erase them, but an older SQLite (before 3.42) could then no longer delete runs from that database.

## Further reading

- [Pydantic AI capabilities](../capabilities/overview.md)
- [Step Persistence](step-persistence.md): stores the history this capability searches
- [Compaction](compaction.md): the capabilities whose dropped messages this one recovers
- [Work Log](work-log.md): a log of tool calls with their full results

## API reference

::: pydantic_ai_harness.conversation_search.ConversationSearch
