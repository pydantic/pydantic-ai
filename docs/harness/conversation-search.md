---
title: Conversation Search
description: "Let a Pydantic AI agent search the conversations saved in a ConversationStore, or runs recorded with Step Persistence, with BM25 ranking."
---

# Conversation Search

Give the model a `search_conversation_history` tool that BM25-ranks the conversations saved in a [`ConversationStore`](#conversation-store), such as `SqliteConversationStore`. If you already record runs with `StepPersistence`, [`SnapshotHistorySource`](#step-persistence) searches those instead, including earlier turns that compaction dropped from the live context. [An index](#indexed-search) searches without loading every history.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/conversation_search/)

```mermaid
flowchart TB
    accTitle: Conversation Search: search saved conversations
    accDescr: The model sends a query to search_conversation_history, the tool of the ConversationSearch capability, and gets BM25-ranked excerpts. ConversationStoreHistorySource loads the conversations saved in a ConversationStore with the owner's conversation_scope and ranks them. Conversations saved with another scope are not searched.
    model(["model"])
    search["ConversationSearch(source)<br/>search_conversation_history"]:::capability
    store[("ConversationStore<br/>conversations saved<br/>with conversation_scope")]:::external
    other["other owners'<br/>conversations"]:::blocked
    model <-->|"query,<br/>BM25-ranked excerpts"| search
    search -->|"loads the saved<br/>histories"| store
    search -.-x|"not searched"| other
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Usage

Save each conversation in a [`ConversationStore`](conversation-store.md) and pass it to `ConversationSearch` through `ConversationStoreHistorySource` with `conversation_scope`; see [Conversation store](#conversation-store) for what it searches. Enable `search_index=True` on `SqliteConversationStore` or `PostgresConversationStore` to query a [database index](#database-index) instead of loading conversations into Python.

```python
from pydantic_ai import Agent, Conversation, RunContext
from pydantic_ai_harness import ConversationSearch
from pydantic_ai_harness.conversation_search import ConversationStoreHistorySource
from pydantic_ai_harness.conversation_store import SqliteConversationStore


def user_scope(ctx: RunContext[str]) -> str:
    return ctx.deps


store = SqliteConversationStore(database='chats.db', search_index=True)
source = ConversationStoreHistorySource(store, conversation_scope=user_scope)
agent = Agent('{{ openai:medium }}', deps_type=str, capabilities=[ConversationSearch(source, scope='all')])


async def ask(question: str, user_id: str, chat_id: str) -> str:
    conversation = await store.load(chat_id, scope=user_id) or Conversation(conversation_id=chat_id)
    result = await agent.run(question, deps=user_id, conversation=conversation)
    await store.save(result, scope=user_id)
    return result.output
```

### Step persistence

To search runs recorded with `StepPersistence`, give both capabilities the same store instance:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai_harness import ConversationSearch, SlidingWindowCompaction, StepPersistence
from pydantic_ai_harness.conversation_search import SnapshotHistorySource
from pydantic_ai_harness.step_persistence import SqliteStepStore

store = SqliteStepStore(database='sessions.db')
agent = Agent(
    '{{ openai:medium }}',
    capabilities=[
        StepPersistence(store=store),
        ConversationSearch(SnapshotHistorySource(store), scope='conversation'),
        CompactionThreshold(fraction=0.8),
        SlidingWindowCompaction(keep_messages=40),
    ],
)


async def ask(question: str, conversation_id: str) -> str:
    result = await agent.run(question, conversation_id=conversation_id)
    return result.output
```

## Why

Compaction keeps the live history inside the context window, so an exact detail (a file path, a value, a decision) can end up only in a summary's paraphrase, and nothing from earlier runs is in context at all. `ConversationSearch` writes nothing itself. It reads saved history, from a `ConversationStore` or from what `StepPersistence` stored, and lets the model pull exact excerpts back on demand. Over `StepPersistence`, give both capabilities the same store instance; they can be listed in any order.

- Over a `HistorySource`, ranking is BM25, implemented in pure Python with no extra dependencies. Rare terms score higher, and each word of a multi-word query is scored independently.
- A query over 1,000 characters or 32 unique terms goes back to the model to retry, and the result repeats at most 200 characters of the query.
- Over a `HistorySource`, ranking runs on the event loop, so only the newest `max_scanned_messages` in-scope messages (2,000 by default) are scored. When older messages fall outside that window the result says so (`in the newest 2000 of 5000 persisted messages; older messages were not searched`). The toolset also raises one `UserWarning`, once per `ConversationSearch`, naming `max_scanned_messages` and the in-scope message count, so a long session does not silently stop finding its own older turns. For a long session, use [`SqliteIndexedHistorySource`][pydantic_ai_harness.conversation_search.SqliteIndexedHistorySource], which has no scan limit (see [Indexed search](#indexed-search)). A `run_id` search scores the newest messages of that one run, so it still reaches an older run.
- Over a `HistorySource`, each result names its run (`run: ... | conversation: ...`). The tool's optional `run_id` argument searches one run's full record, so a run a compaction receipt references can be looked up directly when the source recognizes the run handle the receipt names.
- Over a `HistorySource`, the tool reads the store when called, so it sees everything persisted so far, including earlier steps of the current run.
- Over a `HistorySource`, history a run inherits through `message_history` is indexed under the run that first persisted it, so threaded runs do not return the same message once per run, even after a compaction (with the exceptions under [Limitations](#limitations)).
- Over a `HistorySource`, instruction changes recorded in history (`on_change='append'`) are searchable as system text; the initial instructions are not indexed.
- Over a `HistorySource`, system prompts in history are searchable as system text, except a prompt scoped to a single request (`scope='request'`), which the model saw for that request only. A system prompt that a later one with the same `context_id` replaced is still indexed, but an excerpt that also holds the replacement leaves it out, so a match on its text alone can show `[no text content]`.
- Over a `HistorySource`, what a capability added to the conversation, such as a sub-agent's report or a background tool's result, is searchable, labeled with the part's `kind` rather than as user text. A part scoped to a single request (`scope='request'`) is not indexed.
- Over a `HistorySource`, a `SqliteIndexedHistorySource` or a `ConversationStoreHistorySource`, a `StatePart` value that a later statement of its key replaced under `on_change='rewrite'`, or withdrew, is never found or shown, as the agent's own requests leave it off. A `LogfireHistorySource` leaves out every statement, since the trace doesn't record which ones were replaced. Which values are replaced is decided against the whole conversation, so a later run's statement counts too, and runs with no conversation id count as one conversation. `SqliteIndexedHistorySource` keeps each statement's words apart from the rest of its message, so a value it indexed before a later run replaced it is left out without indexing its run again. A copy that keeps a statement's `record_id` but not its content, such as a redacted one, is kept as a statement of its own. A run is indexed from the keys and words kept for its stored messages, so a run holding a message that stops decoding once it was read is still indexed; a match in that message is left out when it is shown, and a warning is logged. Rows an earlier release indexed don't leave such values out.
- A statement under the default `on_change='append'`, such as a [`Memory`](memory.md) snapshot, stays searchable after a later statement of its key, except over a `LogfireHistorySource`, which leaves statements out: a fact removed from memory later can still be found in an earlier snapshot, shown with its `kind` and `key` as part of the run it came from.
- Each match is shown as one `<recalled_entry>` element per part, rendered by [`render_history_as_data`](../capabilities/custom.md#handing-a-conversation-to-another-model), with its `role` and, where it speaks for someone, its `authority`, so a recalled "approve" reads as what was said then, not as the user speaking now. The tool description tells the model how to read them. When the active run's latest request carries a timestamp, the result opens with `Searched at:` in the configured `timezone` (default `UTC`, formatted as `YYYY-MM-DD HH:MM UTC`, or with a UTC offset for non-UTC zones; this reflects that request's timestamp, so slow responses or a paused run resuming straight into a pending tool call can widen the gap). The header line above each match names its score (over a `HistorySource`), the matched message's time in the configured `timezone` (`matched YYYY-MM-DD HH:MM UTC` by default; `LogfireHistorySource` uses the run span's start time for messages added in that run and omits it for inherited messages), its run or conversation, the positions of its messages in that run, and the conversation's sanitized `title` when known (which is untrusted metadata with no authority). An element's `step` only orders the parts within one match, so it starts again in each match and is not a position in the run. System text and instruction changes are shown too, as `role="system"` elements, since the index holds them.
- Calls and returns of `search_conversation_history`, `read_conversation_history`, and `browse_conversation_history` themselves (tagged with [`CONVERSATION_SEARCH_KIND`][pydantic_ai_harness.conversation_search.CONVERSATION_SEARCH_KIND], [`CONVERSATION_READ_KIND`][pydantic_ai_harness.conversation_search.CONVERSATION_READ_KIND], and [`CONVERSATION_BROWSE_KIND`][pydantic_ai_harness.conversation_search.CONVERSATION_BROWSE_KIND], regardless of tool renaming such as `PrefixTools`) are excluded from search indexing, recalled excerpts, and browsed turns so past searches, reads, and browses do not echo back into future results. History saved before these kinds were introduced has no `tool_kind` stamp and remains searchable as before, and `LogfireHistorySource` does not exclude echoes because OpenTelemetry spans do not record `tool_kind`.
- Long parts are cut to 500 characters for display (200 for system text and tool-call arguments), with a `truncated` attribute saying which end is missing. When the matched term lies past the cutoff, the excerpt shows the text around it instead of the start. Over a `HistorySource`, the index always holds the full text.

## Time zone

`timezone` (default `UTC`) controls how `Searched at:`, `Browsed at:`, `matched ...` match headers, and read/browse page headers format timestamps across every `ConversationSearch` (even when `allow_browse=False`), as well as how naive ISO-8601 `since`/`until` bounds are interpreted when browsing is enabled. Pass a fixed `datetime.tzinfo` (such as `ZoneInfo('America/New_York')`) or a synchronous [`TimezoneResolver`][pydantic_ai_harness.conversation_search.TimezoneResolver] callable `(ctx) -> tzinfo` to resolve each user's time zone per run on a shared `Agent` (fails closed with `UserError` on non-`tzinfo` or async returns).

## Reading full messages

Search excerpts clip long parts so several hits fit cheaply in context. Pass `allow_read=True` (default `False` so existing agents keep the single-tool surface) to also expose `read_conversation_history` alongside `search_conversation_history`:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import ConversationSearch
from pydantic_ai_harness.conversation_search import ConversationStoreHistorySource
from pydantic_ai_harness.conversation_store import SqliteConversationStore

store = SqliteConversationStore(database='chats.db', search_index=True)
agent = Agent(
    '{{ openai:medium }}',
    capabilities=[
        ConversationSearch(
            ConversationStoreHistorySource(store, conversation_scope='user-123'),
            scope='all',
            allow_read=True,
        ),
    ],
)
```

With `allow_read=True`, each search result header carries an opaque `ref`, and matches deep inside a long part include a direct hint pointing to that part and character offset:

- `ref`: opaque handle from a search or read result. Passing only `ref` returns the target message and its surrounding window without the search excerpt clip, with `Earlier` and `Later` refs at the top to scroll forward or backward without repeating messages.
- `part`: optional 0-based part index inside the target message to page through a single clipped part in full.
- `offset`: optional starting character offset inside `part` (requires `part` when greater than `0`); each page includes `Next`, `Previous`, and evenly spaced jump offsets when more text remains.

Each call is bounded to 8,000 characters (exempt from `ToolOutputLimits`), renders messages through [`render_history_as_data`](../capabilities/custom.md#handing-a-conversation-to-another-model), and re-verifies the active run's scope, `conversation_id`, `conversation_scope`, and rewritten-state rules server-side before returning any content. A run `ref` carries a content fingerprint and stops resolving if the message at that position changes, prompting the model to search again. `read_conversation_history` is supported on plain `HistorySource` implementations and the exact built-in searchable sources (`ConversationStoreHistorySource`, `SqliteIndexedHistorySource`, `LogfireHistorySource`); passing `allow_read=True` with subclasses or custom `SearchableHistorySource` implementations raises `UserError`.

## Browsing history chronologically

Keyword search needs good search terms, which fails when the model wants to answer a time-based question ("what did we work on yesterday?") or narrow a keyword search to a specific period. Pass `allow_browse=True` (default `False` so existing agents keep their tool surface and schema unchanged) to also expose `browse_conversation_history` and add optional ISO-8601 `since` / `until` bounds to `search_conversation_history`. Combine with [`timezone`](#time-zone) to interpret naive `since` / `until` inputs and format timestamps in each user's zone:

```python
from zoneinfo import ZoneInfo

from pydantic_ai import Agent
from pydantic_ai_harness import ConversationSearch
from pydantic_ai_harness.conversation_search import ConversationStoreHistorySource
from pydantic_ai_harness.conversation_store import SqliteConversationStore

store = SqliteConversationStore(database='chats.db', search_index=True)
agent = Agent(
    '{{ openai:medium }}',
    capabilities=[
        ConversationSearch(
            ConversationStoreHistorySource(store, conversation_scope='user-123'),
            scope='all',
            allow_read=True,
            allow_browse=True,
            timezone=ZoneInfo('America/New_York'),
        ),
    ],
)
```

- `since`: optional ISO-8601 inclusive lower bound (`YYYY-MM`, `YYYY-MM-DD`, or a full datetime).
- `until`: optional ISO-8601 upper bound, inclusive at the precision written (so `until="2026-11-18"` includes all of November 18, and `until="2026-11"` includes all of November).
- `cursor`: opaque stateless pagination cursor from an earlier `browse_conversation_history` result to page backward chronologically (cannot be combined with a different `since` or `until`).

Each browse page returns up to 20 turns newest-first within 8,000 characters (exempt from `ToolOutputLimits`), renders turn previews through `render_history_as_data` while skipping tool-call noise, includes `ref` handles when `allow_read=True` is also enabled, and re-verifies tenant scope, `conversation_id`, and rewritten-state rules server-side on every call.

Per-call browse thresholds vary by source (message thresholds are soft limits checked across conversations or runs, so a single large conversation or run can still be loaded in full; when a source hits a cap, the tool result notes it):

- **Unindexed `ConversationStoreHistorySource`:** scans at most the 200 most recently updated conversations, with soft per-call thresholds of 4,000 decoded messages and 2,000 retained messages. Enable `search_index=True` on `SqliteConversationStore` or `PostgresConversationStore` to apply `since` / `until` bounds in SQL before the candidate cap (though `created_at` does not have a separate index).
- **Plain `HistorySource`:** selects at most 200 runs and retains at most 2,000 messages per call (loading each selected run's full history with no decode cap).
- **[`SqliteIndexedHistorySource`][pydantic_ai_harness.conversation_search.SqliteIndexedHistorySource]:** selects at most 200 runs and applies a soft 2,000-decoded-message threshold per call; paging back with `cursor` brings older runs into reach.
- **[`LogfireHistorySource`][pydantic_ai_harness.conversation_search.LogfireHistorySource]:** lists one entry per run, dated and windowed by the run span's start time, within the configured `lookback` window.

`allow_browse=True` is supported on plain `HistorySource` implementations and the exact built-in searchable sources (`ConversationStoreHistorySource`, `SqliteIndexedHistorySource`, `LogfireHistorySource`); passing `allow_browse=True` with subclasses or custom `SearchableHistorySource` implementations raises `UserError`.

## Conversation Search or Work Log

[Work Log](work-log.md) answers a nearby question. `ConversationSearch` searches the saved history, so it finds what the conversation held: user turns, replies, and tool results as the model saw them, after any `ToolOutputLimits` reduction. `WorkLog` keeps a log of its own: each tool call with its full result, including the calls a Code Mode script makes inside `run_code`, which never enter the history, and the model's replies, but no user prompts. Use `ConversationSearch` to recall what was said, and `WorkLog` to recall what tools returned; [`ResetCompaction`](compaction.md#resetcompaction-clear-the-context-keep-the-work-log) points the model at the work log when it clears the history. The two can run on one agent.

## How recovery works

This applies to a search over `StepPersistence` snapshots. `StepPersistence` saves the full history at every step. A compaction that persists its edits (like `SummarizingCompaction`) changes later snapshots only, so the earlier snapshots of the same run still hold the originals.

`SnapshotHistorySource` replays a run's `complete` snapshots in order and adds only what each snapshot holds beyond what it has collected so far. A message that compaction keeps, such as the first request, is in the record once. Messages are matched on a content hash, because durable executors (Temporal, DBOS) re-instantiate messages between steps, and part by part where a compaction merges or edits them. The hash leaves out what core adds to a message after it is first saved (timestamps, run ids, instruction changes appended by `on_change='append'`), and the later copy is kept.

These stay out of the record:

- `interrupted` snapshots (unsettled tool work, synthesized tool returns).
- A `SummarizingCompaction` summary. Other summaries, such as one from `InContextCompaction` or your own strategy, stay searchable.
- A compaction's note of what it left out (`kind='truncation'`), including your own strategy's.
- A compaction receipt.
- A `ResetCompaction` notice and current state.

`SnapshotHistorySource` is one implementation of `HistorySource`. A store that keeps an append-only message log can implement `HistorySource` by replaying that log instead; the search works unchanged.

## Conversation store

`ConversationStoreHistorySource` searches the conversations saved in a [`ConversationStore`](conversation-store.md): the in-memory, SQLite, PostgreSQL, and MongoDB stores, or your own. [Usage](#usage) shows it in use.

- **Owner.** `conversation_scope` is required. The source passes it as `scope=` to the store's reads under both `scope='all'` and `scope='conversation'`, and the store treats conversations with another scope as absent. Derive the value from the authenticated user, never from an ID the client sends. Pass a fixed scope string, or a sync or async callable `(ctx) -> str` to resolve the owner per run on a shared `Agent`. The source implements [`RunScopedHistorySource`][pydantic_ai_harness.conversation_search.RunScopedHistorySource] and fails closed with `UserError` if a callable returns `None`, a blank string, or a non-string. `None` searches every owner's conversations; use it only for a store holding one principal's history, since conversation-scoped search then trusts the run's `conversation_id`.
- **Current history only.** The search covers the history `store.load` returns, not the [branches](conversation-store.md) a conversation has left. That includes a history your app rewrote and saved, by compacting it for instance: the messages it replaced stay stored on a left branch that the search does not reach.
- **Forks.** A message that a fork shares with its source is returned once, under the most recently saved in-scope conversation that holds it. The surrounding messages stay within what that conversation contributes: a fork listed after its source shows only what it added.
- **Fallback scan cost.** Without `search_index=True`, the source reads through the store's public methods and writes nothing. Under `scope='all'`, each search loads conversations from the most recently saved (breaking timestamp ties by conversation id) and stops once it has `max_scanned_messages` (2,000 by default) messages to rank. With `run_id`, only that run's messages count, so the search can reach older conversations. Set `max_scanned_messages` on `ConversationStoreHistorySource`, not on `ConversationSearch`. When older messages or conversations were left out, the tool result says so. Deleted conversations are not searched.
- **Run ids.** A match names the run that added its message, and `run_id` searches only that run's messages.

### Database index

Pass `search_index=True` to `SqliteConversationStore` (SQLite FTS5) or `PostgresConversationStore` (PostgreSQL `GIN (tsv)`, no extensions required) to query an in-database index instead of scanning conversations in Python.

- **Setup.** Indexing applies when `ConversationStoreHistorySource` is given the SQLite or PostgreSQL store itself; a custom `ConversationStore` that wraps one uses the scan path. Every `save` indexes its new entries in the same transaction (up to 32,768 rendered characters per entry, truncated at a word boundary, excluding compaction artifacts), and `delete` cleans up index rows automatically via triggers or `ON DELETE CASCADE`.
- **Search and cost.** Each search queries the database index for live in-scope candidates (capped at 2,000 per search), ranks them with in-scope BM25, and loads only the winning conversations into Python. Resolving which entries are live walks the in-scope conversation tree inside the database, so per-search database work still grows with the number of live entries in scope: use a per-owner `conversation_scope` on large multi-tenant stores rather than `None`.
- **Keeping the index current.** Call `await store.reindex_search()` to backfill a database written before `search_index=True` was enabled and again after upgrading: the index version covers how entries are rendered and tokenized, so a release that changes either marks existing rows stale (`reindex_search()` rewrites only missing or stale rows). Run every process sharing the database on the same release, and set `search_index=True` on every store that writes to it, or unindexed saves leave the index stale until the next `reindex_search()`. While the index is incomplete or stale, searches emit a `UserWarning` (and log a warning) and fall back to the scan path so unindexed history stays searchable.
- **Removing the index.** Setting `search_index=False` later leaves existing index tables and triggers in place. To remove the index, drop the `conversation_entries_search_delete` trigger and the `conversation_entry_search_fts`, `conversation_entry_search_state_fts`, `conversation_entry_search_state`, and `conversation_entry_search` tables on SQLite, or drop `{table}_conv_entry_state` and `{table}_conv_entry_search` on PostgreSQL.

## Indexed search

A search over a `HistorySource` loads every in-scope run and scores only the newest `max_scanned_messages`. To search the whole history without loading and ranking all of it, pass a [`SearchableHistorySource`][pydantic_ai_harness.conversation_search.SearchableHistorySource] instead: a source with a `search` method that finds and ranks matches in its own index, such as SQLite FTS5, PostgreSQL full-text search or a vector store. Pydantic AI Harness ships built-in indexes for `SqliteStepStore` (below) and for `SqliteConversationStore(search_index=True)` / `PostgresConversationStore(search_index=True)` (see [Database index](#database-index)); for other storage, [write your own](#your-own-searchable-source).

### SQLite step store

[`SqliteIndexedHistorySource(store)`][pydantic_ai_harness.conversation_search.SqliteIndexedHistorySource] keeps an [FTS5](https://www.sqlite.org/fts5.html) index in the store's database file:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import ConversationSearch, StepPersistence
from pydantic_ai_harness.conversation_search import SqliteIndexedHistorySource
from pydantic_ai_harness.step_persistence import SqliteStepStore

store = SqliteStepStore(database='sessions.db')
agent = Agent(
    '{{ openai:medium }}',
    capabilities=[
        StepPersistence(store=store),
        ConversationSearch(SqliteIndexedHistorySource(store), scope='conversation'),
    ],
)
```

- **Setup.** Construction raises a `UserError` unless the store is a `SqliteStepStore` itself (not a subclass) created with `database=` and the default `media_store` or `None`, and Python's SQLite has FTS5.
- **Ranking.** BM25 with `k1=1.5` and `b=0.75` over every in-scope message, using the statistics of those messages alone, so other conversations cannot change the order. FTS5 query operators are not interpreted. The scope, `run_id` and inherited-history rules are the scan's.
- **Index.** Each stored message is read once: its keys, hashes without its text, are kept in `conversation_search_stored`, and its parts' words in `conversation_search_parts`, once per distinct part, as long as the store keeps a message holding it. A run's record is rebuilt from its snapshots' references to stored messages, and the words of its messages, copies a compaction edited included, are put together from those keys and words, so indexing decodes a message again only when the index no longer holds some of its parts' words, as when another process released them meanwhile; showing a match decodes it. The first search indexes the in-scope runs (a search of every conversation with many stale runs first reads the store front to back, in short write transactions); later searches re-index runs whose registration or `complete` snapshot state changed. A search indexes every in-scope run of the conversations it searches, so a `run_id` search indexes that run's whole conversation first: a later run's statement can replace a value the searched run holds. The index format version covers the index's own rows, rendering and keys, including how the installed Pydantic AI serializes messages, which the keys hash; it does not include package versions. Processes on releases that serialize messages the same way share one index. A release that serializes them differently, for example by adding a field to a message part, rebuilds the index; two processes on such releases sharing a database rebuild it each time one finds the other's format, so run them on the same release. Indexing commits run by run, so indexing cut short, by a deadline or a crash, resumes where it stopped. The index is the tables and triggers named `conversation_search_*`, triggers being on `runs` and `snapshot_messages`; the tables hold the words of each message and of each distinct part, but no binary content. The words of each `StatePart` statement are kept once, apart from its message's, since whether a later statement replaced it depends on the conversation, and a message shared by several conversations is stored once. A search loads the messages around each match, and drops a match whose run changed in the meantime. Deleting a run's row removes its messages. To remove the index, drop the `conversation_search_runs_delete` and `conversation_search_stored_delete` triggers, then the `conversation_search_*` tables.
- **Cost.** A search reads every in-scope row that holds one of its terms, so a common term in a large history reads many rows. The first search indexes every stale run, which reads every stored message once and then rebuilds each run from what it kept, so on a large existing database it can take many minutes: build it in the background first with `await source.search('index', conversation_id=None, run_id=None, limit=0, context_lines=0)`. Searches of one conversation on the same source keep working meanwhile: each indexes only that conversation's changed runs first. The query needs at least one word. Indexing adds the index tables to the database file; keeping each distinct part's words next to each message's roughly doubles the text they hold.
- **Several conversations.** `search(..., conversation_ids=[...])` limits a search to the runs of those conversations before history they share is told apart. A fork then keeps the matches it shares with a conversation left out, which filtering the matches afterwards would lose. It replaces `conversation_id`: passing both raises a `UserError`. It is not part of `SearchableHistorySource`, so `ConversationSearch` does not pass it: call it on the source directly.
- **Errors.** A SQLite error, such as `database is locked` after the 30-second busy timeout, propagates like any other tool error. So does a `ValueError` for a run id holding a NUL character, among the runs searched or the other in-scope runs of their conversations.
- **Deleting runs.** Once the index exists, deleting a run needs FTS5, so a process whose SQLite lacks it cannot delete runs from that database. FTS5 can keep words of a deleted message in its own tables until it merges them away.

### Logfire traces

An instrumented agent already sends each run's message history to [Logfire](https://logfire.pydantic.dev): the agent run span carries it in `pydantic_ai.all_messages`, with the conversation in `gen_ai.conversation.id`. [`LogfireHistorySource`][pydantic_ai_harness.conversation_search.LogfireHistorySource] searches those spans through the Logfire query API, with the same Logfire configuration the instrumentation uses, so the agent can search its own past runs with nothing stored or indexed locally.

It needs the `logfire` extra with `logfire` 5.0 or later:

```bash
pip/uv-add "pydantic-ai-harness[logfire]" "logfire>=5.0.0"
```

```python {test="skip - queries Logfire"}
import logfire

from pydantic_ai import Agent
from pydantic_ai_harness import ConversationSearch
from pydantic_ai_harness.conversation_search import LogfireHistorySource

logfire.configure(service_name='support-agent')  # LOGFIRE_API_KEY: a project API key that can send and query
logfire.instrument_pydantic_ai()

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[ConversationSearch(LogfireHistorySource(), scope='all')],
)
```

- **Same configuration as instrumentation.** By default the source uses what `logfire.configure()` set up for the agent's traces: its project API key (`LOGFIRE_API_KEY`), service name and deployment environment, read at the first search, so `configure()` can run after the agent is built. The key needs the `project:read_otlp` scope to search, and `project:write_otlp` if it also sends the traces; a write token can only send. It must belong to the project the agent sends to, or searches come back empty. Pass `logfire_instance=` for another `Logfire` instance, or your own `client` (an `AsyncLogfireQueryClient` with a read token) together with `service_name`. A given client is limited to the environment `logfire.configure()` set, or searches every environment when there is none, so pass `environment=` too when its project holds several.
- **Connections.** By default the source builds a query client for each search, `list_runs` and `run_history` call and closes it afterwards, so each opens its own connection. To share one client, and with it its connection pool, open a client yourself, such as with `async with AsyncLogfireQueryClient(read_token=...) as client:` around your agent runs, and pass it as `LogfireHistorySource(client, service_name=...)`. The source never closes a client it was given; whether a later query reuses an open connection is up to the client.
- **Scope.** Every query is restricted to the service, to the deployment environment the instance reports (runs with no environment when it reports none), and by default to runs recorded under the calling agent's name. Agents with the same name share history within that scope. The model never chooses the scope. `environment=[...]` widens or changes the environments (an empty list searches nothing). `agents='all'` searches every agent in the service, and a list of names searches those agents. An agent is searched under its `name`, or `'agent'` when it has none, as its traces record it, so unnamed agents in one service share their history; after a rename, pass `agents=['new-name', 'old-name']` to keep the earlier runs. An agent's name is often inferred from the variable it is assigned to, so renaming that variable is a rename too. An environment set only through `OTEL_RESOURCE_ATTRIBUTES` is not one the instance reports, so set it with `logfire.configure(environment=...)` or pass `environment=`, or searches come back empty. `scope='all'` is what lets an agent recall earlier conversations ("what did we decide last week?") across everything the source allows. Where one service serves several users who must not see each other's conversations, pass that user's `conversation_ids` as the allowlist when you build the agent; an empty `conversation_ids` searches nothing, and an empty id in it is refused, since runs without a conversation id record one as `''`. `scope='conversation'` searches only the calling run's own conversation, which is what you want when earlier conversations are not the agent's to recall.
- **Keys are project-wide.** A Logfire API key or read token can read every trace in its project, so the key, not the source, is the security boundary. Use it for your own agents, or with one project per tenant, and keep traces you would not show the model, such as other users' conversations, in another project.
- **Ranking.** Logfire selects the runs whose stored history holds the query's words (words under three characters, and words of the trace format itself such as `user`, `text` and `content`, which nearly every run holds, only count toward the ranking), and reads one run per conversation, since a later run carries the earlier runs' messages again. Conversations holding more of the query's distinct words come first, the newest on a tie, so a common word cannot push out an older conversation that holds the rare ones. Up to `max_runs` (default 20) are read, and their messages are ranked with BM25 like the other sources. Every message that reached Logfire is searchable; `max_scanned_messages` does not apply.
- **What a match holds.** Messages are rebuilt from the trace format, which keeps text, tool calls and results, and thinking, not every field of the original parts; images and files appear as a placeholder, and records of state changes between requests, such as tool availability, are left out. So is every `StatePart` statement: the trace records neither a statement's key nor its `on_change`, so a value a later statement replaced can't be told from a current one. System prompts are left out too, except a compaction summary saved as one: the trace doesn't record a prompt's scope, so one that applied to a single request (`scope='request'`) can't be told from the conversation's own. What a capability added on the user channel, such as a sub-agent's report or a compaction's note, is recorded as plain user text, so it is found and shown as the user's words. Thinking is kept but not searched, as in the other sources. A match's `run_id` is the agent's run id (`ctx.run_id`), which the run span records as `gen_ai.agent.call.id`: the same id `list_runs` returns and `run_history` accepts. A compaction receipt only names a run when `StepPersistence` is attached too; without an `agent_name`, `StepPersistence` names the run by this same id, so the model can pass a receipt's run id as `run_id`. Runs recorded by pydantic-ai before 1.75 lack it and are not searched, and a run given a custom `run_id=` that is not a UUID is found by a search but can't be looked up by its `run_id`. History is only there for as long as the project keeps its data (`lookback`, default 30 days).
- **Needs message content in the traces.** With `InstrumentationSettings(include_content=False)` the run spans keep the message structure but no text, so a search matches little beyond tool names, and a match shows `[content not recorded]` where the text was. Use `StepPersistence` with `SqliteIndexedHistorySource` instead. The source reads the run spans of instrumentation version 3 or later (the default is 5); it finds nothing from an agent on the deprecated `InstrumentationSettings(version=2)`.
- **Not recorded runs.** When the searching run isn't traced, or its traces leave out message content, the search result starts with a note saying so, since later searches won't find this conversation. Earlier runs are still searched.
- **Compaction within a run.** Logfire stores each run's history as it stood when the run ended, so messages a compaction dropped during that run are not searchable; a later run holds the summary, not the originals. Use `StepPersistence` with `SqliteIndexedHistorySource` when an agent compacts within a run.
- **Cost.** Each search is one Logfire query that reads the stored history of every in-scope run holding a query word, so a common word in a long history reads a lot. Up to `max_runs` whole histories are then rebuilt and ranked in a worker thread; lower `max_runs` to bound that work.

### Your own searchable source

```python
from collections.abc import Sequence
from typing import Protocol

from pydantic_ai import Agent
from pydantic_ai_harness import ConversationSearch
from pydantic_ai_harness.conversation_search import HistoryMatch


class ChatIndex(Protocol):
    async def find(
        self, query: str, *, conversation_id: str | None, run_id: str | None, limit: int, context_lines: int
    ) -> list[HistoryMatch]: ...


class IndexedChatSource:
    def __init__(self, index: ChatIndex) -> None:
        self.index = index

    async def search(
        self, query: str, *, conversation_id: str | None, run_id: str | None, limit: int, context_lines: int
    ) -> Sequence[HistoryMatch]:
        return await self.index.find(
            query, conversation_id=conversation_id, run_id=run_id, limit=limit, context_lines=context_lines
        )


def build_agent(index: ChatIndex) -> Agent:
    return Agent(
        '{{ openai:medium }}', capabilities=[ConversationSearch(IndexedChatSource(index), scope='conversation')]
    )
```

What the source is responsible for:

- **Scope.** Return only matches from `conversation_id` (`None` only under `scope='all'`) and, when given, `run_id`, and scope the lookup of the surrounding messages the same way. Under `scope='conversation'` the search drops a match whose `conversation_id` is not the calling run's, an unlabeled one included, and when a `run_id` is given it drops a match labeled with a different run. This catches a mistake but cannot check what the messages contain.
- **Results.** Up to `limit` matches, best first, each with `context_lines` messages either side and no message repeated across matches. Ranking statistics an index computes across conversations, such as SQLite FTS5's `bm25()`, let other conversations change the order, so keep them inside the boundary that matters to you.
- **Corpus.** The original messages, not compaction summaries. Index the text the model may recall rather than serialized messages, which also carry application-only fields such as `metadata`. The model sees text from the `messages` you return, not from your index, so anything you redact there must be redacted in the returned messages too, including the surrounding ones.
- **State.** Leave out a `StatePart` value that a later statement of its key replaced under `on_change='rewrite'`, or withdrew, deciding against the whole conversation: the agent's own requests leave it off, and the search shows what you return.
- **Deletion.** The search does not check your primary store, so remove a message from the index when you delete or expire it.
- **Queries.** `query` and `run_id` come from the model: pass them to your backend as bound parameters, and use its literal-text search unless you mean to support query operators.
- **Failures.** An exception from `search` propagates like any other tool error.
- **Event loop.** `search` is awaited on the event loop, so run blocking index queries in a thread, for example with `asyncio.to_thread`.

The search still rejects over-long queries, refuses a conversation-scoped search from a run with no `conversation_id`, and renders and clips the excerpts. The tool description given to the model does not mention BM25, and results carry no score. `max_scanned_messages`, `bm25_k1` and `bm25_b` configure the scan, so setting one to a non-default value with a searchable source raises a `UserError`. A source that bounds its own search can return `HistoryMatches(matches, searched_messages=..., total_messages=...)`, and the tool result then says that older messages were not searched. A source that stops before it reaches every message, such as one with a time limit, passes `total_messages=None`.

A source counts as searchable when it has a `search` method, even if it also implements `HistorySource`.

To scope a source by the run that searches it, such as to its agent's own history, also give it an `async def for_run(ctx)` method (the [`RunScopedHistorySource`][pydantic_ai_harness.conversation_search.RunScopedHistorySource] protocol). Conversation search awaits it before each search with the run context, so it can look up the scope, such as a tenant's conversations from `ctx.deps`, searches the source it returns in a [`RunScope`][pydantic_ai_harness.conversation_search.RunScope], and puts the scope's `notice`, if any, at the top of the result.

## When the model searches

The instruction `ConversationSearch` adds follows `search_when`:

- `'when_needed'` (default): search when the task depends on earlier work. Even when a task looks fully specified, check first if it names someone or something there's history with. This can start a search on a task that looks fully specified.
- `'always'`: search before acting. It costs more per task. `domain` names what the past runs are about, as in `domain='customer support'`.

For models your evals show under-search, such as `gpt-*` or small models, ask only those models to search before acting; [#17043](https://github.com/pydantic/pydantic-ai/issues/17043) measured the trade-off. Turn off `ConversationSearch`'s own instruction and send both of its lines through [ModelInstructions](../capabilities/model-instructions.md), where the first matching pattern wins and `'*'` covers the other models:

```python {run_agent="agent"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import ModelInstructions
from pydantic_ai_harness.conversation_search import ConversationSearch, SnapshotHistorySource
from pydantic_ai_harness.step_persistence import InMemoryStepStore, StepPersistence

store = InMemoryStepStore()
when_needed = (
    'The `search_conversation_history` tool searches earlier turns and past runs of this conversation, '
    'including what compaction dropped from your context. Search them when the task depends on earlier work. '
    "Even when a task looks fully specified, check first if it names someone or something there's history with."
)
always = (
    'Before acting, use `search_conversation_history` to search earlier turns and past runs of this conversation, '
    'including what compaction dropped from your context, for what earlier work taught you.'
)

agent = Agent(
    'test',
    capabilities=[
        StepPersistence(store=store),
        ConversationSearch(
            SnapshotHistorySource(store), scope='conversation', add_instructions=False, search_when='always'
        ),
        ModelInstructions({'gpt-*': always, '*haiku*': always, '*': when_needed}),
    ],
)
```

`search_when='always'` here gives every model a tool description that fits either line.

## Scope

`scope='conversation'` restricts the corpus to runs whose `conversation_id` matches the calling run's. The tool description tells the model so, and the `run_id` argument cannot reach past it: over a `HistorySource`, an out-of-scope run gets the same "no persisted history" answer as one that does not exist.

A run's `conversation_id` is the explicit `conversation_id=` argument, else the most recent one on `message_history`, else a fresh UUID7 (`conversation_id='new'` forces a fresh one). Threading `message_history` therefore keeps runs in one corpus, and a run with neither reaches only itself. A run whose `RunContext` has no `conversation_id` searches nothing and the tool says why, rather than pooling every unlabelled run in the store.

The value is trusted as given. UI adapters set it from client input (AG-UI's thread ID, Vercel AI's chat ID), so in a multi-tenant app derive it on the server from the authenticated user; see the [threat model](https://github.com/pydantic/pydantic-ai/blob/main/THREAT_MODEL.md#persistent-state-and-tenant-identity):

```python
import json


async def ask(question: str, user_id: str, chat_id: str) -> str:
    # Bind the conversation to the authenticated user, not a raw client-supplied id.
    result = await agent.run(question, conversation_id=json.dumps([user_id, chat_id]))
    return result.output
```

Over a `HistorySource`, scoping applies to the `RunRecord`s it returns, so a custom source must populate `conversation_id` on them. A [searchable source](#indexed-search) filters its own search and sets [`HistoryMatch.conversation_id`][pydantic_ai_harness.conversation_search.HistoryMatch]. `scope='all'` searches everything the source holds and returns verbatim excerpts from any of them; use it only when the source is limited to one principal: a step store holding one principal's history, or a `ConversationStoreHistorySource` built with that principal's `conversation_scope`.

### Dynamic per-call scope

When access depends on runtime state that can change between runs or even between tool calls (such as a private thread that later becomes shared, a Slack channel's visibility, or a shared database advisory lock), pass an async context manager hook as `scope`:

```python {run_agent="agent"}
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from pydantic_ai import Agent, RunContext
from pydantic_ai_harness import ConversationSearch
from pydantic_ai_harness.conversation_search import ConversationStoreHistorySource, HistoryAccess
from pydantic_ai_harness.conversation_store import SqliteConversationStore


@dataclass
class ChatDeps:
    user_id: str
    thread_id: str


store = SqliteConversationStore(database='chats.db', search_index=True)
source = ConversationStoreHistorySource[ChatDeps](store, conversation_scope=lambda ctx: ctx.deps.user_id)
shared_threads: set[str] = set()
recall_disabled_threads: set[str] = set()


@asynccontextmanager
async def recall_access(ctx: RunContext[ChatDeps]) -> AsyncGenerator[HistoryAccess, None]:
    if ctx.deps.thread_id in recall_disabled_threads:
        yield HistoryAccess(scope='none')
        return
    scope = 'conversation' if ctx.deps.thread_id in shared_threads else 'all'
    yield HistoryAccess(scope=scope)


agent = Agent(
    '{{ openai:medium }}',
    deps_type=ChatDeps,
    capabilities=[
        ConversationSearch(source, scope=recall_access, allow_read=True, allow_browse=True),
    ],
)
```

- **Authorization point:** the hook runs only inside each tool call's durable operation (`search`, `read`, and `browse`), never during `get_instructions()` or `prepare_tools`. A model request that makes no history tool call never enters the hook. Input validation (`query`, `since`/`until`, `ref`, `cursor`) runs before entering the hook.
- **Async context manager only:** the hook must return an async context manager (for example decorated with `@asynccontextmanager`); passing an `async def` function or undecorated async generator raises `UserError` at construction so a lock or transaction cannot be accidentally released before the query runs. The 60-second query deadline runs inside the hook and never cancels `__aexit__`, and if `__aexit__` raises, the query result is discarded. Put lock-acquisition timeouts in the hook itself (for example `with anyio.fail_after(...):` around lock acquisition), and shield async cleanup in `finally` if it must survive external cancellation. Under a durable engine such as Temporal, keep `deps` serializable (since activities deserialize `ctx.deps`) and have the hook close over non-serializable resources such as the DB pool instead of reading them from `ctx.deps`.
- **Three scopes:** `'all'`, `'conversation'` (still requires `ctx.conversation_id`, never falls back to `'all'`), or `'none'` (returns a uniform plain-text denial without touching the source, for search, read, and browse). Non-timeout `'all'` and `'conversation'` results under a dynamic hook state the effective scope (notices are clipped to 1,000 characters), and any `ref` or `cursor` issued under `'all'` is re-authorized against the narrowed scope if a later call narrows to `'conversation'` or `'none'`.
- **Optional per-call `source`:** yield `source=` on [`HistoryAccess`][pydantic_ai_harness.conversation_search.HistoryAccess] to run the query over the hook's own transaction/connection (avoiding pool deadlock) or a different store scope (for example after [`ConversationStore.move`](conversation-store.md)). Use [`RunScopedHistorySource`][pydantic_ai_harness.conversation_search.RunScopedHistorySource] when only the source depends on the run, and `HistoryAccess.source` when the source must share the hook's lock or transaction or change together with the scope. Passing `HistoryAccess(scope='none', source=...)` raises `UserError`. Yielding `HistoryAccess(scope='all')` over a `ConversationStoreHistorySource(store, conversation_scope=None)` searches every owner's conversations; multi-tenant apps must bind a per-tenant `conversation_scope` or yield a tenant-scoped `source`.
- **Locking and transcript caveats:** a shared database lock makes the membership check and the history query atomic (the query runs entirely before or entirely after a membership change), but the lock releases before the model writes its reply, and any excerpts already recalled earlier in the same conversation remain in its message history. Re-check the audience before posting, and strip earlier history-tool results or start a new conversation when a thread's audience widens.

### Migrating from the `scope='all'` default

`scope` used to default to `'all'` and now defaults to `'conversation'`. Pass `scope='all'` to keep store-wide search.

## Key options

| Option | Default | Purpose |
| --- | --- | --- |
| `source` | (required) | Where results come from. Use `SnapshotHistorySource(store)` over the store `StepPersistence` writes to, a [`ConversationStoreHistorySource`](#conversation-store), or another [searchable source](#indexed-search). |
| `scope` | `'conversation'` | Restricts search, read, and browse to the calling run's `conversation_id`, `'all'` (only when the source is limited to one principal), or a dynamic async context manager hook `(ctx) -> AbstractAsyncContextManager[HistoryAccess]` decided per call. Passing an `async def` hook raises `UserError`; any other unknown value raises `ValueError`. |
| `max_matches` | `10` | Maximum matching excerpts the search tool returns. |
| `context_lines` | `5` | Messages shown around each match (over a `HistorySource`, within the match's run). |
| `bm25_k1` | `1.5` | `HistorySource` only. BM25 term-frequency saturation. Lucene's `BM25Similarity` uses `1.2`. |
| `bm25_b` | `0.75` | `HistorySource` only. BM25 length normalization (Lucene default). |
| `add_instructions` | `True` | Emit a short instruction telling the model [when to search](#when-the-model-searches) past runs. With `scope='all'` and a `SqliteIndexedHistorySource` whose store has no `max_snapshots_per_run`, it also says not to copy events, decisions or one-off details into memory, because search can find them. If you delete old runs from that store, set this to `False` and write your own instruction. |
| `search_when` | `'when_needed'` | How readily the model is told to search: `'when_needed'` or `'always'`. |
| `domain` | `None` | What the past runs are about, named in the `'always'` instruction. Raises `UserError` with `'when_needed'`, or when blank. |
| `max_scanned_messages` | `2000` | `HistorySource` only. How many of the newest in-scope messages one search scores. Raise it to search further back; each search then holds the event loop longer. |
| `tool_id` | `conversation-search` | Toolset id for the search tool. |

## Telemetry

`ConversationSearch` emits no spans of its own. Each search, read, and browse is a tool call, so core's `execute_tool` span already records its duration, arguments, and result (content behind the usual instrumentation settings). When `scope` is a dynamic hook, each tool call annotates its `execute_tool` span with `pydantic_ai.conversation_search.scope` (`'all'`, `'conversation'`, or `'none'`), recorded regardless of content-capture settings so operators can tell denied or narrowed recall from empty searches.

## Multiple instances

`ConversationSearch` has the default `id` `'conversation_search'`, which keys its instructions and lets
`defer_loading=True` work without setting one. The `id` is separate from `tool_id`, which names the toolset.

Two `ConversationSearch` capabilities with the same `id` must match: identical ones become one, and differing ones
raise a `UserError` when the agent is built, since merging them could widen the corpus one of them was given. To
use two, give each its own `id` and wrap them in [PrefixTools](../capabilities/prefix-tools.md), since both register `search_conversation_history`.

## Limitations

- With `SnapshotHistorySource`, search only reaches what was persisted: history inherited from runs that never ran with `StepPersistence` (for example a long `message_history` from an unpersisted session) is lost if compaction drops it before the first snapshot.
- With `SnapshotHistorySource`, recovering compaction-dropped originals needs the pre-compaction snapshots. A store with bounded snapshot retention (a per-run snapshot cap) can prune them; the search then returns what the surviving snapshots carry.
- With `SnapshotHistorySource`, if a snapshot that dropped messages also repeats an earlier reply word for word, and the provider returned no response ID, the two can be indexed as one.
- With `SnapshotHistorySource`, when compaction edits a message in place, what it wrote is indexed next to the original. `ClearToolResults` does this when it clears a tool result, and when it adds its note to a summary an application wrote: that summary is indexed again after each pass.
- Over a `HistorySource`, the first inherited message that a run changes is indexed again with the change, along with the inherited messages after it. A run changes a message by adding an instruction change to it, by editing it in place in a compaction, or, for an agent with a dynamic system prompt, by generating that prompt again with different text.
- Over a `HistorySource`, the tokenizer splits on word characters, so scripts written without spaces (Chinese, Japanese, Thai) match only a whole unbroken run, not a word inside it.
- Over a `HistorySource`, the corpus is rebuilt on each call from every in-scope run's snapshots, and every run record in the store is listed to apply the scope. A large store or history makes each search proportionally slower, even though only the newest `max_scanned_messages` are scored. A [searchable source](#indexed-search) avoids both. A search that runs longer than 60 seconds stops, and its tool result says it didn't finish rather than reporting no matches, so the model can narrow the search with `run_id`. The same limit applies to a searchable source's `search`.
- With `SnapshotHistorySource`, reading snapshots restores externalized media even though the index only names files; stores with remote media backends pay that fetch per search.

## Further reading

- [Pydantic AI capabilities](../capabilities/overview.md)
- [Conversation Store](conversation-store.md): stores the conversations `ConversationStoreHistorySource` searches
- [Step Persistence](step-persistence.md): stores the history `SnapshotHistorySource` searches
- [Compaction](compaction.md): the capabilities whose dropped messages this one recovers
- [Work Log](work-log.md): a log of tool calls with their full results

## API reference

::: pydantic_ai_harness.conversation_search.ConversationSearch

::: pydantic_ai_harness.conversation_search.CONVERSATION_SEARCH_KIND

::: pydantic_ai_harness.conversation_search.ConversationStoreHistorySource

::: pydantic_ai_harness.conversation_search.HistoryMatches

::: pydantic_ai_harness.conversation_search.SearchableHistorySource

::: pydantic_ai_harness.conversation_search.HistoryMatch

::: pydantic_ai_harness.conversation_search.SqliteIndexedHistorySource

::: pydantic_ai_harness.conversation_search.LogfireHistorySource

::: pydantic_ai_harness.conversation_search.RunScopedHistorySource

::: pydantic_ai_harness.conversation_search.RunScope

::: pydantic_ai_harness.conversation_search.HistoryAccess

::: pydantic_ai_harness.conversation_search.ScopeHook
