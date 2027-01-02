---
title: Conversation Stores
description: "Save Pydantic AI conversations between runs in SQLite, PostgreSQL or MongoDB, with each message stored once and conflicting saves caught."
---

# Conversation Stores

SQLite, PostgreSQL and MongoDB backends of Pydantic AI's
[`ConversationStore`][pydantic_ai.conversation_store.ConversationStore], for saving a chat and loading it again
later. [Storing conversations](../persistence.md#using-a-conversation-store) covers how a conversation store works;
this page covers what each backend stores and how. This is supporting infrastructure, not a capability: nothing on
this page mounts on `Agent(capabilities=[...])`.

[Step Persistence](step-persistence.md) is a different thing: it records what each run did so a run can be
recovered, and isn't meant for storing sessions.

!!! note "Import path"
    Import the stores from their submodule; there is no top-level `pydantic_ai_harness` re-export:

    ```python
    from pydantic_ai_harness.conversation_store import (
        MongoConversationStore,
        PostgresConversationStore,
        SqliteConversationStore,
    )
    ```

```mermaid
flowchart TB
    accTitle: Conversation Stores: save a conversation and load it again
    accDescr: Your application loads a Conversation by ID from a conversation store, runs the agent with it, and saves the resulting conversation back. The SQLite, PostgreSQL or MongoDB store keeps each conversation as a record and a log of entries in its database, with each message stored once. A save from a stale revision raises ConversationConflict instead of overwriting.
    app(["your application"])
    agent["agent.run(<br/>conversation=...)"]
    store["SqliteConversationStore<br/>PostgresConversationStore<br/>MongoConversationStore"]:::capability
    db[("database<br/>records and entries,<br/>each message once")]:::external
    conflict["ConversationConflict"]:::blocked
    app -->|"load(id)"| store
    app <-->|"conversation,<br/>result.conversation"| agent
    app -->|"save(conversation)"| store
    store <--> db
    store -.-x|"stale revision"| conflict
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Storing conversations

`SqliteConversationStore`, `PostgresConversationStore`, and `MongoConversationStore` store a whole
[`Conversation`][pydantic_ai.conversation.Conversation] between runs. They implement Pydantic AI's
[`ConversationStore`][pydantic_ai.conversation_store.ConversationStore], which keeps a conversation as a log of
messages and stores each one once: continuing a conversation appends only its new messages, and a
[`fork`][pydantic_ai.conversation_store.ConversationStore.fork] shares the history it keeps rather than copying it.

```python
import asyncio
import sqlite3

from pydantic_ai import Agent, Conversation
from pydantic_ai_harness.conversation_store import SqliteConversationStore

store = SqliteConversationStore(connection=sqlite3.connect(':memory:', check_same_thread=False))
agent = Agent('{{ openai:medium }}')


async def chat(conversation_id: str, prompt: str) -> str:
    conversation = await store.load(conversation_id) or Conversation(conversation_id=conversation_id)
    result = await agent.run(prompt, conversation=conversation)
    await store.save(result.conversation)
    return result.output


async def main():
    await chat('support-42', 'What is the capital of France?')
    await chat('support-42', 'And of Germany?')


asyncio.run(main())
```

A save is checked against the conversation's [`revision`][pydantic_ai.conversation.Conversation.revision], which
`load` sets and a run carries through to its result. When someone else saved the conversation in between, or a
conversation with that ID already exists, `save` raises
[`ConversationConflict`][pydantic_ai.conversation_store.ConversationConflict] instead of overwriting it. `save` advances
the revision of the conversation you pass it, so keep that conversation in a variable to save again or continue from.

A conversation's `scope` is kept on its record only. Entries, messages and branches have none, and a message that
conversations in two scopes hold is stored once. So `scope` filters what the store returns, and isolating tenants
stays with your application: row-level security on the entries or messages tables would make a second tenant's
`load` fail.

Each message's JSON is stored once, keyed by its SHA-256, however many conversations hold it. Binary and text parts
at or above `media_threshold_bytes` (64 KiB by default) are externalized like step snapshots' (see
[Persisting media](step-persistence.md#persisting-media)). The constructors take the same connection arguments as the matching
[step store](step-persistence.md#backends), except that `PostgresConversationStore` also accepts a `connection=`:

- `SqliteConversationStore(database= or connection=, search_index=False)`: tables `conversation_records`, `conversation_entries`,
  `conversation_messages`, and `conversation_branches`. A save writes its new entries and the record in one
  transaction. Deleting a conversation also deletes the entries and messages no other conversation's history or
  branches use, including the branches it left. Pass `search_index=True` (requires SQLite FTS5) to also maintain
  `conversation_entry_search`, `conversation_entry_search_state`, and their FTS5 virtual tables for
  [`ConversationSearch`](conversation-search.md), and call `await store.reindex_search()` to backfill existing
  entries or refresh stale rows after an upgrade that changes rendering or tokenization. Every store writing to an
  indexed database must set `search_index=True`, or unindexed saves leave the index stale until the next
  `reindex_search()`. Once those tables and triggers exist in a database, deleting conversations from it requires
  SQLite compiled with FTS5 even through a `search_index=False` store until the trigger and search tables are dropped.
- `PostgresConversationStore(pool, table='step_persistence', search_index=False)`, or with `connection=` in place of `pool`: tables `{table}_conv_records`,
  `{table}_conv_entries`, `{table}_conv_messages`, and `{table}_conv_branches`, which don't clash with `PostgresStepStore`'s, so the two
  can share a prefix. Saves and deletes work as for SQLite. A save, branch or fork that continues from
  an entry a concurrent delete is removing raises `ConversationConflict`; a message the delete is removing is written again.
  On a pool, each write sets `READ COMMITTED` itself, so a race with another write raises `ConversationConflict` or
  succeeds even on a pool that defaults to a stricter isolation level, where it would fail with a serialization error.
  Pass `search_index=True` to also maintain `{table}_conv_entry_search` and `{table}_conv_entry_state` with
  `GIN (tsv)` indexes (cleaned up via `ON DELETE CASCADE`), and call `await store.reindex_search()` to backfill
  existing entries or refresh stale rows after an upgrade that changes rendering or tokenization. Every store
  writing to an indexed database must set `search_index=True`, or unindexed saves leave the index stale until the
  next `reindex_search()`.
- `MongoConversationStore(client= or db_url=, database=...)`: collections `conversation_records`,
  `conversation_entries`, and `conversation_messages`. The store uses no transactions, so deleting a conversation
  deletes only its record: without one, it can't tell an entry no conversation uses from one a concurrent save or
  fork is about to point at. Its entries and messages stay.

All three support [`update`][pydantic_ai.conversation_store.ConversationStore.update]. A conversation's title and
metadata are stored beside its record, so a save leaves what `update` set even when the save read the conversation
first.

Externalized media is never deleted, as for step snapshots.

## Saving in your own transaction

`SqliteConversationStore` and `PostgresConversationStore` take a caller-owned `connection=` in place of a database
path or a pool. Every call then runs in the transaction you have open on that connection, so a conversation is
committed or rolled back with your own writes, such as a usage row that points at an entry, and runs under the
settings you made on the connection, such as the `SET LOCAL` values a row-level security policy on the records table
reads.

```python
import asyncpg

from pydantic_ai import Conversation
from pydantic_ai_harness.conversation_store import PostgresConversationStore


async def save_with_usage(pool: asyncpg.Pool, conversation: Conversation, tokens: int) -> None:
    async with pool.acquire() as connection, connection.transaction():
        store = PostgresConversationStore(connection=connection)
        entries = await store.save(conversation)
        await connection.execute(
            'INSERT INTO usage (conversation_id, entry_id, tokens) VALUES ($1, $2, $3)',
            conversation.conversation_id,
            entries[-1].id,
            tokens,
        )
```

On a connection:

- A save or delete runs in a savepoint, so a [`ConversationConflict`][pydantic_ai.conversation_store.ConversationConflict] undoes what that call wrote to the conversation tables and
  your transaction stays usable. Media the call externalized stays, as on a pool. With asyncpg, open the transaction with `connection.transaction()`: it refuses to open a savepoint in one
  started with a `BEGIN` statement.
- A store's calls take turns on the connection, since it runs one statement at a time. Don't use the connection
  yourself, or through a second store, while a call is running.
- `PostgresConversationStore` holds the locks on the histories a save or delete touches until your transaction
  ends, and other saves and deletes of the conversations sharing those histories, such as forks, wait for them, so
  keep the transaction short.
- Tables created on first use belong to your transaction too: they are rolled back with it, and until it ends
  another store creating the same tables waits. To avoid that, create them first, with a store on a pool or a call
  outside a transaction. `PostgresConversationStore` can't tell whether the tables it finds are committed, so on a
  connection it looks for them on every call.
- `save` advances the [`revision`][pydantic_ai.conversation.Conversation.revision] of the conversation you pass it. After a rollback the stored conversation doesn't
  have that revision, so load the conversation again before you save it again.

## A full transcript and a compacted context

If you reload a `ConversationStore` that keeps the full history (every summarized message plus each summary) on every run, a summarizing capability sees the full uncompacted history again and summarizes on every run ([#15061](https://github.com/pydantic/pydantic-ai/issues/15061)).

To keep both a full, append-only transcript for a UI and a compacted context for the agent, store them separately after each run:

1. **Agent context:** persist `result.all_messages()` (the compacted history) and pass it back as `message_history`. Compaction then triggers again only when the compacted history crosses the threshold again.
2. **UI transcript:** append to a separate log you never rewrite using `result.compactions`. Each [`CompactionRecord.summarized`][pydantic_ai.messages.CompactionRecord.summarized] holds the messages a compaction replaced (see [`store_run`](../capabilities/compaction.md#storing-the-full-conversation)).

```python {title="split_transcript_and_context.py"}
from typing import Any

from pydantic_ai import CompactionRecord, ModelMessage
from pydantic_ai.agent import AgentRunResult


def record_run(
    transcript: list[ModelMessage | CompactionRecord],
    previous_context: list[ModelMessage],
    result: AgentRunResult[Any],
) -> list[ModelMessage]:
    """Append this run to the UI transcript and return the compacted history for the next run."""
    position = len(previous_context)
    for record in result.compactions:
        assert record.summarized is not None
        transcript.extend(record.summarized[position:])
        transcript.append(record)
        position = record.kept_from + max(0, position - len(record.summarized))
    transcript.extend(result.all_messages()[position:])
    return result.all_messages()
```

## Related

- [Storing conversations](../persistence.md#using-a-conversation-store): how a conversation store works, in core.
- [Step Persistence](step-persistence.md): recording and recovering runs, and
  [moving sessions](step-persistence.md#moving-sessions-to-a-conversationstore) from it to a conversation store.
- [Media Externalization](media.md): where large binary and text parts go.
