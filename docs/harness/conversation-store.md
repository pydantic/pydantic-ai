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

Reads check each stored message against its SHA-256 key. After a message row is edited by hand, or corrupted, `load`, `load_entries`, `read_entry`, `read_history`, `branch` and `fork` raise `ValueError` (`stored message digest mismatch for <sha256>`) when they read it, in every conversation that shares the row. This includes a row you edited on purpose, say to redact it. A conversation that holds it can't be loaded whole, branched or forked: `branch` and `fork` read the whole history first, so you can't fork from before that message either. `list_conversations` still works. A `conversation_search` leaves the conversation out and logs a warning.

Four ways out:

- Restore the row.
- `delete` the conversation. On MongoDB, `delete` keeps the message in `conversation_messages`, so remove it there too before you save that message again.
- `load(limit=n)` with a window that doesn't reach back to the message, then save it to continue the conversation (a full load still raises).
- To redact a message and keep the conversation loadable, insert the redacted message under its own SHA-256 key, point the conversation's entries at that key, then delete the old row. Every conversation sharing the message needs its entries changed. Media stored outside the message stays in the media store, so remove it there too if nothing else uses it.

`save` doesn't check the rows it reads to compare, so a finished run's new messages are still saved, and it doesn't repair the row. A store of your own that wraps one of these does check them, so its `save` can raise when it has to compare against that message. Externalized media is not part of this check, and the step stores do not check their messages. A Postgres `message` column changed to `JSONB` fails every read, and changing it back to `TEXT` does not restore the original text. This catches hand edits and corruption. It is not authentication: anyone who can write the table can also write a matching key.

Each message's JSON is stored once, keyed by its SHA-256, however many conversations hold it. Binary and text parts
at or above `media_threshold_bytes` (64 KiB by default) are externalized like step snapshots' (see
[Persisting media](step-persistence.md#persisting-media)). The constructors take the same connection arguments as the matching
[step store](step-persistence.md#backends), except that `PostgresConversationStore` also accepts a `connection=`:

- `SqliteConversationStore(database= or connection=)`: tables `conversation_records`, `conversation_entries`,
  `conversation_messages`, and `conversation_branches`. A save writes its new entries and the record in one
  transaction. Deleting a conversation also deletes the entries and messages no other conversation's history or
  branches use, including the branches it left.
- `PostgresConversationStore(pool, table='step_persistence')`, or with `connection=` in place of `pool`: tables `{table}_conv_records`,
  `{table}_conv_entries`, `{table}_conv_messages`, and `{table}_conv_branches`, which don't clash with `PostgresStepStore`'s, so the two
  can share a prefix. Saves and deletes work as for SQLite. A save, branch or fork that continues from
  an entry a concurrent delete is removing raises `ConversationConflict`; a message the delete is removing is written again.
  On a pool, each write sets `READ COMMITTED` itself, so a race with another write raises `ConversationConflict` or
  succeeds even on a pool that defaults to a stricter isolation level, where it would fail with a serialization error.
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

## Related

- [Storing conversations](../persistence.md#using-a-conversation-store): how a conversation store works, in core.
- [Step Persistence](step-persistence.md): recording and recovering runs, and
  [moving sessions](step-persistence.md#moving-sessions-to-a-conversationstore) from it to a conversation store.
- [Media Externalization](media.md): where large binary and text parts go.
