---
title: Step Persistence
description: "Save Pydantic AI agent run snapshots to memory, files, SQLite, MongoDB, or PostgreSQL so you can resume or fork a run after a crash, with a ledger of tool side effects."
---

# Step Persistence

Use Step Persistence to resume an agent run or fork it from an earlier step, in the same process or another one, including after a crash, or to continue a delegate's investigation with a follow-up question. `StepPersistence` snapshots the run's message history at every settled step and on failure, to memory, files, SQLite, MongoDB, PostgreSQL, or your own store, and keeps an append-only step-event trail and a ledger of tool side effects, so after a crash you can tell which tool calls completed and which may or may not have run.

Snapshots hold only the message history. Capability state, workspace files, and resuming from the middle of a step are not covered. For recovery inside a step, also run the agent on [durable execution](../durable_execution/overview.md).

!!! note "Storing sessions"
    To store a chat session or any other conversation you pick up later, use core's [`ConversationStore`](../persistence.md#using-a-conversation-store): it keeps the conversation's usage and deferred tool requests along with its messages, stores each message once, and catches conflicting saves. `StepPersistence` remains supported for recovering runs: the step-event trail, the tool-effect ledger, and continuing or forking a run from a settled step. To move sessions you already stored with it, see [Moving sessions to a `ConversationStore`](#moving-sessions-to-a-conversationstore).

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/step_persistence/)

```mermaid
flowchart TB
    accTitle: Step Persistence: save a run so you can continue or fork it later
    accDescr: An agent run goes through StepPersistence hooks, which write RunRecord, StepEvent, tool-effect, and complete snapshot records to a StepStore. If the worker crashes mid-tool-call, the in-flight tool effect stays started. Later, your code calls list_runs and continue_run or fork_run to load the latest complete snapshot from the StepStore and start a new Agent.run with message_history.
    run(["Agent.run"])
    hooks["StepPersistence hooks<br/>RunRecord, StepEvents,<br/>tool effects, snapshots"]:::capability
    store[("StepStore<br/>runs, events,<br/>snapshots, tool effects")]:::external
    crash["worker crashes mid-tool<br/>in-flight effect stays started"]:::blocked
    recover["list_runs,<br/>continue_run / fork_run"]:::capability
    next(["new Agent.run<br/>message_history=history"])
    run --> hooks
    hooks -->|"record each step"| store
    hooks -.-x|"mid-tool crash"| crash
    store -->|"later: latest complete snapshot"| recover
    recover --> next
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## What it gives you

1. **Append-only step events.** Run start and end, model requests, tool calls, and failures append `StepEvent`s, so a run killed mid-tool-call still leaves a trail.
2. **Continuable snapshots.** A `ContinuableSnapshot` is saved at each settled node boundary and on failure, with `state` `complete` when every [`ToolCallPart`][pydantic_ai.messages.ToolCallPart] has a matching result and `interrupted` otherwise (for example, after a crash mid-tool-cycle). `latest_snapshot` and `continue_run` skip `interrupted` snapshots unless you pass `include_interrupted=True`. Pass `messages` to `Agent.run(message_history=...)` to continue or fork.
3. **Tool-effect ledger.** Each tool call's `started`, `completed`, or `failed` status is recorded against `(run_id, tool_call_id)`; a tool that raises, including `ModelRetry` or `ToolFailed`, is `failed`. After a crash, a `started` record with no terminal update is `unknown_after_crash`: the side effect may or may not have happened.
4. **Lineage metadata.** `conversation_id` (sequence) and `parent_run_id` (hierarchy) are independent axes; see [Three-level identity](#three-level-identity).

## Quick start

```python
import asyncio

from pydantic_ai import Agent
from pydantic_ai_harness import StepPersistence
from pydantic_ai_harness.step_persistence import InMemoryStepStore

store = InMemoryStepStore()
librarian = Agent(
    '{{ openai:medium }}',
    capabilities=[StepPersistence(store=store, agent_name='code_librarian')],
)


async def main():
    await librarian.run('Find ThinkingPartDelta and confirm the callable allowance')


asyncio.run(main())
```

Each [`Agent.run`][pydantic_ai.agent.Agent.run] call gets its own `run_id`, matching [`RunContext.run_id`][pydantic_ai.tools.RunContext]; group turns with `conversation_id=` (see [Three-level identity](#three-level-identity)). Per call, `run_id` resolves as:

- **Explicit `run_id='libr-1'`** is used as-is, for a deterministic id in tests, replay, debugging, or a one-off script. Reusing it on one capability instance across `.run()` calls raises `ValueError` in `before_run`: the ledger is keyed by `(run_id, tool_call_id)` and providers reuse deterministic tool-call ids, so a collision would erase the `unknown_after_crash` signal.
- **`agent_name` set, `run_id` unset** derives a path-safe base64url encoding of the complete `(agent_name, ctx.run_id)` pair. It is injective within `FileStepStore`'s 200-character limit, so replay addresses the same stored run without collisions. A longer derived id raises `ValueError` on every store.
- **Neither set** uses `ctx.run_id`. A missing context run id raises `RuntimeError`, since inventing one would disconnect replayed writes.

The run record, events and snapshots carry `agent_name`, falling back to the agent's `name` (inferred from the variable name without `Agent(name=...)`). The fallback doesn't change the store key, so a run stays addressable by the id passed to or returned from `Agent.run`.

## Durable execution

`StepPersistence` and a durable execution engine recover from different failures:

- **`StepPersistence`** needs no engine: after a crash, your code passes the latest complete snapshot from `continue_run` or `fork_run` to a new `Agent.run(message_history=...)` in any process. The in-flight step is not retried; its tool calls show up as `started` effects, and you decide whether redoing them is safe.
- **A [durable engine](../durable_execution/overview.md)** replays the run after a restart and retries the call that was in flight.

Use `StepPersistence` alone when resuming from the last settled step is enough, a durable engine when a run must finish without your code restarting it (even mid-step), and both to keep the run alive and also keep a history to inspect, continue, or fork.

The capability id is `step_persistence`, so it attaches alongside a Pydantic AI durability capability without `id=`; pass one only when an agent has several `StepPersistence` instances.

Six store calls are durable operations: registration identity, run registration, event append, snapshot save, tool-effect start, and tool-effect completion or failure. Timestamps are read inside them, so replay reuses journaled values instead of the workflow wall clock, and a retried registration is idempotent while a distinct reuse of the run id still fails. Capability-written events and snapshots carry deterministic per-run idempotency keys that every built-in store applies once; records created with `idempotency_key=None` are always appended. Snapshot keys combine a per-run save sequence with `step_index` and `state`, so replay reproduces them while distinct snapshots at the same step and state keep their order. A tool call's event is keyed on `step_index`, its kind and the call's ID, not on the order parallel calls start or finish in, so a recovery that runs them again in another order, such as a retried Prefect flow, records each one once. The sequences live on the run, in a run-scoped [`CapabilityState`](../capabilities/custom.md#per-run-state-isolation), and the hooks that advance them run in workflow code, so a replay or recovery counts the journaled writes again in the same order.

!!! warning "Compatibility impact: recorded tool-failure operations"
    Recording a tool call that raises `ModelRetry` or `ToolFailed` as `failed` adds a tool-effect failure and an event append to the recorded operation sequence. Before upgrading, let in-flight DBOS or Temporal runs that already made such a call finish, or deploy the upgrade as a new DBOS application version or with [Temporal worker versioning](https://docs.temporal.io/production-deployment/worker-deployments/worker-versioning). Set the DBOS `application_version` explicitly: the computed one does not change with a library upgrade. Replaying an older run with the new code raises `DBOSUnexpectedStepError` on DBOS and a nondeterminism error on Temporal.

For one logical agent serving many turns (the orchestrator pattern), use `conversation_id`, not a shared `run_id`:

```python
import asyncio

from pydantic_ai import Agent
from pydantic_ai_harness import StepPersistence
from pydantic_ai_harness.step_persistence import InMemoryStepStore

store = InMemoryStepStore()
orchestrator = Agent(
    '{{ openai:medium }}',
    capabilities=[StepPersistence(store=store, agent_name='orchestrator')],
)


async def main():
    for turn in turns:
        await orchestrator.run(turn, conversation_id='orch-conv')

    # One record per turn, oldest first:
    records = await store.list_runs(conversation_id='orch-conv')
    assert len(records) == len(turns)


asyncio.run(main())
```

## Three-level identity

The capability mirrors Pydantic AI's identity stack:

| Concept | Definition | Granularity |
| --- | --- | --- |
| `conversation_id` | The dialogue: the `conversation_id=` passed to `Agent.run`, else the most recent one on `message_history`, else a fresh UUID7. | sequence of runs |
| `run_id` | One `Agent.run` invocation. | one step in the sequence |
| `step_index` | Graph-node count within a run (`ctx.run_step`). | one node within one run |

`StepEvent.conversation_id` and `RunRecord.conversation_id` come from `ctx.conversation_id`, so three `.run()` calls sharing one `conversation_id` produce three `run_id`s, queryable as a group:

```python
import asyncio


async def main():
    runs = await store.list_runs(conversation_id='conv-abc')
    assert len(runs) == 3  # oldest first


asyncio.run(main())
```

## Continuing a delegate's investigation

`continue_run` loads the most recent settled snapshot for Pydantic AI's existing `message_history=`, rather than adding a parallel mechanism:

```python
import asyncio

from pydantic_ai import Agent
from pydantic_ai_harness import StepPersistence
from pydantic_ai_harness.step_persistence import InMemoryStepStore, continue_run

store = InMemoryStepStore()
librarian = Agent(
    '{{ openai:medium }}',
    capabilities=[StepPersistence(store=store, agent_name='code_librarian')],
)


async def main():
    # Tag the first turn with a conversation id so the follow-up can find it.
    await librarian.run(
        'Find ThinkingPartDelta and confirm the callable allowance',
        conversation_id='libr-conv',
    )

    # Later, possibly in a different process:
    prior_run = (await store.list_runs(conversation_id='libr-conv'))[-1].run_id
    history = await continue_run(store, run_id=prior_run)
    await librarian.run(
        'Read _apply_provider_details_delta and check the path',
        message_history=history,
        conversation_id='libr-conv',  # keep the conversation grouping
    )


asyncio.run(main())
```

`fork_run(store, run_id=...)` returns the same messages, for branching a new logical run from that snapshot (with a fresh `run_id` and usually a fresh `conversation_id`).

### What "safe to continue from" means

By default `continue_run` returns the latest `complete` snapshot, whose tool work was settled when captured. Snapshots are written:

- after every `CallToolsNode` whose tool calls all returned, with the pending tool-return request folded in, so the point is saved before the next model request is sent;
- at `after_run`, if the run ended past that boundary (it reached none, or an [`Agent.run_stream`][pydantic_ai.agent.Agent.run_stream] closing response landed after the last one);
- on failure, from the live history if it contains a model response (with `capture_frontier=True`, any messages): `complete` when a model request raises after a clean tool cycle, `interrupted` (carrying every completed cycle) after a crash mid-tool-cycle.

An `interrupted` snapshot can be sent, but may not be safe. Resuming it without a new prompt re-executes the pending calls. With a new prompt, pending calls are closed out with a synthesized `interrupted` return if some of their batch returned; if none did, the run raises [`UserError`][pydantic_ai.exceptions.UserError] rather than abandon them, so close them out first with [`repair_messages`][pydantic_ai.messages.repair_messages]. Neither path tells you whether the original side effect happened; the tool-effect ledger does. So check `list_unresolved_tool_effects` before passing `include_interrupted=True` to `continue_run`, `fork_run`, or `latest_snapshot`. With no matching snapshot, `continue_run` raises `LookupError`.

## Run lineage: `parent_run_id`

`parent_run_id` is a lineage label on every `StepEvent` and `RunRecord`, not a functional dependency; `store.list_runs(parent_run_id='orch-1')` returns that orchestrator's delegate runs. In-process, it is inferred: when an orchestrator's tool awaits a delegate's `Agent.run(...)`, the delegate reads the orchestrator's `run_id` from a `ContextVar` set by the orchestrator's `wrap_run`:

```python
import asyncio

from pydantic_ai import Agent
from pydantic_ai_harness import StepPersistence
from pydantic_ai_harness.step_persistence import InMemoryStepStore

store = InMemoryStepStore()
orchestrator = Agent(
    '{{ openai:medium }}',
    capabilities=[StepPersistence(store=store, agent_name='orchestrator')],
)
librarian = Agent(
    '{{ openai:medium }}',
    capabilities=[StepPersistence(store=store, agent_name='code_librarian')],
)


@orchestrator.tool_plain
async def ask_librarian(question: str) -> str:
    result = await librarian.run(question)  # parent_run_id auto-filled
    return result.output


async def main():
    # Tag the orchestrator turn so the lookup below can find its run_id.
    await orchestrator.run(
        'Where is ThinkingPartDelta defined?',
        conversation_id='orch-conv',
    )

    # Every librarian run now points at the orchestrator's run_id:
    orch_run_id = (await store.list_runs(conversation_id='orch-conv'))[-1].run_id
    delegates = await store.list_runs(parent_run_id=orch_run_id)
    print([run.agent_name for run in delegates])


asyncio.run(main())
```

Set `parent_run_id=` to override it, as for cross-process delegation, where `ContextVar`s don't propagate. It is independent of `conversation_id`: orchestrator and delegate usually have different conversations (one with the user, one with itself) but a parent-child link.

## Inspecting a run tree

`list_runs` returns matches sorted by `started_at` ascending on every backend, so `[-1]` is the most recent.

```python
import asyncio


async def main():
    # Every delegate of one orchestrator run (chronological)
    delegates = await store.list_runs(parent_run_id='orch-3f2a')

    # Every run in one dialogue (multi-turn conversation across many .run() calls)
    turns = await store.list_runs(conversation_id='conv-abc')
    print(turns[-1].run_id)  # the latest turn

    # Filters combine (AND):
    print(await store.list_runs(parent_run_id='orch-3f2a', conversation_id='libr-conv'))

    # Detail per run:
    run_id = delegates[0].run_id
    print(await store.list_events(run_id=run_id))
    print(await store.latest_snapshot(run_id=run_id))
    print(await store.list_unresolved_tool_effects(run_id=run_id))


asyncio.run(main())
```

## Failure recovery

```python
import asyncio


async def main():
    # An earlier delegate run died mid-investigation.
    unresolved = await store.list_unresolved_tool_effects(run_id='libr-3f2a')
    for record in unresolved:
        # status == 'started' with no terminal update: unknown_after_crash.
        print(f'tool {record.tool_name} ({record.tool_call_id}) may or may not have run')
        print(f'  idempotency_key={record.idempotency_key}  effect_summary={record.effect_summary}')

    # If the unresolved tools were read-only and safe to redo, continue the run:
    history = await continue_run(store, run_id='libr-3f2a')
    await librarian.run('continue investigating', message_history=history, conversation_id='libr-conv')

    # If side effects might have happened, fork a fresh attempt (new agent_name / conversation_id):
    history = await fork_run(store, run_id='libr-3f2a')

    # After checking those effects, resume from the interrupted frontier (crashed cycle included):
    history = await continue_run(store, run_id='libr-3f2a', include_interrupted=True)


asyncio.run(main())
```

Side-effect deduplication is the orchestrator's responsibility. Tools that write external state should annotate their in-flight `ToolEffectRecord`:

```python
from pydantic_ai import RunContext
from pydantic_ai_harness.step_persistence import annotate_tool_effect


@orchestrator.tool
async def set_label(ctx: RunContext[Deps], issue: int, label: str) -> str:
    await annotate_tool_effect(
        store,
        ctx,
        idempotency_key=f'issue-{issue}::label::{label}',
        effect_summary=f'set label {label!r} on issue #{issue}',
    )
    await github.set_label(issue, label)  # the actual side effect
    return 'ok'
```

`annotate_tool_effect` reads the active `run_id` from the `StepPersistence` `ContextVar` and `tool_call_id` / `tool_name` from `ctx`, and merges the metadata into the existing record; outside a `StepPersistence`-wrapped tool call it does nothing. The terminal `completed` / `failed` entry keeps both fields.

## Compaction receipt handles

`StepPersistence.compaction_transcript_handle()` gives compaction receipts the current `run_id`. It identifies this store's persisted run history but does not guarantee the pre-compaction transcript remains: snapshots may already hold compacted history, and retention may delete older ones.

## Backends

- `InMemoryStepStore`: process-local; for tests.
- `FileStepStore(directory)`: one directory per run, `<directory>/<run_id>/`:
    - `run.json`: the `RunRecord` (lineage)
    - `events.jsonl`: append-only `StepEvent`s
    - `tool_effects.jsonl`: append-only `ToolEffectRecord`s
    - `snapshot-keys.jsonl`: replay-suppression keys, kept through snapshot pruning
    - `snapshots/{seq}.json`: `ContinuableSnapshot`s, named by a per-run counter rather than `step_index`, which resets to 0 each `Agent.run` call and would collide when a `run_id` is reused.
    - `instructions/{sha256}.json`: distinct `ModelRequest.instructions` of 1 KiB or more, keyed by SHA-256.
- `SqliteStepStore(database='runs.db')`: one SQLite file with tables `runs`, `events`, `snapshots`, `snapshot_idempotency_keys`, `tool_effects`, `snapshot_messages`, `snapshot_message_refs`, `snapshot_instructions`, and `snapshot_message_instructions` (see [Storing each message once](#storing-each-message-once)), and `media` (see [Persisting media](#persisting-media)). It uses WAL mode; a write waits up to 30 seconds for another writer, such as another process, before raising `database is locked`. `tool_effects` upserts per `(run_id, tool_call_id)` (latest state wins); snapshots use `AUTOINCREMENT seq`. Older databases gain the snapshot `state` column on open, existing rows reading as `complete`. Pass `connection=` instead of `database=` to share a `sqlite3.Connection`, opened with `check_same_thread=False` because hooks run on a worker thread; the store leaves its busy timeout and journal mode as you set them.
- `MongoStepStore(client= or db_url=, database=...)`: collections `runs`, `events`, `snapshots`, `snapshot_messages`, `snapshot_instructions`, `snapshot_idempotency_keys`, `tool_effects`, and `counters` (atomic `$inc` allocates `seq`). Registration atomically inserts `runs._id = run_id`; a duplicate raises `ValueError`. Needs the `mongodb` extra (`pymongo>=4.17.0`). Pass a shared `AsyncMongoClient` as `client=`, or a connection string as `db_url=`, in which case the store owns the client; release it with `await store.aclose()`. A store-owned client adds `pydantic-ai-harness` and its version to the driver metadata of the MongoDB connection handshake, which server logs show; a `client=` you pass is left as you configured it. Parts at or above `media_threshold_bytes` go to a `MongoMediaStore` on the same client by default. The threshold is per value, so a message of many smaller parts can still exceed MongoDB's 16 MiB document limit and fail on insert; lower it if that is a risk.
- `PostgresStepStore(pool, table='step_persistence')`: tables `{table}_runs`, `{table}_events`, `{table}_snapshots`, `{table}_snapshot_keys`, `{table}_messages`, `{table}_instructions`, `{table}_tool_effects`, and `{table}_media` (see [Persisting media](#persisting-media)); `table` is a prefix. `pool` is a caller-owned asyncpg-compatible pool: the harness imports no driver, defines no extra for one, and never closes the pool. Registration inserts on the `run_id` primary key; a duplicate raises `ValueError`. Events and snapshots are ordered by a `BIGINT GENERATED ALWAYS AS IDENTITY` `seq` that keeps counting when `ctx.run_step` resets. `{table}_snapshot_keys` keeps replay-suppression keys through snapshot pruning; `{table}_tool_effects` upserts per `(run_id, tool_call_id)`. Timestamps and JSON are `TEXT`.

`from_spec(backend='file')` and `from_spec(backend='sqlite')` default to `.pydantic-ai-harness/step-persistence` and `.pydantic-ai-harness/step-persistence.db`, relative to the agent process's current directory on the machine running the agent, not in the workspace. When a local workspace shares that directory, `FileSystem`'s default read-only patterns cover it (see its [security model](filesystem.md#security-model)); `Shell` can still write there. It is git-ignored only once another harness capability has created `.pydantic-ai-harness/.gitignore`. A store at the old `.step-persistence` or `.step-persistence.db` default stays in use until the new one exists.

All implement the async `StepStore` protocol. File and SQLite I/O runs through `anyio.to_thread`, so hooks never block the event loop; Mongo and Postgres are natively async.

`FileStepStore` validates `run_id` against `[A-Za-z0-9_.-]{1,200}` and rejects `..` to prevent path traversal; still sanitize user-controlled IDs.

### What `MongoStepStore` creates on first write

On its first write, `MongoStepStore` creates the indexes its collections need (the default `MongoMediaStore` creates its own; see [Media Externalization](media.md)). Before pointing the store at an existing deployment:

- The connecting user needs index-creation privileges; a restricted Atlas role fails on the first write, not at construction.
- Unique index creation fails if `tool_effects` already holds duplicate `(run_id, tool_call_id)` pairs.
- Building indexes on populated collections adds latency and I/O on that first call.
- `RunRecord.metadata` and `StepEvent.metadata` keys containing `.` or starting with `$` require [MongoDB 5.0 or later](https://www.mongodb.com/docs/manual/core/dot-dollar-considerations/), and keys containing a NULL byte are rejected client-side by the BSON encoder.

Install MongoDB support:

```bash
pip/uv-add "pydantic-ai-harness[mongodb]"
```

### What `PostgresStepStore` creates on first use

Each store instance creates its tables and indexes with `CREATE ... IF NOT EXISTS` on its first operation, reads included (the default `PostgresMediaStore` creates `{table}_media` on its own first use). Before pointing the store at an existing database:

- Schema creation is skipped when all of the store's tables already exist, so only the initial creator needs `CREATE` on the schema. After that, a role with `SELECT`, `INSERT`, `UPDATE`, and `DELETE` on the tables is enough, plus `SELECT` and `INSERT` on `{table}_media` unless you pass `media_store=None`. A role without `CREATE` on a database missing a table fails on the first operation, not at construction.
- Processes starting together serialize schema creation rather than colliding in the catalog.
- `table` must match `[a-z_][a-z0-9_]*` and be at most 40 characters, so derived names fit PostgreSQL's 63-byte identifier limit; lowercase only, since PostgreSQL folds unquoted identifiers. Anything else raises `ValueError` at construction.
- There is no migration: an existing same-named table with a different layout is left as is, and fails on the first statement that references a missing column.

`PostgresStepStore` takes the driver-neutral `PostgresPool` protocol (exported from `pydantic_ai_harness.media`), so you install and manage a driver yourself, for example:

```bash
pip/uv-add asyncpg
```

```python
import asyncpg

from pydantic_ai_harness import StepPersistence
from pydantic_ai_harness.step_persistence import PostgresStepStore


async def build_persistence() -> tuple[StepPersistence, asyncpg.Pool]:
    pool = await asyncpg.create_pool('postgres://localhost/app')
    persistence = StepPersistence(store=PostgresStepStore(pool), agent_name='code_librarian')
    return persistence, pool
```

Call `build_persistence` at startup and close the pool at shutdown; the store does not manage it.

## Bounding snapshot growth

Each settled tool-call step writes a full-history snapshot keyed by an incrementing `seq`, and nothing is pruned by default, so a long `Agent.run` keeps growing storage. All five stores accept `max_snapshots_per_run: int | None` (default `None`, unbounded). With `N >= 1`, each `save_snapshot` prunes the run to:

- the newest `N` snapshots by `seq`,
- the newest snapshot overall (serves `latest_snapshot(include_interrupted=True)`),
- the newest `complete` snapshot (serves the default read path).

The last two keep both read modes working, so the retained set can exceed `N` when the newest `N` are all `interrupted`. `from_spec(..., max_snapshots_per_run=N)` forwards the bound for `backend='memory'`, `'file'`, or `'sqlite'`; Mongo and Postgres stores take a live client or pool, so build them directly.

```python
from pydantic_ai_harness.step_persistence import FileStepStore

store = FileStepStore('runs', max_snapshots_per_run=8)
```

Pruning never deletes externalized media (see the non-goals below), and there is no age-based (TTL) expiry, which belongs at whole-run granularity, not per snapshot. Anything that rebuilds history from retained snapshots, such as snapshot search or a compaction receipt keyed on `run_id`, sees only what is kept: with `max_snapshots_per_run=1`, pre-compaction states are gone. When that history matters, leave the bound at `None` or set it high enough.

### Storing each message once

Every snapshot repeats the history before it, so full copies grow with snapshot count times history length. `SqliteStepStore` stores each message once: `snapshot_messages` holds message JSON keyed by SHA-256, and `snapshot_message_refs` lists each snapshot's messages in order, one short row each. Reads rebuild the full history, so `latest_snapshot` and `list_snapshots` return the same messages. Deleting a snapshot, by pruning or `SqliteSessionStore.delete`, also deletes messages no remaining snapshot references.

The references would still grow with snapshot count times history length, so when `StepPersistence` saves a snapshot that extends the run's previous one, `SqliteStepStore` stores the previous one as a delta: it keeps references only for the messages the new snapshot doesn't share, and `base_seq` and `prefix_len` on its `snapshots` row point at the rest. A run's references then grow with its history. Reads follow those links, so every retained snapshot, including one from before a compaction, still returns its full history. Deleting a snapshot that others take messages from first gives them its references, by trigger, so pruning and deleting from another process keep the remaining snapshots whole. The newest snapshot and the newest `complete` one always keep all their references. An older version of `SqliteStepStore` sharing the database still reads them through `latest_snapshot`, but its `list_snapshots` skips, and logs, the snapshots stored as deltas.

Every `ModelRequest` also repeats the run's `instructions`, so `SqliteStepStore`, `FileStepStore`, `PostgresStepStore`, and `MongoStepStore` store each distinct `instructions` string of 1 KiB or more once by SHA-256 inside the step store's own storage -- never in the `MediaStore` -- and verify the digest on read. `SqliteStepStore` keeps them in `snapshot_instructions` linked through `snapshot_message_instructions` and deletes unreferenced rows by trigger on pruning or `SqliteSessionStore.delete`. `FileStepStore` keeps them in `<run_id>/instructions/{sha256}.json` (kept across pruning so concurrent saves cannot race on a shared file, and removed with the run directory). `PostgresStepStore` and `MongoStepStore` keep them in `{table}_instructions` and `snapshot_instructions`.

`SqliteStepStore`, `PostgresStepStore` and `MongoStepStore` also check each message stored once against its SHA-256 key on read. After a message row is edited by hand, or corrupted, including on purpose to redact it, `latest_snapshot` raises `ValueError` (`stored message digest mismatch for <sha256>`) for a snapshot that holds it, without falling back to an older one (so do `continue_run` and `fork_run`), and `list_snapshots` skips and logs each such snapshot. `inspect_recovery` reports such a snapshot as `None`. To continue, restore the row or start a new run from your own copy of the history; saving the same message again keeps the stored row, so it does not repair it. `compact_inline_snapshots()` logs a mismatching row and leaves it as it is. History held inline in a snapshot row, and externalized media, are not part of this check. A row whose key was changed along with it is not detected ([#9208](https://github.com/pydantic/pydantic-ai/issues/9208)).

Databases from earlier releases keep working: their rows hold history and instructions inline and still read, and new snapshots store messages and long instructions once. For `PostgresStepStore`, upgrading an existing database adds a `{table}_instructions` table: an owner must create it (or run the store once as an owner), and the app role needs `SELECT`/`INSERT` on it, or its first operation fails. Earlier releases can't read the new rows, so don't downgrade a store a newer release wrote to. Old rows keep their history until pruned or their conversation is deleted; `SqliteStepStore.compact_inline_snapshots()` stores that history, and the long instructions of messages stored before 0.81, once, as new rows do. Snapshots written before deltas keep one reference per message for every snapshot of a run; `SqliteStepStore.compact_snapshot_deltas()` rewrites a run's earlier snapshots into deltas of later ones, as new saves do, keeping the newest snapshot and the newest `complete` one whole so a build that predates deltas still reads them through `latest_snapshot`. Each row or run is rewritten in its own short transaction, so other writers keep going, and both are idempotent. SQLite keeps freed space until you run `VACUUM`.

`PostgresStepStore` and `MongoStepStore` also store each message once (`{table}_messages`, `snapshot_messages`) and each distinct long instructions string once (`{table}_instructions`, `snapshot_instructions`), each snapshot holding its message and instruction keys. Unlike SQLite, they keep messages and stored instructions after their snapshots are pruned, as with media, because with concurrent writers deleting a row with its last snapshot could race a save about to reference it. So pruning neither bounds their size nor removes that content, such as messages compaction replaced. `FileStepStore` still writes each snapshot as a JSON file (with long instructions deduplicated under `<run_id>/instructions/`), so a run directory stays readable and greppable on its own.

## Persisting media

Inline base64 [`BinaryContent`][pydantic_ai.messages.BinaryContent] (images, audio, documents, video) bloats every snapshot containing it, and a large text part can push a `MongoStepStore` message past MongoDB's 16 MiB document cap. Every store except `InMemoryStepStore` moves any `BinaryContent.data` or string part `content` at or above `media_threshold_bytes` (default 64 KiB, shared by binary and text) to a `MediaStore` and leaves a content-addressed `media+sha256://` URI in the snapshot; `media_store=None` is the only opt-out. Reads are transparent: `latest_snapshot(...).messages` returns the original bytes and text.

The marker format is versioned and upgrade-only: current readers restore older snapshots, but older releases can misread or reject newer markers, so keep a current reader. An escaped-keys marker or literal wrapper with an unknown format version makes `restore_media` raise `ValueError`, which `latest_snapshot` surfaces; `list_snapshots` skips that snapshot and logs the error.

| StepStore | Default `media_store` | Where blobs live |
| --- | --- | --- |
| `InMemoryStepStore` | not applicable | bytes stay in the in-memory snapshot |
| `FileStepStore` | `FileMediaStore(<root>/media/)` | `<root>/media/<sha256>.bin` |
| `SqliteStepStore` | `SqliteMediaStore(database=<same db>)` | sibling `media` table in the same DB |
| `MongoStepStore` | `MongoMediaStore(client=<same client>)` | sibling `media` + `media_chunks` collections |
| `PostgresStepStore` | `PostgresMediaStore(<same pool>)` | `{table}_media` table on the same pool |

Pass your own `MediaStore` to change the destination:

```python
from pydantic_ai_harness.media import S3MediaStore
from pydantic_ai_harness.step_persistence import FileStepStore

store = FileStepStore(
    'runs',
    media_store=S3MediaStore(
        bucket='my-bucket',
        endpoint='https://<account>.r2.cloudflarestorage.com',
        region='auto',
        access_key_id=...,
        secret_access_key=...,
    ),
    media_threshold_bytes=64 * 1024,  # raise or lower if you want
)
```

Or opt out and keep bytes inline in the snapshot JSON or row:

```python
from pydantic_ai_harness.step_persistence import FileStepStore, SqliteStepStore

FileStepStore('runs', media_store=None)
SqliteStepStore(database='runs.db', media_store=None)
```

See [Media Externalization](media.md) for the built-in `MediaStore` backends (`FileMediaStore`, `SqliteMediaStore`, `S3MediaStore`, `MongoMediaStore`, `PostgresMediaStore`), `public_url` resolvers, `MediaContext`, `key_strategy`, and the walker helpers.

### Persisting to unsupported backends

DynamoDB, Redis, GCS, and other backends are not built in. Write your own `StepStore` (a protocol of ten methods) or `MediaStore` (five methods: `put`, `get`, `exists`, `public_url`, `get_metadata`) and pass it as `store=` / `media_store=`.

## Moving sessions to a `ConversationStore`

Save each session to a `ConversationStore` once, then load and save around each run as [Using a conversation store](../persistence.md#using-a-conversation-store) shows. Where a session's history lives decides what to copy:

- If you saved [conversation heads](#conversation-heads-and-background-names) with `SqliteSessionStore`, each head is the conversation, including edits between runs such as compaction. `move_heads` copies every head.
- Otherwise, a run's latest `complete` snapshot holds the history it continued plus what the run added, so the newest run of a conversation that has one holds the conversation up to that point. Call `move_conversation` for each ID your application passed as `conversation_id=` for a session. `list_runs()` lists every run, but core gives each run a fresh conversation ID when none is passed, so one-shot runs and delegates each have one of their own.

Run `move_heads` while nothing else writes to the store: `listing` pages by last activity, so a head saved during the move can shift the pages and be skipped.

```python
from pydantic_ai import Conversation
from pydantic_ai.conversation_store import ConversationConflict, ConversationStore
from pydantic_ai_harness.step_persistence import StepStore
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore


async def save_once(conversations: ConversationStore, conversation: Conversation, scope: str | None) -> None:
    try:
        await conversations.save(conversation, scope=scope)
    except ConversationConflict:
        pass  # moved by an earlier pass


async def move_conversation(
    steps: StepStore, conversations: ConversationStore, conversation_id: str, *, scope: str | None = None
) -> None:
    runs = [run for run in await steps.list_runs(conversation_id=conversation_id) if run.parent_run_id is None]
    if not runs:
        return
    snapshot = await steps.latest_snapshot(run_id=runs[-1].run_id)
    events = await steps.list_events(run_id=runs[-1].run_id)
    responses = [event.timestamp for event in events if event.kind == 'model_request_completed']
    if snapshot is None or (responses and snapshot.timestamp < max(responses)):
        raise ValueError(f'{conversation_id!r} has a turn no complete snapshot holds: settle its tool calls first')
    conversation = Conversation(messages=snapshot.messages, conversation_id=conversation_id)
    await save_once(conversations, conversation, scope)


async def move_heads(
    heads: SqliteSessionStore, conversations: ConversationStore, *, scope: str | None = None
) -> None:
    offset = 0
    while page := await heads.listing(offset=offset):
        for summary in page:
            saved = await heads.get(conversation_id=summary.id)
            await save_once(conversations, Conversation(messages=saved.messages, conversation_id=summary.id), scope)
        offset += len(page)
```

- The moved conversation starts with empty `usage` and no `deferred_tool_requests`, since neither source records them.
- `move_conversation` raises for a session whose newest run got a model response after its latest `complete` snapshot, such as a run waiting on an approval or a deferred result, or one stopped mid-tool. No `complete` snapshot holds that turn, so settle the calls first by continuing the run, then move the session.
- `save_once` skips a conversation the store already has, so a pass that stops partway can be run again to move the rest, and leaves conversations already moved, or saved since, unchanged. Pass `scope=` to record whose conversation it is, and the same `scope=` on every pass: a conversation the store has under another scope is skipped too.
- `move_heads` moves archived heads too, and saves each head as a conversation of its own, so the `forked_from` link a head records isn't kept.
- Keep `StepPersistence` on the agent if you still need the step-event trail, the tool-effect ledger, or [Conversation Search](conversation-search.md), which reads its store.

## Conversation heads and background names

`pydantic_ai_harness.step_persistence.conversations` provides `SqliteSessionStore`, `ConversationSummary`, and `SavedConversation`, the local session store behind Pax's resume browser: alongside the messages it keeps Pax's workspace, title, naming, and busy-process metadata. It was called `SqliteConversationStore` before the [conversation stores](conversation-store.md) took that name. For conversations in an application, use core's `ConversationStore`; to copy heads already saved here, see [Moving sessions to a `ConversationStore`](#moving-sessions-to-a-conversationstore). A conversation head is separate from run checkpoints: it includes accepted prompts and between-run edits such as compaction, so don't rebuild it by concatenating overlapping run snapshots.

`save(summary=..., messages=...)` checks the content revision and returns the committed summary; a stale writer or deleted session raises `SessionConflict`. `get(conversation_id=...)` restores messages through the step-snapshot media format. `listing(query=..., limit=..., offset=...)` returns summaries without loading messages. Search case-folds (Unicode) over saved user and assistant text, including text in multimodal prompts, and metadata, but not tool output, reasoning, or discarded pre-compaction history. Unknown metadata schema versions are rejected. `ConversationSummary.checkout` may hold the workspace's `GitCheckout` (repository, name, checkout root, branch), saved as given, so a browser can group the conversation by repository after the folder is removed.

A save keeps the stored prefix of messages unchanged since this store instance last wrote the conversation, and writes the rest. To know the prefix is still its own, the store records a per-write token in a `conversation_writes` table, which triggers on `conversations` drop on any other insert or delete of the row, or write of its messages or search text; a save after an outside write rewrites the whole transcript.

`ConversationSummary.created_at` is set on first save and kept after, so `listing(order_by='created_at')` pages stably and reusing an old conversation doesn't move it to the first page. Conversations saved before the field existed read `None` until their next save sets it to the previous `updated_at`.

Naming has its own metadata version: `name(source=..., title=..., ...)` cannot overwrite a newer content revision, newer name, or manual title, and leaves the activity timestamp alone. `delete(source=...)` atomically removes the conversation and its run records, including the delegated runs below them (linked by `parent_run_id`) that no other saved conversation owns, from the same SQLite database, keeping shared media; it is not secure erasure. `prune_runs(finished_before=...)` deletes the step data of every run whose latest event is a `run_completed` or `run_failed` older than the cutoff, in small transactions. It keeps conversation heads, the run a `running`, `failed` or `cancelled` head may still recover from, and any run with a kept run below it. A `SnapshotHistorySource` then no longer finds the pruned runs' snapshots, such as messages compaction dropped. A live local PID marks an unfinished conversation busy. This is not a distributed lease: don't share the database between hosts. On Linux, a process started after the last save means the PID was reused, so the conversation is not busy; elsewhere PID reuse is conservatively treated as busy.

`set_archived(conversation_id=..., archived=...)` sets or clears `ConversationSummary.archived_at`, a metadata-only change that keeps messages, content revision, and activity timestamp, and deletes nothing. Saving new content unarchives. `listing(archived=False)` excludes archived conversations, `archived=True` lists only them, and the default `None` lists both.

An application that copies a conversation may set `ConversationSummary.forked_from` to the source conversation's `id` (not a message); later saves keep it, and the application decides which copies record it. `listing(forked_from=...)` filters by it.

The database is created owner-only where supported and is not encrypted. There is no automatic conversation TTL or media garbage collection.

## Earlier checkpoints and notifications

`capture_frontier=True` also saves accepted request histories before the first model request -- and before any later request whose history changed after the preceding `CallToolsNode` save (for example via `ProcessHistory` redaction or compaction) -- and saves the model response frontier before tool execution. It defaults to `False` to keep the existing checkpoint frequency; Pax enables it. A failed first model request then keeps its prompt, and a process killed mid-tool-cycle keeps the proposed calls and arguments before the cycle settles.

Regardless of `capture_frontier`, a snapshot whose state and messages match the last save is skipped (including duplicate end-of-turn and error-path saves), so an unchanged history is neither re-saved nor re-announced via `SnapshotSavedEvent`.

`inspect_recovery(store=..., run_id=...)` (in `pydantic_ai_harness.step_persistence.recovery`) returns the newest and settled snapshots, unresolved effects, and the names of tools recorded as completed or failed. It does not infer that replay is safe. A snapshot the store cannot read, say one holding a damaged message, is logged and returned as `None`, so you still get the tool facts.

These remain message checkpoints, not graph-state checkpoints; unsettled frontiers are saved `interrupted`, off the default read path. `after_run` compares final content, not just length, to catch same-length or shortened rewrites. Core runs after-hooks in reverse order, so put `StepPersistence` before capabilities whose `after_run` transforms history. Messages are copied before storage, so later mutations can't alter a saved in-memory checkpoint.

`SnapshotSavedEvent` is a typed capability event emitted after each checkpoint write, carrying `persistence_run_id`, `conversation_id`, `step_index`, and `state`. Subscribe with core's `hooks.on.event(SnapshotSavedEvent)`, which a Pax plugin returns from `get_capabilities`. The store is the source of truth: notifications may repeat during durable replay, and observer failures can't undo committed writes. `STEP_PERSISTENCE_EVENTS` is that event's namespace (`step_persistence`), not the persisted `StepEvent` log's.

There is no automatic execution recovery. Snapshots are saved per settled batch, not per tool, so a hard kill during a parallel batch can leave a completed effect with no persisted result, and a `failed` tool may have made partial external changes. Returning to an older `complete` checkpoint doesn't undo them, so tools with external effects need their own idempotency or reconciliation.

## What this capability does not do

- No restoring of capability per-run state, graph-node state, retry counters, or in-flight streaming responses.
- No automatic deduplication of replayed side effects: tools that write artifacts, labels, PRs, or other external state should call `annotate_tool_effect(store, ctx, ...)` (see [Failure recovery](#failure-recovery)) so the orchestrator can judge whether replay is safe.
- No event pruning, and snapshot pruning only with `max_snapshots_per_run` (see [Bounding snapshot growth](#bounding-snapshot-growth)); otherwise retention is the caller's job.
- No garbage collection of externalized media: pruning leaves content-addressed blobs that other snapshots and runs may share.

## Telemetry

`StepPersistence` emits no spans of its own: core's `agent run`, `chat`, and tool spans cover the run and carry `gen_ai.agent.name`, `gen_ai.agent.call.id`, and `gen_ai.conversation.id` through baggage. Writes to the step store are not traced separately.

After each checkpoint write it emits a `SnapshotSavedEvent` in the `step_persistence` namespace (see [Failure recovery](#failure-recovery)). It runs no models and makes no network calls of its own. Snapshots or files that cannot be parsed are skipped with a warning logged through `logging`.

## Related

- [Capabilities overview](index.md)
- [Code Mode](code-mode.md)

## API reference

::: pydantic_ai_harness.step_persistence.StepPersistence
