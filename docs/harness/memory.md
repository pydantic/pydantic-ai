---
title: Memory
description: "Give a Pydantic AI agent long-term memory across runs: a Markdown notebook it writes and searches, per-user namespaces, and file, SQLite, or Postgres stores."
---

# Memory

Give an agent a persistent notebook that it can update, search, and reuse across runs without loading every stored file into every prompt.

```mermaid
flowchart TB
    accTitle: Memory: a notebook the agent keeps across runs
    accDescr: Your code gives Memory a namespace, such as from ctx.deps. The model calls Memory's four tools, such as write_memory, which read and make compare-and-swap writes in a store, such as FileMemoryStore, with alice/main/MEMORY.md and auth-notes.md. On the first request of each run, Memory sends the model a memory block (MEMORY.md excerpt, names of other files) before the user's prompt.
    model(["model"])
    code["your code"]
    memory["Memory()<br/>four tools, such as<br/>write_memory"]:::capability
    store[("store, such as FileMemoryStore<br/>alice/main/MEMORY.md,<br/>auth-notes.md")]:::external
    snapshot["&lt;memory&gt; block<br/>MEMORY.md excerpt,<br/>names of other files"]:::capability
    code -->|"namespace, such as<br/>from ctx.deps"| memory
    model <-->|"tool call, result"| memory
    memory <-->|"reads,<br/>compare-and-swap<br/>writes"| store
    memory -->|"first request of each run"| snapshot
    snapshot -->|"before the user's prompt"| model
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
```

## Notebook model

Memory gives each agent a notebook made of Markdown files:

- `MEMORY.md` is the main notebook. By default, a bounded excerpt and the names of other files are stated before the user's prompt as delimited user-role data, once per run in which they changed.
- Other files hold longer or focused notes. The model reads them on demand or finds them with bounded text search.

The model gets four tools:

| Tool | Purpose |
| --- | --- |
| `write_memory` | Append to a file or replace one unique text fragment. When an exact match is not found, `old_text` is matched after normalizing `\r\n`/`\n` line endings and trailing spaces or tabs before line breaks (still requiring a unique match), keeping the file's line endings. Writes use optimistic concurrency and an idempotency identifier derived from the run, its step, and the tool call. |
| `read_memory` | Read a bounded prefix of one memory file. Left out when `FileSystem` can read the files ([Reading memory with `FileSystem`](#reading-memory-with-filesystem)). |
| `delete_memory` | Delete a file. The main notebook is protected. |
| `search_memory` | Search across notebook files, subject to configured result, character, and file-scan limits. |

```python {run_agent="agent"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import FileMemoryStore

agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[LocalWorkspace('.'), Memory(FileMemoryStore('.agent-memory'))],
    defer_model_check=True,
)
```

`FileMemoryStore` keeps the notes as Markdown files in the run's [workspace](../workspace.md), so the model can also open them with its file tools. A run without a workspace fails at its start, or, for a `Memory` with `defer_loading=True`, when it's loaded. With a read-only run workspace, the write and delete tools are hidden; a store with its own workspace follows that workspace's permissions instead. Workspace refusals during mutations become tool failures. To keep them on your machine while the agent works in a sandbox, pass a backend: `FileMemoryStore('.', workspace=LocalWorkspaceBackend('/var/lib/myapp/memory'))`.

The namespace is resolved by application code, not supplied to the tools. The model therefore cannot select another user's namespace in a tool call.

### Reading memory with `FileSystem`

When the store is a `FileMemoryStore` that keeps its files in the run's workspace (no `workspace=` of its own, and a relative `directory` inside the working directory) and `FileSystem` is on the agent, `read_memory` steps aside for `FileSystem`'s `read_file`. The tool is marked with [`unless_tool_kind`][pydantic_ai.tools.ToolDefinition.unless_tool_kind] set to `READ_FILE_KIND`, so it is left out of every run step that has a tool of that kind. With a `store_resolver`, the store it returns for the run decides.

An instruction block named `directory` tells the model where this scope's files are (for example, "Memory files are in `.agent-memory/main/` in the workspace; read them with the file-reading tool."), so the model knows even in a run that records no snapshot. The block is present from the first request, empty while no file reader is on the run, and appended to the history when one joins. The usage guidance does not name a reader, so it stays unchanged across runs in the cached prefix.

The `directory` block shares `max_tokens` with the guidance and the snapshot. When it does not fit, the block is empty and `read_memory` stays. While a file reader is on the run, the injected memory block also names the files' directory, and notices that would point at `read_memory` (lines left out of the injected notebook, or an `old_text` that was not found) name a `read_file` call on the file's path instead.

`InMemoryMemoryStore`, `SqliteMemoryStore`, `PostgresMemoryStore` and a `FileMemoryStore` with a `workspace=` of its own keep their files where `FileSystem` cannot see them, so with those `read_memory` stays. With `inject_memory=False`, or when the guidance alone fills `max_tokens` so no snapshot fits, `read_memory` stays too: the injected memory block is where the model learns the files' directory.

The decision is made from the store, not from `FileSystem`'s access rules. A `FileSystem` whose `denied_patterns` cover the memory directory, or whose `allowed_patterns` leave it out, still replaces `read_memory` but cannot open the files. Give the store a `workspace=` of its own to keep `read_memory` in that setup.

The directory includes the namespace. With file tools over the run's workspace, the model can read every namespace's files under `directory`, whether or not `read_memory` is offered, so give the store a `workspace=` of its own when namespaces separate users who must not see each other's memory.

## Injection modes and limits

Automatic injection is on by default. The usage guidance goes in the model instructions, and stored memory goes in a `<pyai:data kind="memory.state">` block, a user-role statement of [state](../capabilities/custom.md#state) recorded before the user's prompt. The guidance, `MEMORY.md`, and the list of other files share `max_tokens` (default 2,000, estimated at four characters per token); the default guidance alone uses about 200 of them. `max_lines` also caps the `MEMORY.md` lines shown, and `max_memory_size` caps each backend read. The file listing is bounded by the same budget, so the capability never requests an unbounded file or listing. Whatever does not fit is left out, with a note pointing the model to `read_memory` (or `read_file`, where it replaces `read_memory`) or `search_memory`. When the guidance alone fills the budget, nothing is injected and the `memory.inject` span records `pydantic_ai.memory.outcome='budget_exhausted'`.

The budget counts the snapshot's frame, `<pyai:data kind="memory.state" key="memory">` (with the memory's state key) and its closing tag, about 15 of those tokens. That frame is longer than the ones earlier releases used, so after upgrading, a snapshot under a tight `max_tokens` (a few dozen tokens) has that much less room and may show less of `MEMORY.md` or the file listing; raise `max_tokens` by about 3 to keep the same room as the `<pyai:data kind="memory.snapshot">` frame had.

When `heading` is set, the same `## {heading}` labels both the trusted guidance and the user-role memory block.

```python
from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import FileMemoryStore

memory = Memory(
    FileMemoryStore('.agent-memory'),
    max_tokens=2_000,
    max_lines=200,
)
```

The snapshot is [state](../capabilities/custom.md#state): a `MemoryState` statement keyed by the capability's `id`, `memory` by default. An `id` no state key can hold, such as one with a space, is keyed `memory:sha256:` and a digest of the `id`. The key is never the scope, so the model isn't shown the `namespace` or `agent_name`. `Memory` loads the snapshot once per run, on the run's first request, and Pydantic AI records it in the conversation's message history only when it differs from what the model last received, [before the user's prompt](../message-history.md#placing-context-before-the-prompt) in the same request, so the question comes last. Every later request sends it unchanged and the cached prompt prefix holds. A conversation therefore carries one statement per run in which memory changed, sent as a diff against the one before when that's shorter, and the model is told that the latest one replaces the earlier ones. When memory is emptied, the new snapshot says so, under the memory's `heading`. An empty snapshot is skipped only in a fresh conversation, whose history is just the current prompt: anything earlier, such as a summary that kept memory's facts, could still show what was deleted. When the load fails, or the snapshot doesn't fit `max_tokens`, the statement the history holds stays current.

New or changed memory is not stated after tool results, where a model could read it as a new message from the user. The one exception is stating the snapshot again when a compaction drops it mid-loop, described below. Memory that changes during a run, through `write_memory` or an external update, reaches the model on the next run with a prompt. The model's own writes are already in the conversation as its tool calls, and `write_memory` returns the file and its new version, not the notebook.

The snapshot is only loaded before the model has responded in the run:

- A run with no prompt and no tool results, such as `agent.run()` on an empty history, gets its snapshot on its first request.
- A run that resumes without a new prompt from history ending in tool results or a response (such as after a deferred tool approval or a provider-suspended response) loads none, even if a hook retries its first request. A `Memory` capability loaded mid-run with `defer_loading=True` loads none either. In both cases, updated memory reaches the model on the next run with a prompt.
- If an earlier capability's `before_model_request` retries the run's first request, the snapshot stays where it was recorded, before the prompt: Pydantic AI records state before those hooks run.

A statement isn't enqueued, so UI adapters don't stream it as an `EnqueuedMessagesEvent`.

Stored memory and the listed file names go into the snapshot as data, with a note in the application's voice that the agent wrote it in an earlier run, not the user or the application. They go in as stored: text in them that looks like the framework's framing tags, such as `<system>`, or opens or closes its `<pyai:data>` frame, gets a further note saying the agent wrote it, so memory can't close its block or read as the application speaking.

Read the current snapshot with `MemoryState.current(messages, 'memory')`, passing the memory's state key. The UI adapters keep capability parts on the server, so a history that goes through a UI client comes back without its snapshots and gets a fresh one on every run. Keep the history on the server when that matters. Snapshots saved by earlier releases, as a `MemorySnapshotPart`, user text marked with metadata, or a plain string, still load and stay where they were sent. They aren't statements of the memory's key, so the first run after them states memory once more as a `MemoryState`. `MemorySnapshotPart` is deprecated: `Memory` no longer records one, except in a durable run recorded before the upgrade, as it replays (see [durable execution compatibility](#durable-execution-compatibility)).

After any compaction that drops the latest statement, provider-native compaction included, Pydantic AI states it again in full, without `Memory` reading the store again. On a request with a user prompt it goes before the prompt. Otherwise it goes at the end of the request being sent, after its tool results, which is the one place every compaction keeps: that's where earlier releases put back a run's own snapshot too. A `MemorySnapshotPart` an earlier release recorded still survives compaction as its kind declares. An older snapshot saved as user text (marked with metadata, or a plain string) has no survival policy: a compaction in a run that loads nothing, such as a promptless resume, drops it, and memory comes back on the next run with a prompt.

A `FileMemoryStore` whose `MEMORY.md` is below `'operator'` [authority](../workspace-custom.md#workspace-authority), such as one in the run's workspace when that's a repository the operator doesn't control, can hold text the agent never wrote. Its snapshot is still injected as data, but attributed to that file's author rather than to the agent. To keep memory the agent can rely on while working in such a workspace, keep it in an operator workspace of its own with `FileMemoryStore(..., workspace=LocalWorkspaceBackend(...))`. Writes work in either.

Set `inject_memory=False` to keep memory out of the conversation entirely. The tools remain available, and the model can fetch memory only when it needs it. Snapshots that earlier runs added stay in the history, and the latest one stays current, also after a compaction:

```python
from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import FileMemoryStore

memory = Memory(FileMemoryStore('.agent-memory'), inject_memory=False)
```

`injection_errors` controls automatic injection only:

- `'ignore'` (the default): a store failure skips automatic injection and emits content-safe telemetry.
- `'raise'`: the run fails rather than proceed without injected memory.

Namespace and store resolver failures always propagate.

Telemetry spans record the backend type and a hash of the resolved scope, never memory content. Successful injections record counts and whether a snapshot was appended (`pydantic_ai.memory.appended`); failures record the exception type.

Errors in the tools are handled separately:

- A path that resolves outside the store asks the model to retry.
- A workspace failure during `write_memory` or `delete_memory` returns a failed tool call, unless the workspace is unavailable. The error names only the memory file, keeping backend paths and the namespace out of the model's context.
- A write or delete that keeps conflicting with concurrent changes asks the model to retry.
- Any other store error ends the run.

## Changing your instructions between runs

`Memory`'s guidance is fixed text, sent after the agent's own `instructions` and before its instruction functions. On some models, a rule you change between runs of a conversation, such as a new language or a tightened policy, is weakened when it sits in `instructions` ahead of that guidance: the model keeps following the earlier version. Put such a rule in its own instruction function instead, so its current version comes after `Memory`'s guidance. In our measurements, a changed rule in its own instruction function was followed about as reliably as with `Memory` off, and moving `Memory`'s guidance instead did no better. Give it `on_change='append'` too, as [appending instruction changes](../agent.md#appending-instruction-changes) recommends for operator state that changes partway through a conversation: each change is added to the conversation where it happens, instead of rewriting the instructions the earlier replies were given under.

For example:

```python {run_agent="agent"}
from pydantic_ai import Agent
from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import InMemoryMemoryStore

settings = {'language': 'English'}

agent = Agent('{{ anthropic:large }}', capabilities=[Memory(InMemoryMemoryStore())], defer_model_check=True)


@agent.instructions(name='language', on_change='append')
def language() -> str:
    return f'Reply only in {settings["language"]}.'
```

## Persistence and concurrency

Writes and deletes are compare-and-swap: a mutation based on stale content fails with a conflict instead of overwriting a concurrent edit. A replayed tool call is not applied twice, and reusing its operation identifier with different arguments raises `MemoryOperationConflictError`. Custom stores must make both checks atomic inside `write` and `delete` rather than composing separate read and write calls.

Every `read` call passes a finite `max_chars` and every `list_paths` call a finite `limit`. When the file is longer, a store returns the bounded prefix with `MemoryFile.truncated=True` and the version of the complete file. A custom `SearchableMemoryStore.search` must honor `max_file_chars` as well as the result limits. `read_memory` marks a truncated result. `write_memory` refuses to append to or edit a file larger than `max_memory_size`, because it would build the new content from a partial read; edit or replace that file in the backing store first.

| Store | Persistence and concurrency boundary |
| --- | --- |
| `InMemoryMemoryStore()` | Process lifetime; atomic across tasks using that store instance. Receipts for the 1,024 most recent mutations are kept. |
| `FileMemoryStore(directory)` | Markdown files in the run's workspace, or in `workspace=`. An absolute `directory` is a path inside that workspace too; pass `workspace=LocalWorkspaceBackend(...)` to keep the files on this machine. Versions are content hashes, and receipts for recent mutations are kept beside the files. One writer per directory. |
| `SqliteMemoryStore(database=...)` | Durable single-host storage, on the machine running the agent, not in the workspace; compare-and-swap and idempotency are enforced in database transactions. Receipts accumulate in the `memory_operations` table until you delete old rows. |
| `PostgresMemoryStore(pool)` | Durable shared storage; compare-and-swap and idempotency are enforced in database transactions. Receipts accumulate in the `{table}_operations` table until you delete old rows. The caller owns the pool lifecycle. |
| `PixeltableMemoryStore(table_name=...)` | Durable shared storage in a Pixeltable catalog; receipts and table history are retained. Install `[pixeltable]` on Python 3.11 to 3.14. See the [Pixeltable guide](pixeltable.md). |

```python
from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import FileMemoryStore, SqliteMemoryStore

local_memory = Memory(FileMemoryStore('.agent-memory'))
sqlite_memory = Memory(SqliteMemoryStore(database='.agent-memory.db'))
```

`SqliteMemoryStore` can instead use a caller-owned `sqlite3.Connection`. Because operations run off the event loop, create that connection with `check_same_thread=False` and manage its lifecycle in the application. The connection must be dedicated to the store and idle at the start of every operation; a call fails rather than commit or roll back an active caller transaction.

If a memory path resolves outside its store, the tool asks the model to correct the path. A corrupt receipts file produces a warning and starts a fresh operation journal; restore a backup if replay protection for earlier operations matters.

`FileMemoryStore` keeps receipts for its 1,024 most recent mutations in `.memory-operations.json` beside the Markdown files, so a replayed tool call is not applied twice; copy it with them. It serializes its own operations but not those of another store or process writing the same directory, so share one `FileMemoryStore` instance, or use `SqliteMemoryStore` or `PostgresMemoryStore` for concurrent writers. Editing a Markdown file outside the capability changes its version, so a write based on the old content fails with a conflict. `FileMemoryStore` listings and searches skip symlinked directories, including links that point outside the store. Reads, writes and deletes refuse a memory path that goes through a symlink, even one that stays inside the store, and searches skip it, so a link can't lead one namespace to another's files.

On its first call, each `PostgresMemoryStore` instance checks for its three tables, its `{table}_versions` sequence and the columns later releases added, and creates or adds whatever is missing under `pg_advisory_xact_lock`. Only that step needs `CREATE` on the schema and ownership of an existing table: once the schema is current, a role granted `SELECT`, `INSERT`, `UPDATE` and `DELETE` on the tables and `USAGE` on the sequence is enough.

`PostgresMemoryStore` accepts the driver-neutral `PostgresPool` protocol, so the harness does not require a particular PostgreSQL driver. Install and manage the driver in your application, for example:

```bash
pip/uv-add asyncpg
```

```python
import asyncpg

from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import PostgresMemoryStore


async def build_memory() -> tuple[Memory[None], asyncpg.Pool]:
    pool = await asyncpg.create_pool('postgres://localhost/app')
    memory = Memory(PostgresMemoryStore(pool))
    return memory, pool
```

Call `build_memory` during application startup and close the returned pool during shutdown. The store does not manage it.

When the store creates its table, it also creates an index on `path COLLATE "C"`, the binary collation its prefix filters compare in, so listing and searching a scope reads only that scope's rows under any database collation. A table created by an earlier release does not get it automatically, because building an index blocks writes to the table until it finishes. Create it without blocking writes with `CREATE INDEX CONCURRENTLY {table}_path_idx ON {table} (path COLLATE "C")`.

## Namespaces

Use a namespace resolver when one `Agent` serves multiple users. It runs once per run from your typed dependencies, and its result is hidden from the model-facing tool schema.

```python {run_agent="skip - the memory store reads ctx.deps, which the TestModel run does not supply"}
from dataclasses import dataclass

from pydantic_ai import Agent
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import FileMemoryStore


@dataclass
class AppDeps:
    user_id: str


agent = Agent(
    '{{ anthropic:large }}',
    deps_type=AppDeps,
    capabilities=[
        Memory(
            FileMemoryStore('.', workspace=LocalWorkspaceBackend('/var/lib/myapp/memory')),
            namespace=lambda ctx: ctx.deps.user_id,
        )
    ],
    defer_model_check=True,
)
```

Namespace isolation controls which records the capability addresses. It is not an authorization system for a custom or shared backing store. Validate the identity in application dependencies, restrict backend credentials, and ensure custom stores cannot escape the resolved namespace.

A namespace is one or more `/`-separated segments of letters, digits, `_`, `-`, and `.`; a segment of `.` or one containing `..` raises `ValueError` when the run starts. `FileMemoryStore` keeps each namespace in a directory, so on a case-insensitive filesystem, the macOS and Windows default, `Alice` and `alice` share files: normalize the case of the identity before returning it. Windows also drops trailing dots from directory names, so there `alice.` and `alice` share files too. Spans record `pydantic_ai.memory.scope_hash`, an unsalted hash of the namespace and `agent_name`. It keeps the identity out of telemetry, but anyone who can guess an identity can confirm it.

## Write metadata

When the agent is not the only writer, for example when people can also edit what it remembered about them in your product, a store can record who made each write. `InMemoryMemoryStore`, `SqliteMemoryStore` and `PostgresMemoryStore` implement `MetadataMemoryStore`: `write_with_metadata` stores a `Mapping[str, str]` with the content, and `read` returns it as `MemoryFile.metadata`. Set `write_metadata` on `Memory` to record metadata with the model's writes, either as a mapping or as a callable that resolves it from the run for each write. Your application supplies it and it never appears in a tool schema, so the model cannot choose its own provenance. The callable runs inside each `write_memory` call, after the check for a replayed call, so unlike `store_resolver` and `namespace` it need not be deterministic under Temporal or Prefect.

The model's files live at `{namespace}/{agent_name}/{file}`, so with the default `agent_name='main'` your UI edits `{user_id}/main/MEMORY.md` to change the notebook the agent reads.

```python {run_agent="skip - the memory store reads ctx.deps, which the TestModel run does not supply"}
from dataclasses import dataclass

from pydantic_ai import Agent
from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import SqliteMemoryStore


@dataclass
class AppDeps:
    user_id: str


store = SqliteMemoryStore(database='.agent-memory.db')
agent = Agent(
    '{{ anthropic:large }}',
    deps_type=AppDeps,
    capabilities=[
        Memory(
            store,
            namespace=lambda ctx: ctx.deps.user_id,
            write_metadata=lambda ctx: {'updated_by': 'agent', 'user_id': ctx.deps.user_id},
        )
    ],
    defer_model_check=True,
)


async def save_from_editor(user_id: str, content: str, version: str | None) -> None:
    """Save what the user typed in your memory editor, recording that they typed it."""
    await store.write_with_metadata(
        f'{user_id}/main/MEMORY.md',
        content,
        expected_version=version,
        metadata={'updated_by': 'ui', 'user_id': user_id},
    )


async def last_written_by(user_id: str) -> str | None:
    file = await store.read(f'{user_id}/main/MEMORY.md', max_chars=65_536)
    return None if file is None or file.metadata is None else file.metadata.get('updated_by')
```

Metadata describes the write that produced the current version:

- It is written in the same transaction as the content (under the same lock for `InMemoryMemoryStore`), and each write replaces it. A write without metadata, including the model's writes when `write_metadata` is unset, records none, so after the agent edits a file the user typed, the file no longer reads `updated_by='ui'`.
- A delete removes it. A replayed tool call returns the original receipt, which carries no metadata, and leaves the stored metadata as it is; `read` the file for the metadata of its current version. Metadata is not part of the operation fingerprint, so a callable that resolves different metadata on a retry is not a conflict.
- The bundled stores accept string keys and values without NUL characters, at most 4,096 characters as JSON, and `Memory` checks a fixed `write_metadata` mapping when it is constructed. An empty mapping is no metadata. It stays out of the model's context, the memory spans, and the memory snapshot a durable engine journals.
- `PostgresMemoryStore` keeps it in a `write_metadata JSONB` column of its table, so the application can query it, for example `WHERE write_metadata->>'updated_by' = 'ui'`. `SqliteMemoryStore` keeps it as JSON text in a `write_metadata` column. Both add the column to an existing table on first use, and rows written before then read as `metadata=None`.

`Memory(write_metadata=...)` raises `UserError` at construction, or when the run starts for a `store_resolver`, if the store does not implement `MetadataMemoryStore`, rather than drop the metadata. `FileMemoryStore` does not implement it: a sidecar file could not change in one atomic step with the Markdown, and the model's file tools could edit it. `PixeltableMemoryStore` does not implement it either.

A store records write metadata when it has a `write_with_metadata` method, so a custom store opts in by implementing the one `MetadataMemoryStore` declares. It must store the metadata in the same atomic step as the content, and the store's `write` must record none, as the bundled stores' `write` does by calling `write_with_metadata` with `metadata=None`. A custom store that implements only `MemoryStore` keeps working as before without metadata. A subclass of a bundled store that overrides `write` keeps working too; with `write_metadata` set, `Memory` calls `write_with_metadata` instead, so override that method as well.

## Multiple memories on one agent

An agent can carry several `Memory` capabilities at once, for example a personal notebook plus a shared org notebook. Four constraints apply:

- Give each instance a distinct `id`. Instances that share the default `id='memory'` are one capability to the agent: unless they share one store instance and the same settings, constructing the agent raises `UserError`.
- Give each instance a distinct `agent_name` or `namespace` when they should keep separate notes. The resolved scope is where an instance stores its files; two instances with the same scope (and store) read and write the same notebook. Snapshots are keyed by the capability's `id`, so each instance states and supersedes only its own snapshot, even when two share a scope.
- All instances define the same tool names, so wrap every instance but one in `prefix_tools` to keep the tool schemas distinct.
- Set a distinct `heading` on each instance so the model sees the blocks as separate sections. `agent_name` is a storage key and never appears in the prompt, so it can't label them.

```python {run_agent="skip - the workspace directory /var/lib/myapp/memory does not exist here"}
from pydantic_ai import Agent
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import FileMemoryStore

store = FileMemoryStore('.', workspace=LocalWorkspaceBackend('/var/lib/myapp/memory'))
agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[
        Memory(store, heading='Your notes'),
        Memory(store, agent_name='org', heading='Org notes', id='org_memory').prefix_tools('org'),
    ],
    defer_model_check=True,
)
```

## Search

`search_memory` performs literal text search and always applies three bounds:

- `max_search_results` limits returned matches, default 10.
- `max_search_result_chars` limits the combined scope-relative filename and snippet text, default 4,000 characters.
- `max_search_files` limits how many files a fallback scan may inspect, default 1,000.

The bundled stores implement `SearchableMemoryStore`. A store counts as searchable when it has a `search` method, so a custom store's `search` must take the arguments `SearchableMemoryStore.search` declares. For a custom store that implements only `MemoryStore`, `search_memory` requests at most `max_search_files + 1` paths, scans at most `max_search_files`, and performs bounded reads. Lexical scoring uses only each scope-relative filename and its bounded content; tenant namespaces and agent names never affect relevance. Implement the optional search protocol for an indexed or semantic backend while preserving the same tenant boundary and result limits. Semantic ranking is not built in.

The bundled stores search and list only the files directly in the run's scope and skip a deeper scope nested under it, such as namespace `acme/main` under namespace `acme`, so its files do not fill the injected file list or a search's file limit. They implement `ChildListingMemoryStore`, whose `list_child_paths` returns only the paths with no `/` after the prefix. A custom store opts in by implementing it, and `Memory` then uses it for the injected file list and the fallback scan. Without it, both use `list_paths`, so a nested scope's files count toward the paths they request. A subclass of a bundled store that overrides `list_paths` should override `list_child_paths` as well.

Scoring runs on the event loop and yields after each file, so a scan near the limits slows that search without stalling other runs in the process.

Before backend dispatch, queries are limited to 1,000 characters and 32 unique whitespace-separated terms. Repeated case-insensitive terms are collapsed so they cannot inflate scoring or scan work.

With [`ConversationSearch`](conversation-search.md) set to `scope='all'` over a `SqliteIndexedHistorySource` that keeps every snapshot, the model is told not to copy events, decisions or one-off details into memory, because search can find them. The notebook then keeps lasting facts and preferences. Search also finds earlier memory snapshots: each run's `MemoryState` statement stays in the history, so a fact removed from memory later can still be found in an earlier snapshot, shown as a `memory.state` element of the run it came from.

## Configuration

```python
from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import FileMemoryStore

Memory(
    FileMemoryStore('.agent-memory'),
    store_resolver=None,               # optional per-run store resolver
    agent_name='main',                 # storage segment inside the namespace; never shown to the model
    heading='',                        # optional heading on guidance and injected content
    namespace='',                      # string or per-run resolver
    inject_memory=True,                # False keeps memory out of the conversation
    max_tokens=2_000,                  # finite approximate total injection budget
    max_lines=200,                     # additional main-notebook line limit
    max_memory_size=65_536,            # per-file read, search, and write boundary
    max_search_results=10,
    max_search_result_chars=4_000,
    max_search_files=1_000,
    injection_errors='ignore',         # or 'raise'
    guidance=None,                     # None uses the default notebook guidance
    write_metadata=None,               # needs a MetadataMemoryStore; see Write metadata
    scanner=None,                      # an ArtifactScanner; see Scanning memory
)
```

## Agent specs

Register `Memory` as a custom capability type when constructing an agent from a Python spec:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import Memory

agent = Agent.from_spec(
    {
        'model': '{{ anthropic:large }}',
        'capabilities': [
            {'Memory': {'backend': 'file', 'directory': '.agent-memory'}},
        ],
    },
    custom_capability_types=[Memory],
    defer_model_check=True,
)
```

The serializable backends are `memory`, `file`, and `sqlite`. A namespace callable and a live PostgreSQL pool must be configured in Python.

## Durable execution compatibility

| Execution mode | Support |
| --- | --- |
| Normal `Agent.run` calls | Supported with automatic injection or on-demand tools. |
| Temporal and Prefect | Automatic snapshot loading is a journaled capability operation. On replay, the recorded snapshot is reused. `store_resolver` and a callable `namespace` run before that operation, so they must be deterministic and free of backend I/O; a per-tenant resolver that queries a backend is not workflow-safe. |
| DBOS | Automatic snapshot loading and each memory tool call are DBOS steps. A recovered or forked workflow reuses their recorded results instead of reading or writing the store again. |

`Memory` carries the stable default `id='memory'`, so durable recovery works without configuration. The memory backend and workflow state backend remain independent: durable execution does not make an in-memory notebook persistent.

Each model request that uses automatic snapshot loading records one bounded snapshot result in workflow history, so choose `max_memory_size` and `max_tokens` with the engine's history limits in mind.

Since `Memory` states its snapshot as state, it loads it in `get_state`, which runs before every capability's `before_model_request`, so on a run's first request the `load_snapshot` operation now comes before the operations of capabilities listed ahead of `Memory`, such as `Planning`'s `read_plan`. A durable run recorded before the upgrade keeps loading at `Memory`'s place among those hooks, and records a `MemorySnapshotPart` as it did, on Temporal, DBOS, Hatchet, AWS Lambda, Absurd and pgtask, through a replay patch. Prefect and Azure Durable Task can't gate the change, so finish their in-flight runs that list a capability with a durable operation ahead of `Memory` before upgrading; other engines are tracked in [#17467](https://github.com/pydantic/pydantic-ai/issues/17467).

## Security and provenance

Memory is model-written, untrusted content that can re-enter future prompts. Keeping it in a delimited user-role part lowers its authority relative to model instructions, but this is not a hard prompt-injection boundary. Stored content goes in as written, and a `<pyai:data>` or `</pyai:data>` tag in it gets a note saying the agent wrote it, not the application, so stored text cannot end the block early. Use `inject_memory=False` when less-trusted actors can write to the store, and expose memory only through application-controlled retrieval when stronger isolation is required. Do not store secrets unless the backend, retention policy, and access controls are appropriate. Sanitize content before rendering it into another trust domain.

Memory records do not carry source citations. To record who wrote a file, such as the user in your product or the agent, use [write metadata](#write-metadata) with a `MetadataMemoryStore` rather than a header in the note. Metadata records which writer produced the current version; it does not establish that a remembered claim is true, and neither does optimistic concurrency, which prevents lost updates.

### Scanning memory

Pass an [`ArtifactScanner`](artifact-scanning.md) to check what the model writes, and what later sessions load, for prompt injection, credential exfiltration, HTML comments, and invisible characters:

```python
from pydantic_ai_harness import ArtifactScanner, Memory

memory = Memory(scanner=ArtifactScanner())
```

With a scanner set:

- `write_memory` refuses flagged text with a tool failure that names the threats but does not quote the text, and stores nothing. Only the text being written is scanned, so a correction that removes a passage still succeeds.
- A flagged `MEMORY.md` is left out of the injected snapshot, with a notice in its place, so the model can tell the user. The list of other files is still shown.
- `read_memory` refuses a flagged file, and `search_memory` replaces a flagged snippet with a notice.
- Each decision records a zero-duration `artifact_scan flagged` span, and the `memory.inject` span gains `pydantic_ai.memory.main_withheld`.

The scan runs outside the durable operations `Memory` routes its tools through, so under Temporal, Prefect, or DBOS a refusal fails the tool call rather than an operation the engine would retry.

Files that `FileSystem`'s `read_file` reads in place of `read_memory`, or that other tools open, are not scanned. The scan is pattern matching: it misses paraphrased instructions and can flag a note that quotes an attack, so treat it as one layer next to `inject_memory=False` for less-trusted writers.

## Telemetry

`Memory` records a span for each memory operation, with no memory content in its attributes:

| Span | Covers |
| --- | --- |
| `memory.inject` | loading the store's snapshot before a run's first model request |
| `memory.write`, `memory.read`, `memory.delete`, `memory.search` | the matching tool call, nested under core's tool span |

Every span has `pydantic_ai.memory.backend` (the store class name), `pydantic_ai.memory.scope_hash` (a hash of the resolved scope), and `pydantic_ai.memory.outcome`, plus `pydantic_ai.capability.id` and `pydantic_ai.capability.namespace` (`memory`); a failure adds `pydantic_ai.memory.exception_type`. Injection also records counts and flags such as `pydantic_ai.memory.files`, `pydantic_ai.memory.injected_chars`, and `pydantic_ai.memory.appended`, and the tool spans record sizes such as `pydantic_ai.memory.chars` and whether a call was a `pydantic_ai.memory.replayed` replay.

A span whose operation raises is marked as an error with `error.type`, including a tool's `ModelRetry`, such as reading a file that doesn't exist; the error's message is recorded only when the run captures content. A snapshot load that fails without failing the run (`injection_errors='ignore'`) leaves `memory.inject` unmarked, with `pydantic_ai.memory.outcome='error'`.

With an `ArtifactScanner`, each flagged artifact adds a zero-duration `artifact_scan flagged` span with `pydantic_ai.memory.artifact_scan.*` attributes, and `memory.inject` gains `pydantic_ai.memory.main_withheld` (see [Security and provenance](#security-and-provenance)). `Memory` emits no events or callbacks and makes no model or network calls of its own. Store problems such as an invalid operation journal are logged through `logging`.

## API reference

- [`pydantic_ai_harness.memory` source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/memory/)
- [Pydantic AI capabilities](../capabilities/overview.md)
- [Pydantic AI hooks](../hooks.md)

The public module exports `Memory`, `MemoryToolset`, the bundled stores, the store protocols, mutation and search result models, and conflict exceptions. Import them from `pydantic_ai_harness.memory`.

::: pydantic_ai_harness.memory.Memory

::: pydantic_ai_harness.memory.MemoryToolset
