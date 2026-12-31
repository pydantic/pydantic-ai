# Knowledge and Memory

Capabilities that give an agent knowledge beyond its prompt: `Memory` (a persistent Markdown
notebook the model writes and searches across runs), `ConversationSearch` (BM25 recall over
history `StepPersistence` already stored, including turns compaction dropped), `WorkLog` (a log
of every tool call with its full result, and the model's replies, that the model searches and reads
back), `Skills` (Agent Skills `SKILL.md` files loaded on demand), and `PydanticAIDocs` (fetch Pydantic AI docs pages on
demand), and `AnnounceCurrentTime` (today's date or hour in the instructions). `Skills` and the optional Pixeltable
integration require extras.

| Need | Use |
|---|---|
| Facts/preferences that persist across runs or sessions | `Memory` |
| Exact details from earlier turns or past conversations | `ConversationSearch` over a `ConversationStore` (`ConversationStoreHistorySource`); over runs recorded with `StepPersistence`, `SnapshotHistorySource` |
| Full tool results compaction cleared or `ToolOutputLimits` reduced, including calls inside Code Mode | `WorkLog` (with `ResetCompaction`, see CONTEXT-MANAGEMENT.md) |
| Specialized instructions the model pulls in only when relevant | `Skills` |
| Agent that writes Pydantic AI code and needs current docs | `PydanticAIDocs` |
| Answers that depend on today's date | `AnnounceCurrentTime` |

## Memory

Gives the model four tools: `write_memory(content, file='MEMORY.md', old_text=None)` (append, or
replace one unique fragment), `read_memory(file)`, `delete_memory(file)` (`MEMORY.md` is
protected), and `search_memory(query)`. With a `FileMemoryStore` in the run's workspace (no `workspace=`,
relative `directory`), `FileSystem` on the agent and `inject_memory=True` (the default), `read_memory` is left out
(`unless_tool_kind=READ_FILE_KIND`, fixed for the run) and an instruction block named `directory`
(`on_change='append'`, present and empty from the first request until a file reader is on the run; its text
counts against `max_tokens`) gives the scope's directory, e.g. `.agent-memory/main/`. The guidance names no reader, so it stays static. By default a bounded excerpt of `MEMORY.md` plus the list
of other files is stated as keyed state: a `MemoryState` (a `StatePart` from `pydantic_ai_harness.memory`, in a
`<pyai:data kind="memory.state" key="...">` frame) keyed by the capability's `id` (`memory` by default; an `id` no
state key can hold is keyed `memory:sha256:<digest>`), never by the scope. `Memory` loads it once per run, on its
first request, from `get_state`; Pydantic AI records it before the user's prompt only when it differs from what the
model last received (as a diff when shorter), and states it again in full after any compaction, provider-native
included. Read the current one with `MemoryState.current(messages, key)`. A change made during a run (including
`write_memory`) reaches the model on the next run with a prompt, not after tool results (the exception: the
restatement after a compaction mid tool loop goes at the end of that request). A run resuming without a prompt
(deferred approval, suspended response) or a deferred `Memory` loaded mid-run loads nothing, so changed memory waits
for the next prompt. With `inject_memory=False` the history's latest statement stays current. `MemorySnapshotPart`
is deprecated: earlier releases' snapshots still load, and the first run after them states memory once more.

```python
from pydantic_ai import Agent

from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import InMemoryMemoryStore

agent = Agent('test', capabilities=[Memory(InMemoryMemoryStore())])
```

The first positional argument is the store; it defaults to `InMemoryMemoryStore()` (process lifetime
only).

### Stores

| Store | Persistence | Notes |
|---|---|---|
| `InMemoryMemoryStore()` | Process lifetime | Tests, ephemeral agents |
| `FileMemoryStore(directory, *, workspace=None)` | Markdown files in the run's workspace | Needs a workspace or `workspace=` backend; one writer per directory |
| `SqliteMemoryStore(database=... or connection=...)` | Durable, single host | A shared `connection` needs `check_same_thread=False` and must be dedicated to the store |
| `PostgresMemoryStore(pool, *, table='agent_memory')` | Durable, shared | Driver-neutral `PostgresPool` protocol (for example an `asyncpg` pool); you own the pool lifecycle; no harness extra |
| `PixeltableMemoryStore(table_name='harness.memory')` | Durable, shared (Pixeltable catalog) | Install `[pixeltable]` on Python 3.11 to 3.14; creates the table on first use |

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import FileMemoryStore

agent = Agent(
    'test',
    capabilities=[LocalWorkspace('.'), Memory(FileMemoryStore('.agent-memory'))],
)
```

```python {test="skip"}
import asyncpg

from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import PostgresMemoryStore


async def build_memory() -> tuple[Memory[None], asyncpg.Pool]:
    pool = await asyncpg.create_pool('postgres://localhost/app')
    return Memory(PostgresMemoryStore(pool)), pool  # close the pool on shutdown
```

Gotchas:
- `FileMemoryStore` without an attached workspace fails the run at start (`UserError`). To keep memory
  on the host while the agent works in a sandbox, pass
  `FileMemoryStore('.', workspace=LocalWorkspaceBackend('/var/lib/app/memory'))` (a backend, not the
  `LocalWorkspace` capability). With a read-only run workspace, write/delete tools are hidden.
- Put a rule that changes between runs of a conversation in its own `@agent.instructions` function, not in
  `instructions=`, so its current version comes after `Memory`'s guidance; ahead of it, some models keep
  following the earlier version. Give it `on_change='append'`, the recommended mode for operator state that
  changes partway through a conversation.
- Writes use optimistic compare-and-swap plus an idempotency id derived from run and tool call;
  a stale write returns a conflict to the model instead of overwriting. Custom stores must
  implement `MemoryStore` mutations atomically.
- `FileMemoryStore` keeps replay receipts in `.memory-operations.json`; for concurrent writers across
  processes use `SqliteMemoryStore` or `PostgresMemoryStore`.

### Pixeltable catalog

`Pixeltable(tables=['app.documents'])` gives an agent read-only tools to list and describe allowed
tables, query rows, and search an embedding index. The `tables` allowlist is required, and two
instances with different allowlists raise instead of merging. `PixeltableMemoryStore` is a separate store for
`Memory`; neither requires the other. Install `pydantic-ai-harness[pixeltable]` on Python 3.11 to 3.14.
Projections omit media, array, binary, unstored computed columns, and unstored iterator outputs by
default and reject them when explicitly requested.
See the [Pixeltable guide](https://pydantic.dev/docs/ai/harness/pixeltable/) for limits and examples.

### Namespaces (multi-user)

`namespace` is a string or a per-run resolver from `RunContext`. It is resolved by your code and
never exposed in the tool schema, so the model cannot pick another user's namespace. It is not an
authorization system: validate identity in deps and scope backend credentials.

```python
from dataclasses import dataclass

from pydantic_ai import Agent

from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import InMemoryMemoryStore


@dataclass
class AppDeps:
    user_id: str


agent = Agent(
    'test',
    deps_type=AppDeps,
    capabilities=[Memory(InMemoryMemoryStore(), namespace=lambda ctx: ctx.deps.user_id)],
)
```

`store_resolver=` (a `RunContext -> MemoryStore` callable) picks a store per run. Under Temporal or
Prefect both `store_resolver` and a callable `namespace` must be deterministic and do no backend
I/O.

### Write metadata (who wrote a file)

When the app's UI also edits memory, record provenance with the write instead of in the note.
`InMemoryMemoryStore`, `SqliteMemoryStore` and `PostgresMemoryStore` implement `MetadataMemoryStore`:
`store.write_with_metadata(path, content, expected_version=..., metadata={'updated_by': 'ui'})`
stores a `Mapping[str, str]` (at most 4,096 characters as JSON) in the content's transaction
(Postgres: a queryable `write_metadata JSONB` column), and
`store.read(...).metadata` returns it. `Memory(write_metadata=...)` (a mapping or a
`RunContext -> Mapping | None` callable, resolved per write, never a tool argument) records it
with the model's writes.

- Every write replaces the metadata; a plain `write`, including the model's writes when
  `write_metadata` is unset, leaves none, so `updated_by='ui'` cannot outlive an agent edit.
  Deletes remove it; a replayed tool call returns its receipt and leaves the stored metadata as is.
- Files live at `{namespace}/{agent_name}/{file}`, so a UI edits `{user_id}/main/MEMORY.md`.
- `write_metadata` with a store that is not a `MetadataMemoryStore` (`FileMemoryStore`,
  `PixeltableMemoryStore`, or a custom store implementing only `MemoryStore`) raises `UserError` at construction or run start.
- A custom store opts in by implementing `write_with_metadata` (checked structurally, like
  `search`), writing metadata atomically with the content; its `write` must record none.

### Bounded injection and search

- `max_tokens=2_000` (approx, 4 chars/token) bounds guidance + notebook + file list together;
  `max_lines=200` additionally limits `MEMORY.md`; `max_memory_size=65_536` bounds per-file read,
  search, and write. Overflow is omitted with a pointer to `read_memory` (or `read_file` when it replaces it) / `search_memory`.
- `inject_memory=False` keeps memory out of the conversation; the tools remain. Also use it when
  less-trusted actors can write to the store (memory is untrusted, model-written content). A `FileMemoryStore`
  whose `MEMORY.md` is below `'operator'` authority (an untrusted repo) has its snapshot attributed to the
  file's author, not the agent; keep reliable memory in an operator workspace via
  `FileMemoryStore(..., workspace=...)`.
- `injection_errors='ignore'` (default) skips injection on a store failure; `'raise'` fails the run.
- `search_memory` is literal, bounded text search: `max_search_results=10`,
  `max_search_result_chars=4_000`, `max_search_files=1_000`. Queries are capped at 1,000 characters
  and 32 unique terms. No semantic ranking is built in; implement `SearchableMemoryStore.search`
  for an indexed backend.
- A nested scope (namespace `acme/main` under `acme`) is skipped by search and the injected file
  list. A custom store implements `ChildListingMemoryStore.list_child_paths` so its files do not
  use up those listing limits.
- Other options: `agent_name='main'` (storage segment, never shown to the model), `heading=''`
  (labels the guidance and injected block), `guidance=None` (replace the default usage text).

### Several memories on one agent

Give each instance a distinct `agent_name` or `namespace` (the storage scope: instances with the same
scope and store share one notebook, though each still tracks its own snapshots by `id`), a distinct `heading`, and a distinct `id` (all default to `'memory'`; duplicates raise
`UserError` at `Agent` construction), and wrap all but one with `.prefix_tools(...)` so tool
names do not collide:

```python
from pydantic_ai import Agent

from pydantic_ai_harness import Memory
from pydantic_ai_harness.memory import InMemoryMemoryStore

store = InMemoryMemoryStore()
agent = Agent(
    'test',
    capabilities=[
        Memory(store, heading='Your notes'),
        Memory(
            store, agent_name='org', heading='Org notes', id='org_memory'
        ).prefix_tools('org'),
    ],
)
```

Agent specs: `{'Memory': {'backend': 'file', 'directory': '.agent-memory'}}` with
`custom_capability_types=[Memory]`. Serializable backends are `memory`, `file`, `sqlite`; Postgres
and callable namespaces need Python. Keep the default `id='memory'` for durable recovery.

## ConversationSearch

Adds one tool, `search_conversation_history(query, run_id=None)`, that BM25-ranks history a
persistence capability already stored. It persists nothing itself. Pair it with `StepPersistence`
on the same store instance via `SnapshotHistorySource`.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold

from pydantic_ai_harness import (
    ConversationSearch,
    SlidingWindowCompaction,
    StepPersistence,
)
from pydantic_ai_harness.conversation_search import SnapshotHistorySource
from pydantic_ai_harness.step_persistence import InMemoryStepStore

store = InMemoryStepStore()
agent = Agent(
    'test',
    capabilities=[
        StepPersistence(store=store),
        ConversationSearch(SnapshotHistorySource(store), scope='conversation'),
        CompactionThreshold(fraction=0.8),
        SlidingWindowCompaction(keep_messages=40),
    ],
)
```

Key parameters: `source` (required; a `HistorySource` or a `SearchableHistorySource`), `scope` (`'conversation'`, `'all'`, or a dynamic `@asynccontextmanager` hook `(ctx) -> AbstractAsyncContextManager[HistoryAccess]` yielding `'all'`, `'conversation'`, or `'none'` with optional per-call `source` and `notice`),
`max_matches=10`, `context_lines=5`, `bm25_k1=1.5`, `bm25_b=0.75`, `add_instructions=True`,
`tool_id='conversation-search'`, `max_scanned_messages=2000`, `search_when='when_needed'`, `domain=None` (the last three keyword-only). Passing an `async def` hook raises `UserError`; under a dynamic hook each tool call enters the hook inside its durable operation with the 60s query deadline nested inside the hook (so `__aexit__` cleanup runs uncancelled on query timeout), discards results if `__aexit__` raises, announces the effective scope in results, and returns uniform plain text on `'none'` without touching the source.

`search_when` picks the instruction: `'when_needed'` searches when the task depends on earlier work; `'always'` searches
before acting and costs more, and only it takes `domain=` (what the past runs are about). For models your evals show
under-search (such as `gpt-*` or small models), set `add_instructions=False` and send both lines through
`ModelInstructions({'gpt-*': always_line, '*': when_needed_line})`, naming `search_conversation_history` in each. Pass `search_when='always'` too, so every model gets a tool description that fits either line.

For history saved in a `ConversationStore`, pass
`ConversationStoreHistorySource(store, conversation_scope=user_scope)` (with a typed function such as
`def user_scope(ctx: RunContext[str]) -> str: return ctx.deps`, or an async equivalent) to resolve the owner per
run on a shared `Agent`, or pass a fixed string for a single-owner store. `conversation_scope` is required: it
limits every search to conversations saved with that `scope`, and `None` means every owner. A callable resolver
fails closed with `UserError` if it returns `None`, a blank string, or a non-string. Pass `search_index=True` to
`SqliteConversationStore` (FTS5) or `PostgresConversationStore` (`GIN (tsv)`) so each search queries the database
index and loads only the winning conversations. Call `await store.reindex_search()` to backfill an existing
database and again after upgrading (a release that changes rendering or tokenization marks existing rows stale, and
every process sharing the database must run the same release); every store writing to that database must set
`search_index=True`, otherwise searches fall back to the scan path with a `UserWarning`. Without `search_index=True`,
under `scope='all'` it stops loading once it has `max_scanned_messages`
messages. Either way it searches each conversation's current history (not left branches) and returns a forked
history once.

To search a whole history without loading it, pass a `SearchableHistorySource`: an object whose async
`search(query, *, conversation_id, run_id, limit, context_lines)` returns `HistoryMatch`es (carrying optional
`timestamp` and `title`, rendered in UTC and sanitized in the excerpt header) from your own index, best first. For a
`SqliteStepStore`, use the shipped `SqliteIndexedHistorySource(store)`
(FTS5, same database file); it raises `UserError` for a store subclass, `connection=`, an external
`media_store`, or SQLite without FTS5. Its `search` also takes `conversation_ids=[...]` in place of
`conversation_id`, to search several conversations without losing history a fork shares with one left out (passing
both raises `UserError`). On a large existing database the first search indexes every stale run and can take many
minutes, so build the index in the background first (see the docs' Indexed search section). A source you write must
enforce `conversation_id` and `run_id` itself, and
a non-default `max_scanned_messages`, `bm25_k1` or `bm25_b` raises `UserError` with it. The gotchas below about
scanning, ranking and tokenizing apply to a `HistorySource`. With `scope='all'` and a
`SqliteIndexedHistorySource` whose store has no `max_snapshots_per_run`, the instructions also tell the model not to copy events, decisions or one-off details into
memory, since search can find them; `Memory` then holds lasting facts and preferences.

Across all sources, search, read, and browse tool calls and returns are tagged with `CONVERSATION_SEARCH_KIND`,
`CONVERSATION_READ_KIND`, and `CONVERSATION_BROWSE_KIND` and excluded from indexing, excerpts, and browsed turns so
past searches, reads, and browses do not echo back (history saved without `tool_kind` stays searchable as before), and
when the active run's latest request carries a timestamp the result opens with `Searched at:` or `Browsed at:` in the
configured `timezone` (default `UTC`, accepting either a fixed `tzinfo` or a sync callable `(ctx) -> tzinfo`). For plain `HistorySource` and the exact built-in searchable sources (passing
`allow_read=True` or `allow_browse=True` on subclasses or custom `SearchableHistorySource` implementations raises
`UserError`), pass `allow_read=True` on `ConversationSearch` (default `False` to preserve the single-tool surface) to
also register `read_conversation_history(ref, part=None, offset=0)`, exempt from `ToolOutputLimits`, bounded per call
to 8,000 characters, with top `Earlier`/`Later` scroll refs and server-side scope/fingerprint re-authorization on every
call. Pass `allow_browse=True` (default `False`) to also register `browse_conversation_history(since=None, until=None,
cursor=None)` (up to 20 compact turns newest-first within 8,000 characters, exempt from `ToolOutputLimits`, stateless
keyset cursor pagination) and add optional ISO-8601 `since`/`until` bounds to `search_conversation_history`.

To search an instrumented agent's past runs in Logfire, with nothing stored locally, use the shipped
`LogfireHistorySource()` (install `pydantic-ai-harness[logfire]` with `logfire>=5.0.0`; a given `client` is reused
across queries, the default one is built per query). With no arguments it uses the configuration the instrumentation uses (`logfire.configure()`):
the project API key from `LOGFIRE_API_KEY` (it needs `project:read_otlp`, plus `project:write_otlp` to also send; a
write token can't query; the key must belong to the project the agent sends to), the service name, and the deployment
environment (runs with no environment when none is configured; `environment=[...]` changes it, `[]` searches nothing;
an environment set only via `OTEL_RESOURCE_ATTRIBUTES` isn't seen, so set it in `configure()`). Or pass `client` (an
`AsyncLogfireQueryClient` with a read token) and `service_name`. By default agents share runs under the same
`name` (`'agent'` if unnamed); `agents='all'` or a list of names widens it (list old names after a
rename). `conversation_ids` (an allowlist; empty searches nothing) narrows further; the model never chooses the scope.
If the run isn't traced or `include_content=False`, the result starts with a note that it isn't being recorded. A
custom source can scope itself per run the same way by implementing an async `RunScopedHistorySource.for_run(ctx)`. A Logfire
key reads its whole project, so the key's project, not the source, is the boundary: use one project per tenant or pass each user's `conversation_ids`. The
traces need message content (`include_content=True`, the default) and instrumentation version 3 or later. A run's
span holds its history as it stood at the end, so messages compacted away within a run are not searchable; use
`StepPersistence` with `SqliteIndexedHistorySource` for agents that compact within a run. Optional:
`lookback=timedelta(days=30)`, `max_runs=20` (whole conversations read and ranked per search).

Gotchas:
- `scope` defaults to `'conversation'`. A step store has no per-run store resolver or
  tenant filter: to search one tenant's earlier conversations, give each tenant its own step store and pass
  both capabilities per run with `scope='all'`:
  `agent.run(q, capabilities=[StepPersistence(store=s), ConversationSearch(SnapshotHistorySource(s), scope='all')])`.
- `scope='all'` is safe only when the source is limited to one principal: a step store holding one principal's
  history, or a `ConversationStoreHistorySource` with that principal's `conversation_scope` (static or resolved per
  run via a callable).
- `'conversation'` matches runs by `conversation_id`. Pass an authenticated, tenant-scoped
  `agent.run(..., conversation_id=...)`; follow-up runs that thread `message_history` inherit it,
  a run with neither gets a fresh id and searches only itself.
- `SnapshotHistorySource(store)` raises `TypeError` at construction if the store lacks
  `list_runs` / `list_snapshots`; the shipped `InMemoryStepStore`, `FileStepStore`,
  `SqliteStepStore`, `MongoStepStore`, `PostgresStepStore` all work. A custom `HistorySource` must
  populate
  `conversation_id` on its `RunRecord`s.
- Recovery of compaction-dropped messages depends on pre-compaction snapshots still being
  retained (`max_snapshots_per_run` can prune them). The corpus is rebuilt on every call, so cost
  grows with in-scope history.
- One search scores only the newest `max_scanned_messages` in-scope messages and says so in its
  result when it skipped older ones; a `run_id` search reaches an older run. It also raises one
  `UserWarning` per `ConversationSearch` when the scan limit cuts the corpus, naming the limit.
  That warning means a long session is losing search coverage: use `SqliteIndexedHistorySource`,
  which ranks its own index and has no scan limit. Queries over 1,000 characters or 32 unique
  terms raise `ModelRetry`.
- History a run inherits through `message_history` is indexed under the run that first
  persisted it; a request a later run adds an instruction change to is indexed again with that
  change, so its other parts can match twice. Excerpts are clipped to 500 characters; when the matched term lies past the cutoff,
  the excerpt shows the text around it. The `\w+` tokenizer cannot match a word inside unspaced
  CJK or Thai text.

## WorkLog

Records every tool call that ran, with its full result before `ToolOutputLimits` reduces it, plus
the model's text replies, in one log per `conversation_id`. Calls a Code Mode script makes inside
`run_code` get their own entries, with `run_code`'s call id as `parent_tool_call_id`. Adds two
tools, usable from Code Mode code too: `search_work_log(query=None, tool_name=None,
limit=10)` (BM25 over tool name, arguments and result; newest first without a query) and
`read_work_log(seq, offset=0, limit=200, from_end=False, pattern=None, unit='lines')` (one entry in
full, paged by line with `read_tool_result`'s caps: 1,000 lines, 50,000 characters, literal
`pattern`; `unit='bytes'` pages raw bytes, and `cut_at` says where a line the cap cut continues).

```python
from pydantic_ai import Agent

from pydantic_ai_harness import WorkLog
from pydantic_ai_harness.work_log import FileWorkLogStore

agent = Agent('test', capabilities=[WorkLog(FileWorkLogStore('work-logs'))])
```

Key parameters: `store` (required), then keyword-only `record_text=True`, `record_thinking=False`,
`max_scanned_entries=2000` and `id='work_log'` (also the toolset's id). Stores: `InMemoryWorkLogStore` (call `discard(log_id)` when a
conversation ends), `FileWorkLogStore(directory)` (one JSONL file per conversation; `forget(log_id)` drops its cached keys),
`WorkspaceWorkLogStore(workspace=None)` (one file per entry under
`.pydantic-ai-harness/work-log/<log>/` in the run's workspace), or your own `WorkLogStore`
(`append`, `read`, `locate`).

Gotchas:
- Also logged: native (provider-run) tool calls with their results, and output tool calls with
  the output the model wrote (never an output function's return value).
- Not logged: approval-gated calls until they run, external results passed in `DeferredToolResults`,
  argument-validation failures, the work log's own tool calls, user prompts, files (a placeholder
  names the media type), and history the run is given that this log never recorded.
- It can't be loaded from an agent spec (`get_serialization_name()` returns `None`); build it in Python.
- A search with a `query` scores only the newest `max_scanned_entries` entries that pass the
  filters, and its `unsearched_entries` counts the older ones skipped. Queries over 1,000
  characters or 32 unique terms raise `ModelRetry`.
- `ModelRetry` is logged as `retried`; other exceptions as `failed`, by type only, and still raised. A result an outer hook rejects gets a `success` and a `retried` entry.
- Both tools' returns are exempt from `ToolOutputLimits`. Both tools are `'redacted'` for UI
  clients, since they return other tools' results, a `'private'` tool's included.
- `ToolBridge`'s `tool_call` and the tool it runs share one `tool_call_id`.
- `seq` follows the order calls finished, so a nested Code Mode call comes before its `run_code`.
- It adds no instructions; `ResetCompaction`'s notice points the model at the log.
- Under durable execution each recorded entry is one `append` operation. Every store supports one
  writer process per log: with one worker use the file or workspace store, which survive a worker
  restart; with several, write a `WorkLogStore` over storage that assigns `seq` atomically.
- `conversation_id` is trusted as given: derive it from the authenticated user in multi-tenant apps.
- Each search reads the whole log, so it slows as the log grows; the workspace store reads one file
  per entry, one round trip each in a remote sandbox.

## Skills

Loads Agent Skills (`<library>/<skill>/SKILL.md`) as deferred capabilities: the model sees each
skill's name and description, followed by its `when_to_use` if set, and loads the body by
calling core's `load_capability` tool with `{'id': '<skill name>'}`. Put when to load a skill in
`when_to_use` (a whole clause such as "Use when ..."), not in the description.

```bash
uv add "pydantic-ai-harness[skills]"
```

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_harness import Skills

agent = Agent(
    'test',
    capabilities=[LocalWorkspace('.'), Skills('.agents/skills', include=['code-review'])],
)
```

Signature: `Skills(directories, *, include=None, exclude=None, missing_directories='skip',
duplicate_names='error', unknown_names='error', workspace=None)`. `directories` is one path or a sequence of library
directories (not individual skill folders), in precedence order.

Missing libraries are skipped by default (`missing_directories='skip'`: absent folders are left out quietly; a
file, a skill package, or a directory the workspace raises `PermissionError` for, in their place, is left out with a
`UserWarning`; pass `'error'` to fail the run instead). To layer project and personal libraries as coding agents do,
also pass `duplicate_names='keep_first'` (the earlier directory's valid skill wins, the other is skipped with a
`UserWarning`).

A host that lets a person invoke a skill (a `/code-review src/app.py` command) reads the catalog
with `catalog = await skills.load(LocalWorkspaceBackend('.'))` and sends
`skill.render(arguments)` as the prompt: `$ARGUMENTS` in the body is substituted, else
`ARGUMENTS: ...` is appended (indexed forms like `$0` and `$ARGUMENTS[0]` are left as-is).
`await skill_source(workspace, skill.path)` (from `pydantic_ai_harness.skills`) is the `WorkspaceSource` a run
gives the skill's file: when its `authority` is below `'operator'`, send the text in a capability part with that source,
not as the prompt. For a library lowered with `with_authority('none')`, use `source.lowered('none')`.
`catalog.skipped` lists the `SKILL.md` files and library paths left out as `SkippedSkill(path,
reason, message)`, `reason` one of `'invalid'`, `'duplicate_name'`, `'not_a_directory'`,
`'skill_package'`, `'unreadable'`, `'flagged'` (the `scanner=` skip), for the host to show; `load` emits no warnings itself.
`catalog.advice` holds the run's other warnings (overlong descriptions, unimplemented
frontmatter fields), for a host that hides warnings to show.

Frontmatter `disable-model-invocation: true` keeps a skill out of the model's catalog
(`SkillDefinition.model_invocable` is `False`) but `load` still returns it, for a host command.
`user-invocable: false` sets `SkillDefinition.user_invocable` to `False`, for a host to offer no
command; the model still sees it. Either field with a value other than `true` or `false` skips the skill.

Gotchas:
- Without PyYAML (the `skills` extra) importing the loader raises `ImportError`.
- Skills shipped with the app: keep `Skills` and pass
  `workspace=LocalWorkspaceBackend(Path(__file__).parent)` (a path on disk, not an
  `importlib.resources` `Traversable`); relative library paths resolve against it, and the run needs
  no workspace of its own (or its workspace can be a sandbox). The loaded instructions leave out
  the skill directory; pass `read_files=True` for the model to read `references/` from there, and
  put the library in the run's workspace with `Shell` there to run `scripts/`. Otherwise `Skills`
  reads from the run's workspace, and a run without one fails at start.
- No auto-discovery of `.agents`, `.claude`, or `~`: pass every library explicitly, and spell out
  a home path (workspace paths never expand `~`). Only immediate child directories with a
  `SKILL.md` count. A skill found twice (symlink or byte-identical `SKILL.md`; bundled files are
  not compared) counts once.
- `include` and `exclude` are mutually exclusive; unknown names fail at run start, and so do
  duplicate selected names and missing library paths with the default `'error'` options.
  `unknown_names='skip'` ignores names no library has, for a selection shared across projects.
  Malformed frontmatter or a name not matching its directory warns and skips that skill.
- With no skills found, `Skills` adds no instructions and no `load_capability` tool.
- `description` is required. The loaded instructions name the skill's directory in the run's
  workspace (not for a `workspace=` library), so a model with file or shell tools can follow
  `references/` or run `scripts/`, and `${CLAUDE_SKILL_DIR}`/`${SKILL_DIR}` become that directory.
  `Skills` never runs bundled files. `Skills(..., read_files=True)` adds a `read_skill_file(skill,
  path)` tool for a loaded skill's text files, confined to its directory and working for a
  `workspace=` library too, so no `FileSystem` is needed. Fields like `allowed-tools`, `model`,
  `hooks` are accepted but not implemented (one aggregated `UserWarning`); `when_to_use` is
  honored.
- Skill bodies become model instructions: load only trusted libraries. `include`/`exclude` are
  catalog selection, not access control. A skill whose `SKILL.md` is below `'operator'`
  workspace authority (`authority_of(path)`, e.g. an untrusted repo) stays out of the catalog and
  `load_capability`: the model gets `list_skills` (`{'skills': {name: description + when_to_use}}`, plus `'skipped'`
  messages when a re-read skips one) and `load_skill(name)`, both returning tool output, with a fixed note
  telling it to check `list_skills` at the start of a task. The tools re-read only the skills the run started
  with; skips warn once, at run start. With `read_files=True`, `read_skill_file` reads a listed skill's files
  without a `load_capability` first, also as tool output; an `'operator'` skill must still be loaded.
  A skill at `'user'` authority (e.g. `LocalWorkspace(..., authority='user')`) is additionally listed in the
  conversation, and `load_skill` adds its body after its result instead of returning it: framed data on the user
  channel attributed to the user's `SKILL.md`, never in instructions or tool definitions. Compaction keeps the
  latest body of each loaded skill (`compaction_survival` keyed by skill name).
- Instructions that are not `SKILL.md` packages in a directory go in a core deferred
  `Capability(id=..., description=..., instructions=..., defer_loading=True)` instead: ones defined
  in Python, files in a custom format
  (https://pydantic.dev/docs/ai/capabilities/on-demand/#loading-skills-from-markdown-files), and
  ones kept in a database, read in an `@capability.instructions` function
  (https://pydantic.dev/docs/ai/capabilities/on-demand/#loading-runbooks-from-a-database).
- In agent specs: `Skills: {directories: .agents/skills, include: [...]}` with
  `custom_capability_types=[Skills]`.

## PydanticAIDocs

Adds one tool, `read_pyai_docs(topic)`, returning a Pydantic AI docs page with its model aliases
replaced by the models they name, plus a short cache-stable instruction to read docs before writing
capabilities, hooks, tools, or toolsets. It serves only these six Pydantic AI pages
(`PydanticAIDocsTopic`), not your own docs: `capabilities`, `hooks`, `tools`, `tools-advanced`,
`toolsets`, `agent`.

```python
from pydantic_ai import Agent

from pydantic_ai_harness import PydanticAIDocs

agent = Agent('test', capabilities=[PydanticAIDocs()])
```

Parameters: `local_docs_path: Path | None = None`, `cache: bool = True` (memoize per run),
keyword-only `remote_ref: str | None = None` (git ref to fetch from; `None` is the installed
`pydantic_ai` release's tag, `main` for a dev build).
Resolution per call: `{local_docs_path}/{topic}.md` in the run workspace (falling back to the
`PYDANTIC_AI_HARNESS_DOCS_PATH` env var), then
`https://raw.githubusercontent.com/pydantic/pydantic-ai/{remote_ref}/docs/{topic}.md`, else an error.

Gotchas: the local path is read through the run workspace only, with no `workspace=` override (in
a sandbox the checkout must be in the sandbox); with a local path set and no workspace, the run fails at start. With no
local path, the first read of each topic in a run fetches it from GitHub (every read with
`cache=False`). `~` is not expanded. It never runs git, so keep a local checkout current yourself. Use `pydantic_ai_harness.pydantic_ai_docs`; the old `docs`
module and `PyaiDocs` names are removed (rename a `PyaiDocs` spec block to `PydanticAIDocs`).

## AnnounceCurrentTime

Adds one instruction stating the weekday and date (`precision='date'`, the default) or the hour
(`precision='hour'`) in `timezone` (an IANA name or a `tzinfo`, default UTC; a name needs the system
time zone database or the `tzdata` package, which Windows lacks by default). The time comes from the
timestamp of the request being sent, so it reads no clock and is safe in durable workflow code. A new
value is appended to the history (`on_change='append'`, keyed by `id='current_time'`), so the prompt
cache holds; there is no finer precision than the hour.

```python
from pydantic_ai import Agent

from pydantic_ai_harness import AnnounceCurrentTime

agent = Agent('test', capabilities=[AnnounceCurrentTime(timezone='Europe/Amsterdam')])
```

## See also

- https://pydantic.dev/docs/ai/harness/memory/
- https://pydantic.dev/docs/ai/harness/conversation-search/
- https://pydantic.dev/docs/ai/harness/work-log/
- https://pydantic.dev/docs/ai/harness/skills/
- https://pydantic.dev/docs/ai/harness/pydantic-ai-docs/
- https://pydantic.dev/docs/ai/harness/announce-current-time/
- https://pydantic.dev/docs/ai/harness/step-persistence/
- https://pydantic.dev/docs/ai/capabilities/on-demand/
