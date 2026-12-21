# Conversation Storage

> Rules for storing conversations and sessions: `Conversation`, `ConversationStore` and its backends, and the harness stores around them (`StepPersistence`, `MediaStore`, `Memory`, `ConversationSearch`)

**When to check**: Whenever you write or review code that changes `conversation.py`, `conversation_store.py`, `_run_conversation.py`, `_conversation_marks.py` or `_appended_messages.py`; that appends to, drops from or replaces messages in a run's history from framework code; that adds a field a run carries to its result's `conversation`; or that changes a harness store under `conversation_store/`, `conversation_search/`, `memory/`, `media/` or `step_persistence/`. This is the `storage-memory` area in [`.github/scripts/review_areas.py`](../.github/scripts/review_areas.py).

Each rule names the PR, issue, code or test that decided or enforces it. Check the anchor before you argue with a rule. If the code has moved, update the rule.

last checked: 2026-12-18 @ ef56eb867a

## What the area is for

A conversation outlives the run that produced it. A run takes a [`Conversation`](../pydantic_ai_slim/pydantic_ai/conversation.py) (`conversation=`) and returns one (`result.conversation`). A [`ConversationStore`](../pydantic_ai_slim/pydantic_ai/conversation_store.py) loads and saves it between runs. User docs: [`docs/persistence.md`](../docs/persistence.md), [`docs/message-history.md`](../docs/message-history.md), [`docs/harness/conversation-store.md`](../docs/harness/conversation-store.md).

The parts, from the run outward:

- **`Conversation`** (`conversation.py`, #8337) carries what the messages can't: `usage` (a trimmed history no longer accounts for what it cost, and `tool_calls` is not on any message), `conversation_id`, and `deferred_tool_requests` (which kind of answer each paused call needs, and its metadata). It also carries two pieces of store bookkeeping: `revision` and `new_message_index`.
- **The run side** (`_appended_messages.py`, `_run_conversation.py`). `AppendedMessages` records the history a run was given and every message the run appended, whatever a capability later drops from `ctx.messages`. `conversation_from_state` builds `result.conversation` from that record (#13211). `failed_run_conversation` builds the conversation an `AgentRunError` carries (#12324).
- **The store** (`conversation_store.py`). It keeps each conversation as a chain of `ConversationEntry` (one message each, pointing at its parent) and a `ConversationRecord` (head entry, usage, deferred requests, scope, branches, title, metadata, revision). The base class implements `load`, `save`, `branch`, `fork`, `update`, `delete` and `list_conversations` on five backend primitives: `read_record`, `read_records`, `write_record`, `delete_record`, `read_entry`. `read_history` and `write_details` are optional overrides.
- **Marks** (`_conversation_marks.py`). `mark_stored` remembers which message objects the store already has, outside the dataclass fields. `stored_boundary` returns `new_message_index` only while those objects are still the conversation's first messages, by identity.
- **Backends** (harness `conversation_store/`, #10473). `SqliteConversationStore`, `PostgresConversationStore` (pool or caller-owned `connection=`, #15814) and `MongoConversationStore`. Their codec (`conversation_store/_codec.py`) reuses `step_persistence`'s message keying and media externalization: each message's JSON is stored once, keyed by SHA-256, and parts of 64 KiB and up are externalized to a `MediaStore`.

The rest of the area is harness code under `src/pydantic_ai_harness/pydantic_ai_harness/`. See "Step persistence, media, memory and search" below.

## Invariants and decided rules

### What is stored

- **The stored conversation only grows.** A save appends; it never deletes or rewrites a stored entry. A history that was rewritten rather than extended branches off the last shared message, and the old line stays listed in `ConversationRecord.branches` (#10658). Compaction is recorded as a part inside a message, not by removing messages (#16164 tracks keeping a compaction marker).
- **What a capability does to the history a run is sent never changes what's stored.** `result.conversation` holds the given history plus every message the run appended, even when a capability trimmed or replaced messages mid-run. `all_messages()` and `new_messages()` stay the trimmed history the model saw (#13211, fixing #12588; direction from rscholz98's review of #10658).
- **Framework code that edits the run's history keeps `AppendedMessages` in step.** Append with `append_to_history(ctx, ...)` or `state.appended_messages.append(...)`, and record a replacement or removal with `appended_messages.replace(old, new_or_None)`. A plain `ctx.messages.extend(...)` or `state.message_history.append(...)` in framework code leaves a message out of `result.conversation` when a capability later drops it (#13211; current call sites in `_agent_graph.py`, `_enqueue.py`, `_tool_execution.py`). Capability authors edit `ctx.messages` or `request_context.messages` as before: the record is built around them.
- **A redaction a capability applies to a copy of a message does not reach the store.** The store keeps the original as the run appended it. Redact at the store or serialization boundary instead (follows from the rule above, #13211). Request-only edits go through `before_model_request` editing `request_context.messages` (#14559, closed by docs in #15955).
- **Bug fixes for what `save` stores go in the store, not the run.** A run-side fix changes `result.conversation.messages` for every in-memory caller who never uses a store (D1 in #13272's description).
- **A failed run's conversation can be saved.** `AgentRunError.conversation` and `capture_run_conversation()`. A nested run's error carries the outer run's conversation. Plain `Agent` users see no change (#12324).
- **One entry per position.** A store must not deduplicate equal messages within one history: each position gets its own entry, even when two messages share one stored JSON row (`ConversationEntry.id` docstring; `test_a_message_repeated_in_one_history_keeps_an_entry_per_position` in `ConversationStoreContract`, #18363).

### Saving and concurrency

- **`revision` is an opaque token, compared for equality only.** It is a fresh uuid7 on every save, so a conversation deleted and created again under the same id gets a new one and a copy loaded before the delete can't be saved over it (#10658). Don't make it a counter.
- **A stale write raises `ConversationConflict`, never a driver error, `KeyError` or `LookupError`.** `ConversationStore._history_of` turns a `LookupError` from a history another writer released into a re-read, and raises only when the record is unchanged. `branch` and `fork` read the branches a record left through `_history_of` too, so a concurrent delete raises `ConversationConflict` there (#16190). Backends map their own races to `ConversationConflict` (#10473 review; cases that leaked: #15357, #16161). `PostgresConversationStore` sets `READ COMMITTED` on each pool write, so a pool that defaults to a stricter level doesn't raise `SerializationError`; on a caller's `connection=`, the caller's transaction sets the level (#15444).
- **`update` (title, metadata) never changes `revision`, and a save never undoes an update.** Backends keep `title` and `metadata` beside the record JSON (`_codec.dump_record` excludes them), and `write_record` doesn't overwrite them. `metadata` is replaced whole. `write_details` stays optional, raising `NotImplementedError` by default, so third-party backends written before #12311 keep working (#12311).
- **`new_message_index` decides how `save` finds the new messages.** Messages from the index on are appended, without comparing the ones before it, while `stored_boundary` confirms they are the objects the store marked. Otherwise `save` compares with the last `new_message_index` stored messages (or all of them when it is `None`), and falls back to `_sent_as_cleaned` for a history the run cleaned before sending, by merging adjacent requests for example (`conversation_store.py` `save`, `_unsaved_after_history`). Messages are matched with `==`.
- **A backend writes a save's new entries and its record together where it can.** SQLite and Postgres do it in one transaction, or in a savepoint on a caller-owned connection (#15814). Mongo has no transactions: it writes entries first, so a conflicting save leaves unreferenced entries, and `delete` removes only the record (documented in `MongoConversationStore`'s docstring and the harness README).
- **`write_record` checks that `record.head_id` and every new entry's parent exist**, raising `ConversationConflict` when a concurrent delete released them (`_sqlite.py` `_sync_write_record`, contract tests `test_a_write_continuing_from_a_released_entry_conflicts` and `test_a_record_pointing_at_a_released_history_conflicts`).

### Scope and identity

- **Keys are ids only, and `scope` is an opaque owner string kept on the record.** Entries, messages and branches have no scope, and a message two scopes hold is stored once. So `scope` filters what the store returns; isolating tenants (row-level security) stays with the application (harness README "Storing conversations"; per-scope dedup is tracked in #9786).
- **Every method that reads or changes a stored conversation takes `scope=` and treats another scope's conversation as missing.** `fork` included: its `scope=` is the new conversation's, and `source_scope=` defaults to it, so a fork only copies the same owner's conversation. Pass another owner's scope as `source_scope=`, or `None` for any (#16105, fixing #15358). `save` without `scope=` saves into whatever scope the record has.
- **The run-level `user_id` (#15986, `RunContext.user_id`) is not `scope`.** No store, `ConversationSearch` or `Memory` reads it; the application passes `scope=`, `conversation_scope=` or a `Memory` namespace itself. A PR that connects them is new public API (see "What needs a human").

### Format and backends

- **Records carry `format_version: Literal[1]`.** A change to the stored shape bumps it and adds a reader for the old one. Reading `format_version` and per-entry versioning are tracked in #9786.
- **`ConversationEntry.kind` is `'message'` today**, so other kinds of entry can join the log without a migration (`conversation_store.py`). A new kind is a format change.
- **Backends live in the harness, core ships only `InMemoryConversationStore`** (#10473). `InMemoryConversationStore` deep-copies everything it stores and returns, as a serializing store would.
- **A backend that can read a whole history in one query overrides `read_history`**, and SQLite, Postgres and Mongo all do (`_HISTORY_SQL`, the Postgres recursive CTE, Mongo's `$graphLookup`).
- **Backend tables and collections are named `conversation_*`, or `{table}_conv_*` for Postgres**, so they can share a database or prefix with the step stores (harness README).

### Sessions: `ConversationStore` vs `StepPersistence`

- **Sessions go in `ConversationStore`.** `StepPersistence` stays supported for recovering runs (step events, the tool-effect ledger, continuing or forking a run from a settled step), with no deprecation. Moving sessions over is a documented recipe ("Moving sessions to a `ConversationStore`" in the step persistence README), not public API (#13652).
- **Pax does not use `ConversationStore` yet.** It keeps sessions in the harness's `step_persistence.conversations.SqliteSessionStore`: one `conversations` row per conversation with the whole history as JSON, an integer revision raising `SessionConflict`, media of 64 KiB and up in a `media` table, no `scope`. A save keeps the stored prefix this store instance last wrote and rewrites only the rest, checked by a per-write token in `conversation_writes` that triggers drop on any other write (#16766). It shares `~/.config/pydantic-ai-pax/sessions.db` with Pax's `SessionStepStore`, a `SqliteStepStore`. `delete` removes the conversation's runs and the delegated runs below them; `prune_runs(finished_before=)`, run by `pax sessions prune --older-than DAYS`, deletes finished runs' step data and keeps conversation heads (#18254).

## Step persistence, media, memory and search

Check these rules when reviewing harness storage changes. Each README describes the full contract.

- **`StepPersistence`** ([README](../src/pydantic_ai_harness/pydantic_ai_harness/step_persistence/README.md), [docs](../docs/harness/step-persistence.md)) records what each run did: events, continuable snapshots and the tool-effect ledger, in `InMemoryStepStore`, `FileStepStore`, `SqliteStepStore`, `PostgresStepStore` or `MongoStepStore`.
    - Snapshots store each message once and serialize only new messages (#15577), save once per step and skip a snapshot equal to the last one (#16522), and store each distinct `instructions` string of 1 KiB or more once by SHA-256 inside the step store, never the `MediaStore` (#16526). `SqliteStepStore` stores an earlier snapshot as a delta of the next (`base_seq`, `prefix_len`), so references grow with the history; the newest and newest `complete` snapshots keep all their references (#18466).
    - Format changes are upgrade-only: rows from earlier releases still read, earlier releases can't read new rows. A PR that changes a stored shape keeps the old reader.
    - SQLite deletes messages and instructions no snapshot references; Postgres and Mongo keep them, because deleting one could race a concurrent save. Externalized media is never garbage-collected.
    - `from_spec` file and SQLite stores default to `.pydantic-ai-harness/` on the machine running the agent, not in the workspace (#17874, #18506).
- **`MediaStore`** ([README](../src/pydantic_ai_harness/pydantic_ai_harness/media/README.md), [docs](../docs/harness/media.md)): `FileMediaStore`, `SqliteMediaStore`, `S3MediaStore`, `MongoMediaStore`, `PostgresMediaStore`. Content-addressed by SHA-256, so identical bytes are written once. Step persistence, the conversation store codec and `SqliteSessionStore` share `externalize_media` and `restore_media`. A marker newer than the reader supports raises `ValueError`. `may_externalize` lets a caller skip the walk for a message it can't change (#16766).
- **`Memory`** ([README](../src/pydantic_ai_harness/pydantic_ai_harness/memory/README.md), [docs](../docs/harness/memory.md)) is a separate store, keyed by a namespace application code resolves, never the model. Its snapshot is recorded in history once per run in which it changed, and sent unchanged after that (#10903). Run-start context goes before the prompt with `enqueue(placement='before_prompt')` (#14269). Workspace content below `'operator'` authority never reaches instructions (#11837). Store I/O inside its tools runs as a `durable_operation` (#9832, #12415). Writes are compare-and-swap with an idempotency id per tool call; a custom store makes both checks atomic. `FileMemoryStore` paths, absolute ones too, are inside the workspace; `SqliteMemoryStore` is on the machine running the agent (#18506). Spans carry no memory content (#15565).
- **`ConversationSearch`** ([README](../src/pydantic_ai_harness/pydantic_ai_harness/conversation_search/README.md), [docs](../docs/harness/conversation-search.md)) leaves the stored history unchanged. An indexed source can write its own tables in the same database:
    - `ConversationStoreHistorySource` (#17372) searches a `ConversationStore` through its public reads, passing its required `conversation_scope` as `scope=`. It covers the current history `load` returns, not left branches; a message a fork shares with its source is returned once.
    - `SnapshotHistorySource` replays `StepPersistence`'s `complete` snapshots, indexing inherited history under the run that first persisted it, so it finds turns compaction dropped (#10749, #17172, #17262).
    - A `SearchableHistorySource` ranks in its own index (#16599). `SqliteIndexedHistorySource` (#10786) is the shipped one, for a `SqliteStepStore`: it writes `conversation_search_*` tables and triggers into the step store's database, one trigger on `runs`, so deleting a run then needs FTS5.
    - Over a `HistorySource`, ranking runs on the event loop, so each search is bounded: `max_scanned_messages` (warning once when it skips history, #17380), query length and term limits (#14882). `scope` is `'conversation'` or `'all'`; anything else raises `ValueError` (#16672).

`Conversation` and `StepPersistence` meet only through shared code: both externalize media with the same walker and key messages by SHA-256, and `step_persistence` has the importer from sessions to a `ConversationStore` (`tests/harness/step_persistence/test_conversation_store_migration.py`). Neither reads the other's tables at run time. The harness backends and step stores use distinct table names so they can share a database. Pax keeps its session and step stores in `sessions.db`.

**Capability state** (#10141 `CapabilityStorage`, `StatePart` #15797) belongs to message history ([message-history-and-caching.md](message-history-and-caching.md)), not this area. The boundary:

| | Stores | Where | Keyed by |
| --- | --- | --- | --- |
| `ConversationStore` | The conversation: messages, usage, deferred requests, title, metadata, branches | A database the application picks | `conversation_id` plus `scope` |
| `StatePart` (#15797) | Conversation-scoped capability state, as non-rendered parts in the history | Inside the messages, so inside whatever stores the conversation | Its position in the history |
| `CapabilityStorage` (#10141, after V1) | Capability data that isn't conversation-scoped (memory receipts, step snapshots, spend), with per-path trust (#9004) | An attachable store | Capability and path |
| `StepPersistence` | What each run did: step snapshots, events, the tool-effect ledger | A step store | `run_id` and `conversation_id` |

What this area owes them:

- A `StatePart` round-trips through every backend unchanged and in position. A store must not deduplicate equal parts or messages within one history: each position gets its own entry, even when two messages share one stored JSON row (`ConversationEntry.id` docstring). `ConversationStoreContract` pins both on every backend: one entry per position for a repeated message, and `StatePart`s that load back unchanged, so continuing a loaded conversation doesn't branch it.
- Sharing one database is already the convention: the harness backends and step stores use non-clashing names, and Pax keeps both in `sessions.db`. A `CapabilityStorage` backend could join that database the same way. No API or ruling defines that yet, so a PR that adds one is a design question.

## Known failure classes

1. **`save` guessing which messages are new.** The run cleans the history it was given (merging a stored output-tool result into the next prompt), and the store must work out what changed: #12822 (fixed by #13272), #13276 and #13547 (#13211, #14737), #14739 and #14740 (#14710). The guessers are `_sent_as_cleaned` in `conversation_store.py` and `_split_merged_tail` and `_HistoryMerge` in `_run_conversation.py`. #14932 proposes recording what the run did instead; until a redesign lands, the guessers stay.
2. **A mid-run trim losing the run's messages from the store**: #12588 (#13211).
3. **A result path that drops `revision` or the stored mark**, so the next save conflicts or re-stores: `run_stream` and a rebuilt `stream.result` (#14710 cases 4 and 5).
4. **Races surfacing as raw errors** (foreign-key violation, deadlock, `SerializationError`, `LookupError`): the #10473 review, #15357, #16161, #15444, #16190.
5. **State kept per conversation that belongs to a branch**: #14804 (`branch` drops a paused turn's `deferred_tool_requests`), #14803 (a UI tab on an older branch appends to the other one).
6. **Equality that changes across serialization**, so a JSON round trip looks like a rewrite and branches: #12616 (a tool return's `datetime` or `tuple` comes back as `str` or `list`).
7. **Search re-reading, over-reading or double-indexing history**: #10748 and #10769 (#10749), #14878 (#14882), duplicate hits after a compaction (#17172), re-indexing with a dynamic system prompt (#17262).
8. **Memory placement, durability and tenant scope**: #10170, #14268, #9437, #9487, #10808.
9. **Stores that grow without bound**: #9983 (#9982, inline snapshots), #14758 (#15019), snapshot references growing with snapshots times history (#15577, #16526, #18466), Pax runs (#18254). Postgres and Mongo step stores and every `MediaStore` still don't collect unreferenced content.

## Guardrail tests

- `tests/test_conversation.py`: the `Conversation` bundle and every entry point that takes `conversation=`.
- `tests/test_conversation_store.py`: core store semantics, with a regression test for each failure class above. Run against `InMemoryConversationStore`.
- `tests/harness/conversation_store/_contract.py`: `ConversationStoreContract`, the shared backend contract (conflicts, title survival, scope listing, fork sharing and delete reachability, missing entries, an entry per position, media, concurrent saves). `test_conversation_stores.py` runs it for SQLite (file and caller connection) and Postgres (pool and caller connection); `test_mongo.py` for Mongo. A new backend subclasses it.
- `src/pydantic_ai_harness/integration_tests/postgres/test_live_conversation_contract.py`: the contract against a live Postgres.
- `tests/harness/step_persistence/`: snapshots and retention (`test_incremental_snapshots.py`, `test_snapshot_retention.py`, `test_frontier.py`), backends, `SqliteSessionStore` (`test_conversations.py`) and the sessions importer (`test_conversation_store_migration.py`).
- `tests/harness/media/`: every `MediaStore` and the walker.
- `tests/harness/conversation_search/`: the scan (`test_conversation_search.py`), `ConversationStoreHistorySource` (`test_store_source.py`), searchable sources (`test_indexed_search.py`, `test_sqlite_indexed_source.py`) and Temporal (`test_temporal.py`).
- `tests/harness/memory/`: memory.
- `tests/test_model_request_message_persistence.py`, and the `conversation_store=` tests in `tests/test_ui.py`, `tests/test_vercel_ai.py` and `tests/test_ag_ui.py`.

## This check

A reviewer of a PR in this area verifies:

1. Nothing stored is deleted or rewritten by `save`. A rewritten history branches.
2. Framework code that appends to, replaces in or drops from a run's history keeps `AppendedMessages` in step, and `result.conversation` still holds every message the run was given or appended. `all_messages()` is unchanged.
3. A fix for what gets stored is in the store, not the run, unless the PR shows why the run must change.
4. Every new race path ends in `ConversationConflict` (or `SessionConflict`, `MemoryOperationConflictError` for those stores), and a test forces it (the contract has helpers such as `_hold_writes_until_both_read`).
5. Every method that reads or changes a stored conversation honours `scope=`, and a search source honours its owner scope.
6. A field added to `Conversation` or `ConversationRecord` is copied in `conversation_from_state`, `_copy_requests`, `load`, `branch`, `fork` and `save` as needed, survives `ConversationTypeAdapter` and every backend's codec, and is covered by a contract test. A stored-shape change bumps `format_version`.
7. A backend change passes `ConversationStoreContract` on every backend it touches, and states in its docstring and README what `delete` removes.
8. A `Conversation` that was serialized, windowed with `load(limit=)`, or copied still saves without spurious branches. Check the `new_message_index` path and the compare path both.
9. A step, media or session store change still reads what earlier releases wrote, and says what pruning or deletion removes and what it keeps.
10. Docs: `docs/persistence.md`, the harness READMEs and their `docs/harness/` pages say the same thing, and the skill references are updated for a user-visible change: `building-pydantic-ai-agents` (`SKILL.md`, `references/INPUT-AND-HISTORY.md`, `references/PRODUCTION.md`) and `pydantic-ai-harness` (`references/RUNTIME-AND-EXTENSION.md`, `references/CONTEXT-MANAGEMENT.md`, and `references/KNOWLEDGE-AND-MEMORY.md` for `Memory` and `ConversationSearch`).
11. Related work: a proposal for new public API or a new store, search or session feature says how it relates to work already in flight, searched by its API words across open issues and PRs and the area docs. It names what it connects to, or says none was found and what was searched. Flag a PR that duplicates or ignores it. Known neighbours: capability state (#15797, #10141, #9004), `StepPersistence` and its sessions importer, compaction's record of what it dropped (#13989, #16164), cross-session search (#9173), UI adapters' `conversation_store=` (#11031, #14803), the user-facing conversation (#14377), and run-level `user_id` (#15986).
12. The canary rule below holds.

## What needs a human

- New public API on `Conversation`, `ConversationStore` or `ConversationRecord`, including query filters (`updated_at` ranges, cursors, metadata filters), retention, or a `user_id` to `scope` mapping.
- A new backend engine, or a change to what `delete` removes on an existing one.
- A change to the stored format, `format_version`, or `ConversationEntry.kind`.
- Anything that makes `scope` or `Memory` namespaces an isolation guarantee (a `THREAT_MODEL.md` change, which needs maintainer sign-off).
- Replacing the `save` guessers (#14932), moving Pax sessions onto `ConversationStore`, or adding capability state storage.

## Canary rule

A backend's tables or collections are named with the `conversation_` prefix (Postgres: `{table}_conv_`), so they can share a database with the step and media stores. A PR that adds or renames one without the prefix breaks this rule.
