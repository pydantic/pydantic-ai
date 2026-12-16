# Runtime and Extension

How a harness agent is routed, persisted, made durable, configured, extended, and served. This covers model-based
selection (`ModelRouter`), saving and resuming runs (`StepPersistence`), AWS Lambda durable functions (`AWSLambdaDurability`), Absurd durable
tasks (`AbsurdDurability`), pgtask durable tasks (`PGTaskDurability`), Render Workflows, harness capabilities under core durable execution, Logfire-managed agent
configuration (`AgentControl`) and instructions (`ManagedPrompt`), agent-written capabilities (`CapabilityCreation`), loading harness
capabilities from YAML/JSON specs, serving an agent to editors over ACP, and running one as a GitHub
Agentic Workflow.

## Choose

| I want to ... | Use |
|---|---|
| Let another model choose the main agent's model from a named menu | `ModelRouter` |
| Resume, continue, or fork a run from saved history; audit tool side effects after a crash | `StepPersistence` |
| Store a whole `Conversation` between runs, each message once, in SQLite, Postgres, or MongoDB | `pydantic_ai_harness.conversation_store`: `SqliteConversationStore`, `PostgresConversationStore`, `MongoConversationStore` (see [Conversation stores](#conversation-stores)) |
| Survive worker crashes with automatic replay (Temporal, DBOS, Prefect) | `TemporalDurability`, `DBOSDurability`, `PrefectDurability`; most harness capabilities work inside them |
| Checkpoint every model/tool step on AWS Lambda durable functions | `AWSLambdaDurability` |
| Checkpoint every model/tool step in Postgres with Absurd | `AbsurdDurability` |
| Checkpoint every model/tool step in Postgres with pgtask | `PGTaskDurability` |
| Run agent operations as activities in native Azure Durable Task orchestrators | `AzureDurableTaskDurability` and `run_durable` (`pydantic_ai_harness.azure_durable_task`, `[azure-durable-task]`) |
| Use or evaluate Render Workflows for background agents with separate model/tool retries, timeouts, and compute | [`RenderWorkflows`](#renderworkflows); retrying the entry task run restarts the agent |
| Edit an agent's instructions, model, settings, and tool descriptions from Logfire | `AgentControl` |
| Edit, version, and roll out the system prompt from Logfire without redeploying | `ManagedPrompt` |
| Let the agent write new capabilities that load on the next run | `CapabilityCreation` |
| Define the agent in YAML/JSON with harness capabilities | `Agent.from_file(..., custom_capability_types=[...])` |
| Use the agent inside Zed or another ACP editor | `pydantic_ai_harness.experimental.acp` |
| Run the agent headless on GitHub issues/PRs/schedules | the gh-aw `pydantic-ai` engine |

A model error's `retry_after` (a provider's `Retry-After`) is waited durably before the engine's next attempt at
the model request: on AWS Lambda as the step retry's timed suspension, on Azure Durable Task as a durable timer
within the model `RetryPolicy`, on Absurd and pgtask as a recorded failed attempt and a `sleep_for` that suspends
the task, at most as many times per model request as the task has attempts left. Render Workflows can't, so its
task `Retry` applies. Set `model_settings={'max_retries': 0}` so the provider SDK doesn't also retry inside the
durable unit.

Every harness engine refuses a realtime session, and `answer_webrtc_offer()`, `create_client_secret()` and
`hang_up()`, with a `UserError` in its handler, task, orchestration or workflow code: a live provider connection
can't be replayed. Inside a step, activity or task that Pydantic AI runs, such as a tool call's, they run as
usual (a retry re-runs the whole call); one you create yourself in that code is still refused. Outside that code
the session runs but isn't durable; open it in the call-handling process and start durable work from its tools. See https://pydantic.dev/docs/ai/realtime/deployment/#durable-execution.

## ModelRouter

`ModelRouter` asks a Pydantic AI model to choose from named `ModelChoice` entries, then uses the
selected model for the main agent request. The default `'once'` mode pays for one routing request per
run; `mode='per_step'` routes again before each logical model request.

```python {test="skip"}
from pydantic_ai import Agent

from pydantic_ai_harness import ModelChoice, ModelRouter

agent = Agent(
    capabilities=[
        ModelRouter(
            choices={
                'fast': ModelChoice('openai:gpt-5.6-luna', 'Routine lookups and extraction.'),
                'capable': ModelChoice('openai:gpt-5.6-sol', 'Complex or high-stakes work.'),
            },
            router_model='openai:gpt-5.6-luna',
            default='capable',
        )
    ]
)
```

The router receives the parent run's message history, including files, and its request counts toward
the same usage limits. Keep it in the same trust boundary as the selectable models: model selection
runs before input guardrails and request wrappers. Router failures and picks below
`probability_threshold` use `default`; configuration errors and request-time `UserError`s propagate.
Under core durable execution the routing call is durable, and every selectable model must also be
registered in the durability capability's `models=` mapping. `ModelRouter` is Python-only and cannot
be loaded from an agent spec.

### ModelChoice

Each `ModelChoice(model, description)` pairs a model name or configured `Model` instance with the
criteria the router should use for that option. Choice keys and descriptions must be non-empty, and
the configured `default` must name one of the keys.

## AzureDurableTaskDurability

Attach `AzureDurableTaskDurability()` to a named agent. Retrieve the bound copy with
`AzureDurableTaskDurability.from_agent(agent)` and enter its `register(worker)` context
before starting the native SDK worker; exit after the worker stops and drains.
Register your own orchestrator and call
`yield from run_durable(ctx, lambda: agent.run(prompt))`. Start, inspect and signal runs
through the SDK client. Dependencies must be JSON-serializable and are reconstructed
using `deps_type`.

Handle `DeferredToolRequests` in your orchestrator: wait for an external event and resume
with full message history, cumulative usage and `DeferredToolResults`. Publish a fresh event
name per pause in the custom status, and send decisions to the event the reviewer saw, keyed by tool-call ID.
Orchestrator-side code must be deterministic and I/O-free. Tool effects must be idempotent.
Set native retry policies with `model_options`, `tool_options`, `event_options` and `capability_options`.
`resolve_tool_options` returns a native policy, `None` to keep `tool_options`, or `False`
to run a function tool inline. Function tools can also opt out with
`metadata={'azure_durable_task': False}`, or async ones with the engine-neutral
`durable=False`. Inline tools must be deterministic and I/O-free.
See [Azure Durable Task](https://pydantic.dev/docs/ai/harness/azure-durable-task/).

## StepPersistence

Records an append-only event log, full-history snapshots at settled tool-cycle boundaries, and a ledger
of tool calls (`started`/`completed`/`failed`). It stores message history only: it does not restore
capability state, graph-node state, or in-flight streams, and it does not replay anything by itself.
You continue a run by passing a snapshot's messages to `Agent.run(message_history=...)`.

It is not the recommended session store: to store conversations, use core's `ConversationStore`
(`pydantic_ai.conversation_store`), which also keeps usage and deferred tool requests. To move sessions
already stored with `StepPersistence`, save each `SqliteSessionStore` head, or else each session
ID's newest `complete` snapshot, as a `Conversation`, skipping conversations the store already has.
Settle a session whose newest run ends on unanswered tool calls (a pending approval or deferred result)
first: its last `complete` snapshot leaves that turn out (see "Moving sessions to a `ConversationStore`"
on the Step Persistence page).

```python
import asyncio

from pydantic_ai import Agent

from pydantic_ai_harness import StepPersistence
from pydantic_ai_harness.step_persistence import InMemoryStepStore, continue_run

store = InMemoryStepStore()
agent = Agent(
    'test', capabilities=[StepPersistence(store=store, agent_name='librarian')]
)


async def main():
    await agent.run('Find the bug', conversation_id='conv-1')
    run_id = (await store.list_runs(conversation_id='conv-1'))[-1].run_id
    history = await continue_run(store, run_id=run_id)
    await agent.run('Now fix it', message_history=history, conversation_id='conv-1')
    runs = await store.list_runs(conversation_id='conv-1')
    print(len(runs), runs[-1].agent_name)
    #> 2 librarian


asyncio.run(main())
```

Key parameters: `store` (default `InMemoryStepStore()`), `agent_name` (prefix for the derived run id),
`run_id` (explicit, single-use), `parent_run_id` (auto-filled when a tool of one persisted agent runs
another in-process), `metadata: dict[str, str]`, and `capture_frontier=False` (also checkpoint the initial
prompt, any later request whose history changed after the preceding `CallToolsNode` save, and the model's
response before tool execution). Regardless of `capture_frontier`, a snapshot whose state and messages
match the last save is skipped (neither re-saved nor re-announced via `SnapshotSavedEvent`).

Stores, all in `pydantic_ai_harness.step_persistence`, all async, all accepting
`max_snapshots_per_run=None` (unbounded by default):

- `InMemoryStepStore()`: process-local; tests.
- `FileStepStore(directory)`: `<directory>/<run_id>/` with JSON/JSONL files.
- `SqliteStepStore(database='runs.db')`, or `connection=` a `sqlite3.Connection` opened with
  `check_same_thread=False`. Stores each message once rather than repeating the history in every
  snapshot, and deletes stored messages along with the last snapshot that references them.
- `MongoStepStore(client=AsyncMongoClient | db_url=..., database=...)`: needs `uv add
  "pydantic-ai-harness[mongodb]"`. Exactly one of `client`/`db_url`, and `database` is required. With
  `db_url` the store owns the client, so call `await store.aclose()`. It creates indexes on its first
  write, so the user needs index-creation privileges.
- `PostgresStepStore(pool, *, table='step_persistence')`: `pool` is your own `asyncpg` pool (the
  driver-neutral `PostgresPool` protocol); no harness extra, and you own the pool lifecycle. `table`
  is a prefix of at most 40 characters. It creates its tables on first use unless they all exist, so only that
  first call needs `CREATE` on the schema.

File, SQLite, Mongo, and Postgres stores move `BinaryContent` and any text part of 64 KiB or more to a
`MediaStore` (disk, same DB, same Mongo client, or same pool by default). Pass `media_store=None` to keep them
inline, or `media_store=S3MediaStore(...)` from `pydantic_ai_harness.media`.

Reading back:

- `continue_run(store, run_id=...)` / `fork_run(...)` return `list[ModelMessage]` from the latest
  `complete` snapshot, and raise `LookupError` if there is none. `fork_run` returns the same data; start
  it under a new conversation.
- `include_interrupted=True` also considers snapshots taken mid-tool-cycle. Check
  `await store.list_unresolved_tool_effects(run_id=...)` first: a `started` effect with no terminal
  record may or may not have happened.
- `store.list_runs(parent_run_id=..., conversation_id=...)` is sorted oldest first. `list_events`,
  `latest_snapshot`, and `recovery.inspect_recovery(store=..., run_id=...)` inspect a run.
- In a tool that writes external state, call
  `await annotate_tool_effect(store, ctx, idempotency_key=..., effect_summary=...)` so an orchestrator
  can tell whether a replay is safe.

What exists after a crash: each finished tool cycle saves a `complete` snapshot that already includes
the tool returns, so a crash after it resumes from there. If a tool raises and fails the run,
`on_run_error` also saves an `interrupted` snapshot with the open tool calls. A process kill mid-cycle
runs no hook, so only the last `complete` snapshot exists, plus an `interrupted` one if
`capture_frontier=True`. The default read skips `interrupted` snapshots.

```python {test="skip" lint="skip"}
async def resume(run_id: str):
    unresolved = await store.list_unresolved_tool_effects(run_id=run_id)
    for effect in unresolved:  # status 'started': may or may not have happened
        print(effect.tool_name, effect.tool_call_id, effect.idempotency_key)
    # Take the interrupted point only when no call is in doubt: resuming from it
    # re-runs its open calls or closes them out with synthesized returns.
    history = await continue_run(store, run_id=run_id, include_interrupted=not unresolved)
    return await agent.run('Continue.', message_history=history)
```

Gotchas:

- Shapes a test sees: when a streamed model request fails, the saved history (default read included)
  ends with an empty or partial-text `ModelResponse`. With `Planning`, each plan tool's `ToolReturnPart`
  ends with the plan in a `<plan_reminder>` tag and carries
  `metadata={'origin': 'pydantic-ai-harness.planning.plan_reminder.v1', 'plan': ...}`; a `PlanReminderPart`
  (from `pydantic_ai_harness.planning`) records the plan only when the latest plan isn't visible (after
  compaction, say).
  Assert on the parts you need, not exact message shapes.
- `run_id` is per `Agent.run`. Reusing one instance with the same explicit `run_id` raises `ValueError`.
  Group turns with `conversation_id=` on `Agent.run`.
- A derived `run_id` longer than 200 characters raises `ValueError`, so keep `agent_name` short.
  `FileStepStore` only accepts ids matching `[A-Za-z0-9_.-]{1,200}`.
- Events are never pruned. Snapshots are pruned only with `max_snapshots_per_run`, and pruning never
  deletes media blobs. `PostgresStepStore` and `MongoStepStore` store each message once too, but keep
  stored messages when the snapshots referencing them are pruned.
- Put `StepPersistence` before capabilities whose `after_run` rewrites history. After-hooks run in
  reverse order.
- The default `id` is `'step_persistence'`, and store writes are durable operations, so it works
  alongside a durability capability. Pass `id=` only for a second instance.
- Spec form: `{'StepPersistence': {'backend': 'memory' | 'file' | 'sqlite', 'directory': ..., 'database':
  ..., 'max_snapshots_per_run': ...}}`, plus the capability's own fields (`agent_name`, `run_id`,
  `capture_frontier`, `defer_loading`, ...). Any other `backend`, or a `directory`/`database` the backend
  doesn't use, raises `ValueError`. Mongo is Python-only.

## Conversation stores

`pydantic_ai_harness.conversation_store` stores whole conversations between runs, not run checkpoints. Each
store takes the same connection arguments as the matching step store and can share its database.

| Store | Connection |
| --- | --- |
| `SqliteConversationStore` | `database=` path or `connection=` |
| `PostgresConversationStore` | asyncpg-compatible `pool`, or `connection=` |
| `MongoConversationStore` | `client=` or `db_url=`, plus `database=`; needs `[mongodb]` |

- They implement core's `pydantic_ai.conversation_store.ConversationStore`. Use them to keep a conversation between runs:
  `conversation = await store.load(id) or Conversation(conversation_id=id)`, run with
  `conversation=conversation`, then `await store.save(result.conversation)`.
- `save` raises `ConversationConflict` when the conversation was saved by someone else since it was loaded
  (it checks `Conversation.revision`, which `load` sets and a run carries through). Load it again, and run the
  turn again only if repeating its tool calls is safe.
  `save` advances that revision on the conversation it's given, so keep that object to save again.
- With `connection=` (a caller-owned `sqlite3.Connection` or asyncpg-compatible connection), every call joins the
  transaction open on it, so a save commits or rolls back with the application's own writes. A save runs in a
  savepoint: a `ConversationConflict` leaves the transaction usable. Postgres holds a history's lock until that
  transaction ends, so keep it short, and after a rollback load the conversation again before saving it.
- `list_conversations(scope=..., limit=...)` lists the most recently saved first.
- `fork(conversation_id, at=...)` starts a new conversation sharing the kept history. `delete` also removes
  the entries no other conversation's history or branches use on SQLite and Postgres; MongoDB keeps them.
- The browser-oriented store Pax uses is `step_persistence.conversations.SqliteSessionStore`, formerly
  `SqliteConversationStore` there.

## TemporalDurability, DBOSDurability and PrefectDurability

Import them from `pydantic_ai_harness.temporal`, `pydantic_ai_harness.dbos` and `pydantic_ai_harness.prefect`
(extras `[temporal]`, `[dbos]` and `[prefect]`). These modules re-export `pydantic_ai.durable_exec.<engine>`,
where the code lives until Pydantic AI v3. Both paths give the same objects and the same recorded workflow,
activity, step and task names, so existing `pydantic_ai.durable_exec.*` imports keep working until v3. The
deprecated `TemporalAgent`, `DBOSAgent`, `PrefectAgent`, `PrefectFunctionToolset` and `PrefectMCPToolset` are
only on the core path. See the [Temporal](https://pydantic.dev/docs/ai/capabilities/durable_execution/temporal/),
[DBOS](https://pydantic.dev/docs/ai/capabilities/durable_execution/dbos/) and
[Prefect](https://pydantic.dev/docs/ai/capabilities/durable_execution/prefect/) docs.

## Harness capabilities under core durable execution

Most harness capabilities run under `TemporalDurability`, `DBOSDurability`, and `PrefectDurability`,
whose code is in core until v3, but support is per capability:

- `Agent(...)` with `TemporalDurability` raises `UserError` ("Toolsets that are 'leaves' ... need to
  have a unique id") for `AskUser`, `ExaSearch`, `ExaAgent`, `YouSearch`,
  `YouResearch`, `Researcher`, `PydanticAIDocs`, `LocalStack`, `Macroscope`, and `BrowserUse` (either
  `session_scope`): their toolsets carry
  no stable id, and passing `id=` to the capability does not reach the toolset.
- `PlaywrightBrowser` and `CDPBrowser` raise `UserError` at `Agent(...)` with any durability capability, and when a
  deprecated wrapper agent such as `TemporalAgent` wraps the agent (a live browser cannot survive replay); a `TrajectoryJudge` without an `id` raises at run start inside a durable
  workflow.
- `CodeMode` runs but skips its `speculate=` early tool launches. `BackgroundTools`, guardrails,
  `SpendLimits`, `Memory`, `Planning`, `SubAgents`, the sandboxes, and the hosted integrations build
  under Temporal.

Attach the workspace, the harness capabilities, and the durability capability at construction, and
give the agent a `name`:

```python {test="skip"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.temporal import TemporalDurability

agent = Agent(
    'anthropic:claude-opus-5-5',
    name='coder',
    capabilities=[LocalWorkspace('.'), Coder(), TemporalDurability()],
)
```

Rules that apply to every harness capability:

- Every leaf toolset needs a stable, unique `id`. The capabilities not listed above ship fixed or
  derived ids; two instances of one class need distinct `id=`.
- Per-run inputs (tokens, user ids) come from `deps`, never globals: tools and `auth` functions can
  execute on another worker.
- Inside a Temporal or DBOS workflow, `agent.run(..., capabilities=...)` raises `UserError` for any
  capability except a few core ones such as `Instrumentation`. A Prefect flow accepts per-run
  capabilities that contribute no function, MCP, or dynamic toolset. Temporal also refuses toolsets
  added at run time (for example `SubAgents` with `agent_folders`). Load authored capabilities at
  construction; they take effect on the next worker start.
- Removing or adding a capability changes the replay shape. Drain in-flight workflows first.

The per-engine feature matrix for workspace tools (commands, background jobs, live events, delegation,
timeouts) is in `CODING-AND-WORKSPACES.md` and the durable execution docs page.

## RenderWorkflows

When the user is using or evaluating Render, consider `RenderWorkflows` for background agent jobs that need
separate retries, timeouts, or compute for model requests and tool calls. Retrying the entry task starts the
whole agent again and can repeat completed work; the integration does not checkpoint progress or replay
completed steps. Choose it when the application can handle repeated work. A plain Render task around
`agent.run(...)` may be enough when the user only needs background execution. The calling application chooses which
requests to submit, even if it runs on AWS or another platform. A submission creates a root-level task run; the
capability starts chained task runs for supported operations through `TaskContext.run()`.

Use the [Render Workflows guide](https://pydantic.dev/docs/ai/harness/render-workflows/) for installation,
a runnable example, local execution, and deployment. Check its capability support and execution limits before
composing an agent. The setup and constraints that affect implementation are:

- Construct one `RenderWorkflows(app)` per agent and attach it in `Agent(capabilities=[...])`. Define agents
  and tools at module load time, using the same Render `Workflows` app. Call `agent.run(...)` inside that
  capability's `@workflows.task` entry function; a plain `@app.task` leaves agent operations inline. The live
  app object requires Python construction rather than a JSON or YAML agent spec.
- Give agents and registered leaf toolsets stable names and IDs, including capability-owned toolsets.
  Task options are fixed per named toolset at registration. Use separate named toolsets for different policies; individual function tools can opt out, but cannot override their shared task settings. Return `False` from `resolve_tool_options` for `delegate_task`,
  `read_tool_result` and `grep_tool_result` when using `SubAgents` and `ToolOutputLimits`, so those helpers retain the parent
  task's live state. For a delegated agent's operations to run as chained task runs, attach its own
  `RenderWorkflows` instance using the same app. A chained task run retry can repeat that operation's side effects, so make external writes safe
  to repeat.
- Inputs and results crossing a task boundary must be JSON encodable, including `deps`. Workers need
  access to their own model credentials and external resources. Keep large artifacts in shared storage
  and pass references that another worker can read; process-local files and live clients are not shared.
  Model streaming and forwarded capability events are buffered at task boundaries. Tools that need an
  immediate capability-event decision must run inline.
- Generated operations are Render task definitions. Callers with Render API access to submit task runs can invoke them
  directly, bypassing checks that exist only in the entry task. Keep Render credentials on the server
  and authorize application users before submitting validated inputs. Treat Workflow API callers as
  trusted, and account for Render's task-data retention when deciding what to send in task payloads.

## AWSLambdaDurability

Checkpoints every model request, function tool call, MCP call, and dynamic-toolset resolution as an
AWS Lambda durable step. A resumed invocation replays completed steps from the log.

```bash
uv add "pydantic-ai-harness[aws-lambda]" "pydantic-ai-slim[bedrock]"   # Python 3.11+
```

```python {test="skip"}
from typing import Any

from aws_durable_execution_sdk_python import DurableContext, durable_execution
from pydantic_ai import Agent

from pydantic_ai_harness.aws_lambda import AWSLambdaDurability, durable_agent_handler

agent = Agent(
    'bedrock:us.amazon.nova-pro-v1:0',
    name='support',
    capabilities=[AWSLambdaDurability()],
)


@durable_execution
@durable_agent_handler
async def handler(event: dict[str, Any], context: DurableContext) -> str:
    result = await agent.run(str(event['prompt']))
    return result.output
```

Parameters: `AWSLambdaDurability(*, models=None, event_stream_handler=None, name=None, step_config=None)`.
`models` maps ids to extra models for `agent.run(model='<id>')`. `step_config` sets the base
`retry_strategy`/`step_semantics`/`serdes` for all steps. Per-tool `metadata={'aws_lambda': {...}}`
overrides it key by key, and `metadata={'aws_lambda': False}` opts a function tool out (MCP tools cannot
opt out). The engine-neutral `durable=False` opts an async function tool out on every
engine; an engine's own key on the same tool wins.

Approvals: add core `HandleDeferredToolCalls(ask, timeout=timedelta(...))` (`pydantic_ai.capabilities`), whose `ask` takes a resume token,
next to `AWSLambdaDurability()` instead of ending the run with `DeferredToolRequests` output and starting
a second run. A call that needs approval, an answer or external execution creates a Lambda callback and
runs `ask(ctx, requests, callback_id)` once in a step (`{name}__external_event.deferred_tool_calls.ask`).
If `ask` returns `DeferredToolResults`, the step records it and the run continues (the callback is left
open, unused); if it returns `None`, the execution suspends. `AskUser` questions use the same mechanism
(`{name}__external_event.ask_user_question`). The approver sends the
JSON form of `DeferredToolResults` (`{"approvals": {"<tool_call_id>": true}}`, or
`{"kind": "tool-denied", "message": ...}` / `{"kind": "tool-approved", "override_args": {...}}`) with
`aws lambda send-durable-execution-callback-success --callback-id ... --cli-binary-format
raw-in-base64-out --result '<json>'` (boto3 `send_durable_execution_callback_success`). On replay the
model is not called again and `ask` does not rerun. A timeout or `send-durable-execution-callback-failure`
denies every pending approval and fails every pending external call with a message, and the run
continues; an invalid decision or a stale tool call ID raises `UserError`. Other deferred-call handlers
(a token-less `HandleDeferredToolCalls`, `ApprovalReviewer`, `AskUser`) run first. An `ask` that returns `None` only
delivers the question; the answer comes from your approval endpoint. Outside a durable handler (local development) the same agent
waits in process and `pydantic_ai.external_events.resolve_external_event(token, decision)` resolves it;
from inside a checkpointed tool, the wait raises `UserError`.

Gotchas:

- A run is durable only inside `durable_agent_handler` or `run_durable(lambda: agent.run(...),
  context=context)`. `agent.run_sync(...)` or your own `asyncio.run` runs normally but checkpoints
  nothing, and raises no error to say so.
- `@durable_execution` must be the outermost decorator. The reverse order raises `UserError`.
  `run_durable` cannot be called from inside a running event loop.
- The agent needs a `name` (or `name=`), and every toolset needs a unique `id`. Both are checked at
  `Agent(...)`.
- Steps are at-least-once, and the SDK retries six times by default. For a tool that must not repeat,
  set both `StepSemantics.AT_MOST_ONCE_PER_RETRY` and `retry_strategy=RetryPresets.none()`. Step
  retries stack with Pydantic AI and provider-client retries, so disable one side.
- Tool calls run sequentially inside a durable handler. Nested durable runs are rejected.
- Await agent runs one after another in a handler, never concurrently with `asyncio.gather` or tasks:
  replay matches checkpoints by position, so concurrent runs can be served each other's results.
- Changing the number or order of steps (tools, MCP servers, `aws_lambda: False` opt-outs,
  `event_stream_handler`) breaks in-flight executions, and so does renaming the agent, a toolset `id`,
  a tool, or the id a non-default model runs under (a `models=` key or the `model=` passed to
  `agent.run`), which is part of that model's step names. SDK 2.0+ fails those executions with
  `NonDeterministicExecutionError`; SDK 1.x does not detect a mismatch. Deploy a new published
  version.
- Checkpoints hold model responses, tool results, and step error messages for the retention period.
- `ctx.enqueue()` from a tool is carried by its step's checkpoint; inside other durable steps (such as an
  `event_stream_handler`) it raises. Do not detach work with `asyncio.create_task()`.
- Budget: 30,000 operations and 100 MB of checkpointed state. Return references, not blobs.

## AbsurdDurability

Checkpoints every model request, function tool call, and MCP call as a step of an
[Absurd](https://github.com/earendil-works/absurd) task, stored in Postgres. When a worker dies, the
task re-runs from the top and completed steps return their stored results.

```bash
uv add "pydantic-ai-harness[absurd]" "pydantic-ai-slim[openai]"
```

```python {test="skip"}
from absurd_sdk import AsyncAbsurd, AsyncTaskContext, JsonValue
from pydantic_ai import Agent

from pydantic_ai_harness.absurd import AbsurdDurability

absurd = AsyncAbsurd('postgresql://localhost/absurd', queue_name='agents')
agent = Agent('openai:gpt-6.1-sol', name='analyst', capabilities=[AbsurdDurability()])


@absurd.register_task(name='analyse')
async def analyse(params: JsonValue, ctx: AsyncTaskContext) -> JsonValue:
    assert isinstance(params, dict)
    result = await agent.run(params['prompt'])
    return {'output': result.output}
```

Parameters: `AbsurdDurability(*, models=None, event_stream_handler=None, name=None,
parallel_execution_mode='sequential')`. `models` maps ids to extra models for `agent.run(model='<id>')`.
`parallel_execution_mode` also accepts `'parallel_ordered_events'`, but not `'parallel'`.

Gotchas:

- A run is durable only inside an async Absurd task handler; a synchronous `TaskContext` raises
  `UserError`.
- The agent needs a `name` (or `name=`), and every function, MCP, or dynamic toolset needs a unique
  `id`. Both are part of every step name, so renaming either makes in-flight tasks re-run those steps.
- Tool return values are stored as JSON. A tool call that ends in `ModelRetry`, `ToolFailed`,
  `CallDeferred`, or `ApprovalRequired` is checkpointed too, so a replay serves that outcome. Only a
  call whose `ToolReturn.content` holds items that aren't `UserContent`, and tools from a
  `DynamicToolset`, are not checkpointed and re-run.
- Function, MCP, or dynamic toolsets passed with `run(toolsets=...)` inside a task raise `UserError`;
  `ExternalToolset` is fine.
- A replayed tool call with other arguments than its recorded step (code changed, or a Code Mode snippet
  took another branch) raises `ReplayDivergenceError` instead of serving the other call's result. Only the
  arguments as sent are compared, so adding an optional parameter doesn't fail in-flight tasks.
- Keep tool side effects idempotent: a crash after a tool runs but before its step is saved re-runs it.

## PGTaskDurability

Checkpoints every model request, tool call, and MCP call as a step of a
[pgtask](https://github.com/Kludex/pgtask) task, stored in Postgres. When a worker dies, the task re-runs
from the top and completed steps return their stored results.

```bash
uv add "pydantic-ai-harness[pgtask]" "pydantic-ai-slim[openai]"
```

```python {test="skip"}
from pgtask import Task, TaskRegistry
from pydantic_ai import Agent

from pydantic_ai_harness.pgtask import PGTaskDurability

tasks = TaskRegistry(queue_name='agents')
agent = Agent('openai:gpt-6.1-sol', name='analyst', capabilities=[PGTaskDurability()])


@tasks.task('analyse')
async def analyse(task: Task, payload: dict[str, str]) -> dict[str, str]:
    result = await agent.run(payload['prompt'])
    return {'output': result.output}
```

Parameters: `PGTaskDurability(*, models=None, event_stream_handler=None, name=None,
parallel_execution_mode='sequential')`, the same as `AbsurdDurability`.

Gotchas:

- Run `await Client.connect(url)` then `await client.migrate()` once per database before the first task.
- The agent needs a `name` (or `name=`), and every function, MCP, or dynamic toolset needs a unique
  `id`. Both are part of every step name, so renaming either makes in-flight tasks re-run those steps.
- Tool results are stored as JSON, `ModelRetry` and `ToolFailed` included; `DynamicToolset` calls are checkpointed too.
  A checkpoint that no longer decodes raises `CheckpointDecodeError` instead of re-running the tool.
- A replayed tool call with other arguments than its recorded step (code changed, or a Code Mode snippet
  took another branch) raises `ReplayDivergenceError` instead of serving the other call's result. Only the
  arguments as sent are compared, so adding an optional parameter doesn't fail in-flight tasks.
- Function, MCP, or dynamic toolsets passed with `run(toolsets=...)` inside a task raise `UserError`;
  `ExternalToolset` is fine.
- Keep tool side effects idempotent: a crash after a tool runs but before its step is saved re-runs it.

## AgentControl

Resolves one Logfire-managed agent configuration per run. Published sections patch the agent's
instructions, model, model settings, and model-facing tool names and descriptions; omitted sections
keep their code-defined values.

```bash
uv add "pydantic-ai-harness[logfire]"
```

```python {test="skip"}
from pydantic_ai import Agent

from pydantic_ai_harness import AgentControl

agent = Agent(
    'anthropic:claude-fable-5-2',
    name='checkout_assistant',
    instructions='You are a concise checkout assistant.',
    capabilities=[AgentControl(label='production')],
)
```

The agent needs an explicit `name`, unless `AgentControl(name=...)` names the backing variable
directly. Pin `label='production'` for a stable rollout. `on_unmatched='warn'` reports published
instruction blocks, tool overrides, or settings this deployment could not apply; use `'error'` to
stop instead or `'ignore'` to suppress the report. `targeting_key`, `attributes`, and
`logfire_instance` have the same meaning as on other Logfire managed variables.

A published model runs on the deployment's provider credentials, so `allowed_models` lists the names
it may select: exact model names, or `'<provider>:*'` (which never matches a name containing `://`).
Without it, only a model with the code model's provider prefix and no `://` is accepted, and a
model-less `Agent(None, ...)` accepts none. A refused model is never built: the run keeps the code
model, logs a warning to Logfire, and reports the refusal under `on_unmatched`.

Instructions are addressed by block id. Static agent text is `agent`; named parts append their name
(`agent:refunds`); toolset and capability blocks use `toolset:<id>` and `capability:<id>`. Dynamic
instruction functions are reported without their rendered text and cannot be edited. A tool override
changes only what the model sees and calls; the implementation and parameter structure remain in
code. A renamed tool keeps its code-side name everywhere but the request sent to the model, so
`ctx.tool_name`, name-keyed policies and hooks, streamed events, and stored history still match it. The
code baseline reported to Logfire quotes instruction text and tool descriptions; pass
`baseline='structure'` to report only block ids and tool names, or `baseline='off'` to report none. A traced run with
`include_content=False` reports a `'text'` baseline as `'structure'`. The resolved configuration is fixed for the run and falls back to the code-defined agent when
Logfire is unavailable or no value is published.

## ManagedPrompt

Resolves a Logfire-managed prompt once per run and uses it as the agent's instructions, with the label
and version attached as baggage to every span of the run. Prefer `AgentControl` for new agents; this
capability remains for existing prompt variables. Moving one over changes the variable (`agent__<name>`),
moves the default prompt into `Agent(instructions=...)`, and needs an explicit agent `name`.

```bash
uv add "pydantic-ai-harness[logfire]"
```

```python
from pydantic_ai import Agent
from pydantic_ai.messages import ModelRequest
from pydantic_ai.models.test import TestModel

from pydantic_ai_harness import ManagedPrompt

agent = Agent(
    TestModel(),
    capabilities=[
        ManagedPrompt('support_agent', default='You are support.', label='production')
    ],
)
request = agent.run_sync('hi').all_messages()[0]
assert isinstance(request, ModelRequest)
print(request.instructions)
#> You are support.
```

Parameters: `name` (positional; declared as the variable `prompt__<name>`, with hyphens turned into
underscores; ASCII letters, digits, hyphens, and underscores only), or a prebuilt
`logfire.variables.Variable` (not a `TemplateVariable`); `default` (required with a name); `label`;
`targeting_key` and `attributes` (static or `ctx -> value`); `render_template=False` (Handlebars against
`deps`); `logfire_instance`. Call `logfire.configure()` in your app to
get remote values. Until then, and whenever no remote value is published, `default` is used.

Gotchas: pin `label='production'` to keep the provider prompt cache warm, because rollouts across
labels split it; a pinned label that doesn't exist falls back to the rollout. A label change mid-run
applies from the next run; in a conversation continued from `message_history`, a new version is
appended as a change instead of rewriting the cached prefix. The `id` is derived from the name
(`managed-prompt-support_agent`), so two of one name on an agent raise `UserError`. With
`render_template=True`, anyone who can edit the prompt in Logfire can place any `deps` field in the
system prompt, and a remote prompt that isn't a valid template falls back to `default` with a
`RuntimeWarning` and a Logfire warning log. Logfire's `Resolve variable` span records the prompt text
even with `include_content=False`. The capability orders itself outermost, wrapping `Instrumentation`.
`ManagedPrompt.resolved` exposes the current run's `ResolvedVariable`, and is `None` outside a run.

## CapabilityCreation

Gives the model `author_capability(name, code)`, `list_authored_capabilities()`, and
`disable_authored_capability(name)`. Authored code is written to `<directory>/<name>.py`, imported,
and validated (exactly one `AbstractCapability` subclass that constructs with no arguments). It becomes
active on the **next** run, and only if you pass it in:

```python {test="skip"}
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.workspaces import LocalWorkspaceBackend

from pydantic_ai_harness import CapabilityCreation

workspace = LocalWorkspaceBackend('.')
creation = CapabilityCreation(directory=Path('.authored'))
agent = Agent('anthropic:claude-opus-5-5', capabilities=[creation])



async def main():
    history = None
    for prompt in ['Add a capability that logs tool calls.', 'Now refactor utils.py.']:
        extra = await creation.load_active(workspace)
        result = await agent.run(prompt, message_history=history, capabilities=extra, workspace=workspace)
        history = result.all_messages()
```

Gotchas: a run raises `UserError` unless its workspace is a writable `LocalWorkspace`, because
authored code executes in your process and would bypass a sandbox. A run also raises `UserError` unless
`ctx.workspace.authority_of(directory)` is `'operator'`, so point `directory` at code the operator controls, not
a clone or an upload; a directory outside the working directory needs `path_authority={path: 'operator'}`.
With `defer_loading=True` these checks refuse each authoring tool call instead. `creation.load_active(workspace)`
makes them against `workspace` before loading, and only against it, so pass the same workspace as `agent.run(workspace=...)`
instead of a `LocalWorkspace` capability (for a directory outside the working directory,
`AuthorityWorkspace(Workspace(LocalWorkspaceBackend('.')), authority='operator', path_authority={'/abs/path': 'operator'})`); `creation.store.load_active()` has no workspace and skips them, so only
use it where you would run the model's code yourself. Authored code runs during `author_capability` validation, in the current run.
`load_active()` runs the same checks and skips entries that fail them. Inside a Temporal or DBOS
workflow, `capabilities=` on a run is refused, so authored capabilities cannot be activated there;
a Prefect flow accepts only authored capabilities that contribute no function, MCP, or dynamic
toolset. The authoring tools still work. A failed re-author keeps the current version when its entry has
no recorded error and its file still exists, and saves the rejected code as `<name>.rejected.py`. To have a person approve authored
code before it runs, add `ToolGuardrail(guard=lambda call: GuardrailResult.approve(),
tools=['author_capability'])` with `output_type=[str, DeferredToolRequests]`. `guidance=''` drops the
built-in system-prompt guidance. `CapabilityCreation` is not spec-serializable.

## DynamicOutput

Requires the `dynamic-output` extra (`uv add "pydantic-ai-harness[dynamic-output]"`). Gives the model
`author_output_schema(name, json_schema)`, `list_output_schemas()`, and `deactivate_output_schema(name)`.
Drafts are lint-checked (valid JSON Schema, root `type: 'object'`, no external `$ref`/`$dynamicRef`
or extension keywords), compiled into a Pydantic v2 `BaseModel`, verified against an AST allowlist,
saved to `<directory>/<name>.v<version>.py`, indexed in `manifest.json`, and activated immediately in
the same run when the agent carries `dynamic_output.placeholder_output_type()` (`ToolOutput[BaseModel]`):

```python {test="skip"}
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_harness import DynamicOutput

dynamic_output = DynamicOutput(directory=Path('.output_models'))
agent = Agent(
    'anthropic:claude-sonnet-5-5',
    capabilities=[LocalWorkspace('.'), dynamic_output],
    output_type=[str, dynamic_output.placeholder_output_type()],
)
```

Gotchas: layers on tool output mode only via `dynamic_output.placeholder_output_type()` (`NativeOutput` and
`PromptedOutput` have no output tools). Only that instance's placeholder slot is hidden while inactive or
rewritten to the active model's `snake_case` schema; other output types stay untouched, runs are isolated from
each other so concurrent runs over one directory do not overwrite each other's in-flight output slot, validation
errors surface as normal output retries, and other capabilities' output hooks still run. Re-authoring under the
same name creates `v2`, `v3`, ... without overwriting prior files; hand-edits on disk are picked up on the next
load. Trust boundary matches `CapabilityCreation`: runs, authoring tools, output validation, and
`await dynamic_output.active_output_type(workspace)` require a writable `LocalWorkspace` giving `directory` and
each selected `.py` module (and its symlink target) `'operator'` authority (loading via
`active_output_type(workspace)` needs no extra deps; `path_authority` does not restrict `FileSystem`/`Shell`
tools). `guidance=''` omits the built-in guidance. Not spec-serializable.

## Harness capabilities in agent specs

Core resolves spec capability names from a closed built-in registry. A harness class loads only when
you pass it in `custom_capability_types`. There is no auto-registration, and no harness-wide list to
pass. The spec name is the class name unless the class overrides `get_serialization_name()`. A name
not in the list raises `ValueError` naming the valid choices.

```python
from pydantic_ai import Agent

from pydantic_ai_harness import Planning, StepPersistence

spec = {
    'model': 'test',
    'capabilities': [
        'Planning',
        {'StepPersistence': {'backend': 'memory', 'agent_name': 'triage'}},
    ],
}
agent = Agent.from_spec(spec, custom_capability_types=[Planning, StepPersistence])
```

`Agent.from_file('agent.yaml', custom_capability_types=[...])` works the same way (install
`pydantic-ai-slim[spec]` for YAML). Capability entries take the forms `Name`, `{Name: positional_arg}`,
or `{Name: {kwargs}}`, and each class's `from_spec` builds the instance. Opted out (they hold callables
or live agents, and raise `ValueError` if listed): `AWSLambdaDurability`, `AbsurdDurability`,
`PGTaskDurability`, `CapabilityCreation`, `DynamicOutput`, `DynamicWorkflow`, `InputGuardrail`, `OutputGuardrail`, `SubAgents`,
`SystemReminders`, `ToolGuardrail`, `TrajectoryJudge`. A spec can set `AskUser`'s
`answerer`, and with it `timeout`, only to `null`, which pauses the run for the host's answer; an
`AskUser` with an answerer callable is passed in code. `DeduplicateFileReads`,
`FallbackCompaction` and `TieredCompaction` have spec names too, but each requires strategies or a
`file_key` callable that JSON cannot express, so the spec schema leaves them out and they are
Python-only. Pass those instances with the
`capabilities=` keyword of `Agent.from_spec`/`Agent.from_file`, which adds them to the spec's list.
Keep secrets out of spec files and let capabilities read their env vars.

`ToolCallJudge` and `ApprovalReviewer` are spec-loadable when the model is a string (or, for `ApprovalReviewer`, omitted) and `tools` is
`'all'`, a name list, or a metadata match. A live model, predicate selector, and the `on_verdict` or
`on_review` callback are code-only.

A spec whose `model` is a provider string (`'openai:gpt-6.1-sol'`) needs that provider's API key when the
agent is built. In tests, pass `defer_model_check=True` and run under `agent.override(model='test')`.

## ACP server (experimental)

Serves any `Agent` over the Agent Client Protocol on stdio with dual-stack ACP v1/v2 negotiation
(`ACPRouter` via `create_acp_router`), so Zed and other ACP clients can drive it with
streamed text, diffs, live terminal streaming (on v2), tool approval, and sessions. It lives under
`pydantic_ai_harness.experimental` and may change or be removed in any release, without deprecation.
Importing it emits `HarnessExperimentalWarning`.

```bash
uv add "pydantic-ai-harness[acp,anthropic]"
```

```python {test="skip"}
from pydantic_ai import Agent
from pydantic_ai.workspaces import LocalWorkspaceBackend

from pydantic_ai_harness.experimental.acp import (
    ACPSession,
    ACPSessionConfig,
    InMemorySessionStore,
    run_acp_stdio_sync,
)
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.shell import Shell

agent = Agent('anthropic:claude-opus-5-5')


def session_config(session: ACPSession) -> ACPSessionConfig[None]:
    return ACPSessionConfig(
        deps=None,
        capabilities=[FileSystem[None](), Shell[None]()],
        workspace=LocalWorkspaceBackend(session.cwd),
    )


if __name__ == '__main__':
    run_acp_stdio_sync(
        agent, session_config=session_config, session_store=InMemorySessionStore()
    )
```

`ACPSessionConfig` requires only `deps` (`None` for no deps); `capabilities`, `toolsets`, and
`workspace` default to `None`, so an agent without file or shell tools needs no workspace.

Gotchas: root tools at `session.cwd` through `session_config`, not a static `FileSystem`. Pass
`v2_session_config` alongside `session_config` when you want the native `ACPv2Session` and
`ACPv2Client` on ACP v2 connections (or build `PydanticAIACPv2Agent` directly for a v2-only server);
otherwise `session_config` is bridged across v2 with `client_capabilities=None` and a stub
`session.client` that raises `RuntimeError` on v1 client RPC calls; a bridged v2 session that calls
`acp_filesystem` or `acp_terminal` is refused. Embedders that depend on v1 client
RPCs (`fs/*`, `terminal/*`, or direct `session.client` calls) can keep v1-only behavior by passing
`PydanticAIACPAgent(...)` directly to `acp.run_agent(...)` instead of `run_acp_stdio`. Tools marked
`requires_approval=True` become client approval prompts.
`acp_filesystem(session)` and `acp_terminal(session)` return editor-backed tools on ACP v1, or `None`
when unsupported (including on a native `ACPv2Session`, since ACP v2 removed client-side `fs/*` and
`terminal/*` RPCs), so
use `acp_filesystem(session) or FileSystem[None]()`. If a client sends MCP servers and there is no
`session_config` to connect them, the session is rejected. Prompt content is text-only unless you pass
`prompt_capabilities`. `models=[...]` exposes a model picker. `session_store` enables `session/load`
on v1 and durable `session/resume` replay across restarts on v2 (persisted sessions with committed
turns stay bound to their protocol version so cross-protocol reopen fails with `invalid_params`;
without a store, v2 `session/resume` still reattaches and replays resident sessions on the same
connection). Use async `run_acp_stdio` inside a running
loop. Silence the warning with `warnings.filterwarnings('ignore', category=HarnessExperimentalWarning)`
(importing `pydantic_ai_harness.experimental` itself does not warn).

For a ready-made coding agent over ACP, Pax's `pax acp` (or `uvx pydantic-ai-pax acp`) serves Pax over
dual-stack ACP v1/v2 with each session rooted at the folder the client opens. User plugins load by
default (`--stock` opts out to the stock agent alone); file writes, shell commands, and IPython cells
go to the client for approval, while other plugin tools run without a prompt.

## GitHub Agentic Workflows

The gh-aw `pydantic-ai` engine runs a Pydantic AI agent in GitHub Actions on issues, PRs, or a schedule.
In the workflow `.md`, import `pydantic/pydantic-ai/src/pydantic_ai_harness/gh-aw/pydantic.md@main`,
set `engine: {id: pydantic-ai, model: openai/gpt-6.1-sol}` (`provider/model` is required), and point
`engine.env.PAI_AGENT` at `module:variable` (for example `my_agent:agent`), at
`pydantic_ai_harness.researcher:researcher_agent`, or at a `.yml`/`.json` spec. Omit `PAI_AGENT` to run
`Coder`. Use gh-aw v1.0.1 or newer with AWF v0.29.0 or newer. Run `gh aw compile` and commit the
regenerated `.lock.yml`, including for existing workflows. Upgrading the CLI alone leaves existing
locks unchanged. Omit `evals`, which protected capture rejects. Treat `PAI_AGENT` modules and
caller-supplied `PYTHONPATH` as trusted engine configuration. Point both settings only at code you trust.

For authenticated terminal metadata, set `engine.env.PAI_RESULT_METADATA` to a trusted `MODULE:ATTRIBUTE` dictionary.
Keep its keys as strings and its values JSON-serializable; update the same dictionary during the run.
Read the signed value from verified `agent-session.jsonl` under `session.result.data.metadata`.
OTLP endpoints and credentials stay on the host, so the launcher's direct OTLP export does not run under gh-aw.
See the engine README's observability section.

Gotchas: leave the model off the `Agent`, because the engine's `-m` overrides it. Writes go through safe
outputs (for example the `safeoutputs_add_comment` tool). A step that appends `{"type":"noop","message":"..."}` to
`$GH_AW_SAFE_OUTPUTS` makes the engine exit 0 before starting the agent; gh-aw rejects a `noop`
without `message`. Install extra dependencies with a workflow `steps:` `pip install --user`.
The provider key is a repository secret, never `engine.env`. Threat detection on safe outputs runs on
`copilot` and reads `COPILOT_GITHUB_TOKEN` (or `github.token` under `copilot-requests: write`); without
either, set `safe-outputs.threat-detection.engine` to `codex`, `claude`, or `false`. A spec agent
**cannot** use harness capabilities, because the CLI passes no `custom_capability_types`. Use a Python module for those.

## See also

- https://pydantic.dev/docs/ai/harness/step-persistence/
- https://pydantic.dev/docs/ai/core-concepts/workspace/#durable-execution
- https://pydantic.dev/docs/ai/harness/aws-lambda/
- https://pydantic.dev/docs/ai/harness/absurd/
- https://pydantic.dev/docs/ai/harness/pgtask/
- https://pydantic.dev/docs/ai/harness/managed-prompt/
- https://pydantic.dev/docs/ai/harness/capability-creation/
- https://pydantic.dev/docs/ai/harness/acp/
- https://pydantic.dev/docs/ai/harness/gh-aw/
- https://pydantic.dev/docs/ai/agent-spec/
- https://pydantic.dev/docs/ai/durable_execution/overview/
