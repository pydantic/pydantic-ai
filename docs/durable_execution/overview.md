---
description: "Add durable execution to Pydantic AI agents so runs survive crashes, restarts and API failures, using Temporal, DBOS, Prefect, Restate, Hatchet or another engine."
---

# Durable Execution

Pydantic AI agents run durably, surviving crashes and restarts, on Temporal, DBOS, Prefect, Restate, Hatchet, AWS Lambda, Absurd, pgtask, Azure Durable Task and Apache Airflow.

Use durable execution in production when a run in flight has to survive its process stopping, through a deploy, a crash or a transient API failure, or when a workflow waits hours or days for a person or another system. A durable engine journals the agent's model requests and the tool calls it wraps, and a restarted run replays the completed ones from the journal and retries the one in flight. Which tool calls (function tools, [MCP](../mcp/client.md) servers) an engine wraps for you and how it delivers [streaming](../agent.md#streaming-all-events) differ per engine; each page below says.

!!! note "Durability is not storage"
    A durable engine keeps one run alive when it crashes partway through a step, with retries and journaled model and tool calls. Saving a run, resuming it later and forking it from an earlier step need no engine: [`StepPersistence`](../harness/step-persistence.md) from Pydantic AI Harness snapshots every settled step to a store you choose, the way a checkpointer does, and [Persistence](../persistence.md) lays out the options.

Pydantic AI agents run on ten durable execution engines, plus a [builder](./backends.md) for any other engine. Each page below has a complete example:

| Engine | Install | Make an agent durable with |
|---|---|---|
| [Temporal](../harness/temporal.md) | `pydantic-ai-harness[temporal]` | `TemporalDurability` from `pydantic_ai_harness.temporal` |
| [DBOS](../harness/dbos.md) | `pydantic-ai-harness[dbos]` | `DBOSDurability` from `pydantic_ai_harness.dbos` |
| [Prefect](../harness/prefect.md) | `pydantic-ai-harness[prefect]` | `PrefectDurability` from `pydantic_ai_harness.prefect` |
| [Restate](./restate.md) | `restate_sdk[serde]` | `RestateAgent` from `restate.ext.pydantic` |
| [Hatchet](./hatchet.md) | `pydantic-ai-slim[hatchet]` | `HatchetDurability` from `pydantic_ai.durable_exec.hatchet` |
| [AWS Lambda](../harness/aws-lambda.md) | `pydantic-ai-harness[aws-lambda]` | `AWSLambdaDurability` from `pydantic_ai_harness.aws_lambda` |
| [Absurd](../harness/absurd.md) | `pydantic-ai-harness[absurd]` | `AbsurdDurability` from `pydantic_ai_harness.absurd` |
| [pgtask](../harness/pgtask.md) | `pydantic-ai-harness[pgtask]` | `PGTaskDurability` from `pydantic_ai_harness.pgtask` |
| [Azure Durable Task](../harness/azure-durable-task.md) | `pydantic-ai-harness[azure-durable-task]` | `AzureDurableTaskDurability` from `pydantic_ai_harness.azure_durable_task` |
| [Apache Airflow](./airflow.md) | `apache-airflow-providers-common-ai` | `AgentOperator(..., durable=True)` from `airflow.providers.common.ai.operators.agent` |

[Compatibility](./compatibility.md) shows which capabilities and run features each engine supports, limits or refuses, as each engine's tests check them.

Temporal, DBOS, Prefect, Restate, and AWS Lambda are co-maintained by the Pydantic and vendor teams. Temporal, DBOS, Prefect, AWS Lambda, Absurd, pgtask, and Azure Durable Task ship in [Pydantic AI Harness](../harness/index.md), and Hatchet in Pydantic AI; Restate and Airflow ship in the engine's own package. The Temporal, DBOS and Prefect code lives in `pydantic_ai.durable_exec` until Pydantic AI v3, so imports from `pydantic_ai.durable_exec.temporal`, `.dbos` and `.prefect` keep working until then.

!!! warning "One durable execution engine per agent"
    Each engine journals the model requests and the tool calls it wraps as its own durable units, so attaching a second one, whether to the agent, for a single run, or through an agent spec, raises a [`UserError`][pydantic_ai.exceptions.UserError] before either is bound.

[Batched model requests](../batch.md#durable-execution) are recorded differently on each engine: see that section before batching under durable execution.

Capability authors can also move custom hook work into engine activities, steps, or tasks with [durable capability operations](../capabilities/custom.md#durable-capability-operations).

Some capabilities can't survive replay at all, such as the harness's [`CDPBrowser`](../harness/cdp-browser.md), [`PlaywrightBrowser`](../harness/playwright.md) and [`IPythonCodeMode`](../harness/ipython-code-mode.md). Each says why in its [`durable_unsupported_reason`](../capabilities/custom.md#refusing-durable-execution), and the agent raises a [`UserError`][pydantic_ai.exceptions.UserError] naming the capability and the engine: before anything binds, for a capability the agent is built with, deferred ones included, and likewise when a run or `override(capabilities=...)` adds the durability capability, and when a run starts in the workflow or flow, for a capability the run adds, as a capability function or `DynamicCapability` too. The deprecated wrapper agents, such as `TemporalAgent`, refuse them the same way, when they wrap an agent and when a run starts in their workflow or flow.

[Append-on-change instructions](../agent.md#appending-instruction-changes) derive their baseline and replacements from persisted history. Instruction callbacks still follow the engine's replay rules: use a durable operation for external reads so replay uses the same values and produces the same history shape.

[State functions](../capabilities/custom.md#state) (a capability's `get_state()`, and functions registered with `@agent.state` or `@capability.state`) run in workflow code before each model request, so they re-run on every replay and must be deterministic. Read values from the run's `deps`, or fetch them through a [durable operation](../capabilities/custom.md#durable-capability-operations); a value that reads a clock, uses randomness or does I/O directly records different state on replay.

Third-party runtime authors can use the stable [durable execution backend builder](./backends.md)
to integrate another engine without importing Pydantic AI internals.

Harness workspace capabilities such as `Coder`, `Shell`, and `FileSystem` also run inside a durable agent; the
[workspace guide](../workspace.md#durable-execution) shows how, and what works on each engine.

!!! note "Realtime sessions"
    A [realtime session](../realtime/overview.md) can't run in workflow code: its live provider
    connection can't be recorded or replayed, so the engines in Pydantic AI and Pydantic AI Harness
    refuse it, and its browser-call signaling, with a [`UserError`][pydantic_ai.exceptions.UserError].
    Open the session outside the workflow; see [Realtime deployment: durable execution](../realtime/deployment.md#durable-execution).

## Enqueueing and emitting from a durable unit

When an engine runs a tool call or a capability's [durable operation](../capabilities/custom.md#durable-capability-operations) in a durable unit, the unit's recorded result carries what it enqueued with [`ctx.enqueue()`][pydantic_ai.tools.RunContext.enqueue] and emitted with [`ctx.emit()`][pydantic_ai.tools.RunContext.emit]. Code in the workflow queues those messages when the unit completes, on the first run and again on every replay, so a replayed run sees the same messages as the run that recorded them. Events work the same way, except on a first run where the engine runs the unit in the run's own process (DBOS, Prefect, and the other in-process [harness](../harness/index.md) engines): there, an event is still delivered live while the unit runs, as outside durable execution, and isn't emitted again when the unit completes. A replay, a cache hit, or a unit that runs on another worker, such as a Temporal activity, emits the recorded events when the unit completes. A message a tool enqueues still goes next to that tool's result. A tool that runs in workflow code doesn't need this: for example, a DBOS function tool, or a tool with `durable=False` (see below). Its calls reach the run directly.

This has four consequences:

- An event emitted inside a unit that runs on another worker, such as a Temporal activity, reaches the event stream when the unit completes, not while it runs. It still arrives before the tool's result.
- If the process crashes after a unit delivered an event live but before the engine recorded the unit's result, the engine runs the unit again, so that event can be delivered twice. That's the same at-least-once delivery as before events were recorded.
- Only the attempt that ends the unit counts. If the engine retries a unit, the messages of the attempts before the last are dropped with them, and so are their events when the unit runs on another worker. A unit that fails, such as a tool that raises an error other than a control-flow exception like [`ModelRetry`][pydantic_ai.exceptions.ModelRetry], or a durable operation that raises, still delivers what its last attempt enqueued and emitted before it raised, as outside durable execution: the error carries them back to the workflow, which queues them before it raises the error, so a run that recovers from it, such as with an [`on_tool_execute_error`][pydantic_ai.capabilities.AbstractCapability.on_tool_execute_error] hook, sees them. This works on Temporal, Prefect and DBOS, there with its default serializer, and on the [harness](../harness/index.md)'s Absurd and pgtask, where the step raises in the task handler and a retried task gets them from the journaled failure. On Hatchet and the harness's AWS Lambda, Azure Durable Task and Render, a failed unit's messages and events are still dropped. What a failed unit changed of [`tool_access='copy'`](../capabilities/custom.md#per-run-state-isolation) capability state is dropped on every engine. On engines that run the unit in the run's own process, a failed or retried attempt has already delivered its events live, as described for a crash above. A sub-agent run inside a unit keeps its own messages and events, as it would outside durable execution.
- An event whose class is dispatched immediately (`dispatch='immediate'`) can't wait for the unit to complete, because its listeners have to answer before `emit` returns. Inside a unit, it isn't recorded: it's delivered live on engines whose units run in the run's own process, and refused on the others.

When parallel tool calls run in durable units, the messages their units carry, and what's enqueued for a call from the run itself, such as by an `after_tool_execute` hook, are queued in the order of the calls in the model response, not the order the units complete, so a replay queues them in the same order. A unit's result is complete once its body returns: a task the body started without awaiting it can't enqueue into it later, so `ctx.enqueue()` from such a task raises a [`UserError`][pydantic_ai.exceptions.UserError], as does `ctx.emit()` from it on a unit that runs on another worker.

Other durable units don't carry messages. These include an `event_stream_handler`'s unit, a model request's unit, and the units of the deprecated `DBOSAgent` and `PrefectAgent` wrappers. Calling `ctx.enqueue()` inside them raises a [`UserError`][pydantic_ai.exceptions.UserError]. So do [`ctx.dequeue()`][pydantic_ai.tools.RunContext.dequeue] and [`ctx.set_enqueue_priority()`][pydantic_ai.tools.RunContext.set_enqueue_priority] inside any durable unit.

## Running a tool outside the durable unit

An engine runs each function tool call in a durable unit (an activity, step or task) so a restarted run reuses its recorded result. To run a tool in the workflow code itself instead, set [`durable=False`][pydantic_ai.tools.ToolDefinition.durable] on it, as you would `sequential` or `timeout`: on `@agent.tool`, `Tool(...)`, `@toolset.tool` or a `FunctionToolset` for all its tools. The tool then runs again on every replay, so keep it deterministic: no I/O, clock or randomness of its own. What it does through a [workspace](../workspace.md#durable-execution) call or a durable agent's run is still recorded, unit by unit. Use it for a tool that has to see live run state, or that starts work which should be recorded step by step rather than as one unit:

```python {title="durable_opt_out.py"}
from pydantic_ai_harness.temporal import TemporalDurability

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.toolsets import FunctionToolset

toolset = FunctionToolset(id='files')


@toolset.tool(durable=False)  # (1)!
async def copy_file(ctx: RunContext, source: str, destination: str) -> str:
    content = await ctx.workspace.read_bytes(source)  # (2)!
    await ctx.workspace.write_bytes(destination, content)
    return f'Copied {source} to {destination}.'


agent = Agent(
    '{{ openai:medium }}',
    name='files',
    toolsets=[toolset],
    capabilities=[LocalWorkspace('.'), TemporalDurability()],  # (3)!
)
```

1. The same setting keeps the tool out of its durable unit on every engine.
2. Each workspace call is recorded as a unit of its own, so a run that restarts after the read reuses its result and only writes.
3. Swap in any other engine's durability capability; the tool stays the same.

To set it on function tools you don't define yourself, such as a capability's, change the tool definition in a `prepare` function or with [`PrepareTools`](../capabilities/prepare-tools.md). `durable=True` undoes an earlier `durable=False`, but not an opt-out in the engine's own per-tool config, such as Temporal's `tool_activity_config`:

```python {title="durable_prepare_tools.py"}
from dataclasses import replace

from pydantic_ai_harness.temporal import TemporalDurability

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import PrepareTools
from pydantic_ai.tools import ToolDefinition


async def keep_in_workflow(ctx: RunContext, tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
    return [replace(td, durable=False) if td.name == 'plan_next_step' else td for td in tool_defs]


agent = Agent('{{ openai:medium }}', name='planner', capabilities=[PrepareTools(keep_in_workflow), TemporalDurability()])
```

Changing a tool's placement on an agent that's already deployed adds or removes a durable unit on every engine except DBOS, which doesn't wrap function tools, so runs already in flight fail or diverge when they replay. Let them finish first, or deploy the change as a new version of the workflow. For the same reason, a `prepare` function that sets `durable` must be deterministic, like the tool itself: it has to make the same choice when the run replays.

Only async function tools can leave their durable unit this way. On a sync tool, an [MCP](../mcp/client.md) tool or a dynamic toolset's tool that the engine runs in a durable unit, `durable=False` raises a [`UserError`][pydantic_ai.exceptions.UserError] when the tool is called, because those run in a thread or perform I/O. DBOS runs function tools in workflow code without wrapping them, so it doesn't check them: keep an agent you may move to another engine to async tools.

An engine's own metadata key wins when a tool sets it, so a tool with `durable=False` and `metadata={'temporal': ActivityConfig(...)}` still runs in a Temporal activity. Engine keys also carry the engine's own configuration for the unit, which `durable` can't express, and follow the engine's own rules on which tools may opt out. `durable=False` in turn wins over per-tool config set in code, such as Azure Durable Task's and Render Workflows' `resolve_tool_options`:

| Engine | Where `durable=False` runs the tool | Engine's own metadata key |
|---|---|---|
| [Temporal](../harness/temporal.md#per-tool-activity-config) | workflow code | `'temporal'` |
| [DBOS](../harness/dbos.md) | workflow code, where DBOS already runs function tools, so it doesn't check the field on them | none; `{'dbos': {'child_workflow': ...}}` selects a [child workflow](../harness/dbos.md#child-workflows) |
| [Prefect](../harness/prefect.md) | flow code | `'prefect'` |
| [Hatchet](./hatchet.md#running-a-tool-in-the-durable-task) | durable task code | `'hatchet'` |
| [AWS Lambda](../harness/aws-lambda.md) | handler code, outside any step | `'aws_lambda'` |
| [Azure Durable Task](../harness/azure-durable-task.md) | orchestrator code | `'azure_durable_task'` |
| [Absurd](../harness/absurd.md) | task handler code, outside any step | none |
| [pgtask](../harness/pgtask.md) | task code, outside any step | none |
| [Render Workflows](../harness/render-workflows.md) | the parent task run | `'render_workflows'`, whose `False` only lets a per-run toolset through; per tool, `resolve_tool_options` can return `False` |

Restate and Apache Airflow ship their own integrations; see their pages for how they wrap tools.

## Credentials

A durable engine records each model request's input in its history, settings included, so a credential passed as a static setting, such as an `Authorization` header in `extra_headers` given to `run(model_settings=...)` or `Agent(model_settings=...)`, is stored there in plaintext. Anything that reaches a durable unit is recorded the same way, `deps` included, so a secret can't be passed in `deps` either: pass what the worker needs to look the secret up, like a tenant name, and keep the secret itself in the worker's environment or a secret store.

Return the credential from a capability's [`resolve_model_settings()`][pydantic_ai.capabilities.AbstractCapability.resolve_model_settings] instead. It runs where the request is sent, inside the durable unit on the worker, once the unit's recorded input is fixed, and its result is merged over the request's settings without being recorded: not in the unit's input or output, not in [`RunContext.model_settings`][pydantic_ai.tools.RunContext.model_settings], and not on spans. A request that replays from the history doesn't call it, and a retried one calls it again. On Prefect, it's called in the flow just before the request's task, cached or not, as the task's [cache key](../harness/prefect.md#caching-and-idempotency) hashes what it returns with SHA-256 (which does not protect a low-entropy value): a request it adds a credential-shaped header to isn't keyed and runs without a cache, so a retried flow sends it again. The token-counting request [`count_tokens_before_request`][pydantic_ai.usage.UsageLimits.count_tokens_before_request] sends and native compaction's request don't get its settings yet ([#18475](https://github.com/pydantic/pydantic-ai/issues/18475)), so a credential they need goes on the provider's HTTP client. It works the same on every engine in Pydantic AI and Pydantic AI Harness, and outside durable execution. See [Adding settings where a request is sent](../capabilities/custom.md#adding-settings-where-a-request-is-sent) for an example.

Any agent run started inside the run is asked about too, so a capability's own model request, such as a [`SummarizingCompaction`](../harness/compaction.md) summary or an [`ApprovalReviewer`](../harness/approval-reviewer.md) review, gets the same settings with no extra code. A run a tool or an output function starts, such as a sub-agent it delegates or hands off to, isn't, as it may send its requests to another model or provider: a sub-agent that should get the same settings is passed them explicitly, with its own capability or `model_settings`. Check the `model` the hook is given before adding a credential that only one provider should see. A [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] is asked about once, and the settings are sent to each of its models it tries, until one serves the request. A capability with `defer_loading=True` isn't asked, loaded or not, as with [`resolve_model_id()`](../capabilities/custom.md#resolving-model-ids).

Headers that are the same for every run can also be set on the HTTP client of the provider the worker builds, or the provider a [`resolve_model_id()`](../capabilities/custom.md#resolving-model-ids) capability builds worker-side.

When a durable run records `extra_headers` whose name looks like a credential (`Authorization`, `Proxy-Authorization`, `Cookie`, or a name ending in `-key`, `-token` or `-secret`, in any case), a [`PydanticAIDeprecationWarning`][pydantic_ai.PydanticAIDeprecationWarning] names the header. The header is still sent and recorded as before. To refuse such a run instead, turn the warning into an error:

```python {title="refuse_recorded_credentials.py"}
import warnings

from pydantic_ai import PydanticAIDeprecationWarning

warnings.filterwarnings('error', message=r"The '.*' header in `extra_headers`", category=PydanticAIDeprecationWarning)
```

## Waiting inside a run

A run can wait for an approval or an answer without ending, through a [`HandleDeferredToolCalls`](../capabilities/handle-deferred-tool-calls.md#a-handler-that-takes-a-token) handler that takes a resume token or [`AskUser`](../harness/ask-user.md), and it can keep work running in the background with [`BackgroundTools`](../harness/background-tools.md) or [`ctx.in_flight`][pydantic_ai.tools.RunContext.in_flight]. What a wait does depends on the engine, and a capability reads it from [`ctx.durability`][pydantic_ai.tools.RunContext.durability] instead of the engine's name: [`waits_for_external_events`][pydantic_ai.tools.RunDurability.waits_for_external_events] says whether the engine records a wait for an approval or answer, and [`keeps_tasks_across_waits`][pydantic_ai.tools.RunDurability.keeps_tasks_across_waits] whether work the run has running keeps running while it waits, for an answer or for a durable sleep. Outside durable execution, both are `True`: the run waits in its own process.

| Engine | Wait for an approval or answer | Work keeps running across a wait |
|---|---|---|
| [Temporal](../harness/temporal.md#waiting-for-approvals-and-answers) | Yes, until a signal resolves it | Yes |
| [DBOS](../harness/dbos.md#waiting-for-approvals-and-answers) | Yes, until a DBOS message resolves it | Yes, though `ctx.in_flight` isn't available yet ([#14500](https://github.com/pydantic/pydantic-ai/issues/14500)) |
| [Prefect](../harness/prefect.md#waiting-for-approvals-and-answers) | Yes, until a flow run input resolves it, while the flow's process polls for it | Yes |
| [Hatchet](./hatchet.md#waiting-for-approvals-and-answers) | Yes, until a Hatchet event resolves it | No: Hatchet evicts a durable task that waits, which ends its code and the work the run has running |
| [AWS Lambda](../harness/aws-lambda.md#approvals) | Yes, until a callback resolves it | No: waiting ends the invocation |
| [Absurd](../harness/absurd.md#waiting-for-approvals-and-answers) | Yes, until an Absurd event resolves it | No: waiting ends the run |
| [pgtask](../harness/pgtask.md#waiting-for-approvals-and-answers) | Yes, until a pgtask signal resolves it | No: waiting ends the run |
| [Azure Durable Task](../harness/azure-durable-task.md#waiting-for-approvals-and-answers) | Yes, until an Azure Durable Task external event resolves it | Yes |
| [Render Workflows](../harness/render-workflows.md#execution-limits) | No: refused with a `UserError`, as Render Workflows has no wait, signal or checkpoint to resume from | Yes |

Where the wait is refused, end the run with [`DeferredToolRequests`](../deferred-tools.md) output and start a new run with the results, which works on every engine.

On AWS Lambda, Absurd and pgtask, a wait can't be combined with background work. AWS Lambda and, by default, Absurd and pgtask run tool calls one at a time, so `BackgroundTools` runs them in the foreground. On all three, `ctx.in_flight` raises a [`UserError`][pydantic_ai.exceptions.UserError] ([#14500](https://github.com/pydantic/pydantic-ai/issues/14500)), and on Absurd and pgtask `BackgroundTools` refuses `parallel_execution_mode='parallel_ordered_events'` with one. Once `ctx.in_flight` is available on Absurd and pgtask ([#16537](https://github.com/pydantic/pydantic-ai/issues/16537)), work the run waits for will finish before the run parks, each within its tool's timeout, as parking ends the run.

While a run waits, a stream consumer sees a [`DeferredToolCallsWaitStartEvent`][pydantic_ai.messages.DeferredToolCallsWaitStartEvent], and a [`DeferredToolCallsWaitEndEvent`][pydantic_ai.messages.DeferredToolCallsWaitEndEvent] once the wait ends, outside durable execution, on Temporal, on Azure Durable Task and on Hatchet. On DBOS, Prefect, AWS Lambda, Absurd and pgtask, the run waits without them ([#13207](https://github.com/pydantic/pydantic-ai/issues/13207)).

### Who can resolve a wait

Whoever resolves a wait's resume token decides the pending calls: approvals, `override_args`, external results, `metadata` read as `tool_call_metadata`, and `answered_by`. Pydantic AI checks only the payload's shape and that it names pending calls; it does not authorize the approver. Outside durable execution, the token is an unguessable bearer credential: anyone who learns it can resolve it through an endpoint that does not check who is calling. Under a durable engine, who can resolve a wait and whether the token is a credential depend on the engine:

| Engine | Who can resolve a wait | Token is a credential? |
|---|---|---|
| [Temporal](../harness/temporal.md#waiting-for-approvals-and-answers) | Anyone allowed to signal the workflow, through [`pydantic_ai.durable_exec.temporal.resolve_external_event`][pydantic_ai.durable_exec.temporal.resolve_external_event] or by sending the signal directly | No: the event key comes from the workflow's replay-safe random source and is in the workflow history, so anyone who can read the history can rebuild it; permission to signal the workflow is the boundary |
| [DBOS](../harness/dbos.md#waiting-for-approvals-and-answers) | Anyone who can send the workflow a DBOS message (write access to the system database), through [`pydantic_ai.durable_exec.dbos.resolve_external_event`][pydantic_ai.durable_exec.dbos.resolve_external_event] or directly | No: the event key is in the workflow's recorded steps; write access to the system database is the boundary |
| [Prefect](../harness/prefect.md#waiting-for-approvals-and-answers) | Anyone allowed to create flow run inputs on the flow run through the Prefect API, through [`pydantic_ai.durable_exec.prefect.resolve_external_event`][pydantic_ai.durable_exec.prefect.resolve_external_event] or directly | No: the event key is in the flow's task results; permission to create flow run inputs through the Prefect API is the boundary |
| [Hatchet](./hatchet.md#waiting-for-approvals-and-answers) | Anyone allowed to push events on the Hatchet tenant, through [`pydantic_ai.durable_exec.hatchet.resolve_external_event`][pydantic_ai.durable_exec.hatchet.resolve_external_event] or by pushing the event directly | No: the key is in the durable task's event log and child task results; permission to push events on the tenant is the boundary |
| [AWS Lambda](../harness/aws-lambda.md#approvals) | Anyone allowed to call `SendDurableExecutionCallbackSuccess` with the callback ID | Yes: treat the callback ID as a bearer credential, and restrict IAM permission to call `SendDurableExecutionCallbackSuccess` |
| [Absurd](../harness/absurd.md#waiting-for-approvals-and-answers) | Anyone who can write to the Absurd database, through [`pydantic_ai_harness.absurd.resolve_external_event`][pydantic_ai_harness.absurd.resolve_external_event] or by emitting the event directly | No: the event key is in the task's checkpoints; write access to the Absurd database is the boundary |
| [pgtask](../harness/pgtask.md#waiting-for-approvals-and-answers) | Anyone who can write to the pgtask database, through [`pydantic_ai_harness.pgtask.resolve_external_event`][pydantic_ai_harness.pgtask.resolve_external_event] or by sending the signal directly | No: the event key is in the task's steps; write access to the pgtask database is the boundary |
| [Azure Durable Task](../harness/azure-durable-task.md#waiting-for-approvals-and-answers) | Anyone allowed to raise events on the orchestration, through [`pydantic_ai_harness.azure_durable_task.resolve_external_event`][pydantic_ai_harness.azure_durable_task.resolve_external_event] or directly | No: the event key is drawn from the orchestration's replay-safe UUID source and is in its history; permission to raise events on the orchestration is the boundary |

Authorize the approver in the code that resolves the token, and protect the engine API or state store accordingly.

## Secrets in tool arguments

Temporal, Azure Durable Task, Render Workflows and Hatchet run a function tool in another process and send its arguments there as JSON, which writes a `SecretStr`, `SecretBytes` or `Secret[T]` as `'**********'`. So each one is sent with its value instead, and the tool gets the secret, as it would outside a durable engine. The bytes of a `SecretBytes` or `Secret[bytes]` are written in the `val_json_bytes` encoding of the model, dataclass or `TypedDict` that holds them, so the worker reads them back. That encoding is `utf8` unless that type sets `val_json_bytes` to `base64` or `hex` (a standard-library dataclass or `TypedDict` without a config of its own takes the enclosing one's, a model or Pydantic dataclass never does), so set one of those where the bytes may not be valid UTF-8. This holds for a parameter built only of models, dataclasses, `TypedDict`s, and lists, tuples and dicts of them, whose other fields are scalars such as `str`, `int`, `bytes`, `datetime`, `Decimal`, `UUID`, enums and literals, and whose secret bytes all read with the same `base64` or `hex`. Any other type in the parameter sends its secret bytes as UTF-8: a union, a `NamedTuple`, a set, `Any`, a validator function, extra fields, a type with a validator or schema of its own such as `Path` or `HttpUrl`, a secret type with a schema of its own, a type the arguments use more than once or recursively, or secrets that read with different encodings. The exception is a secret taken only inside the choices of a labelled union, one whose choices carry `Tag` without a `Discriminator`: it is likewise sent with its value, in a list, a dict, an optional, `**kwargs` or a single model argument as elsewhere, except for the cases listed below where it stays `'**********'` with the warning. Where that happens, a type that sets `base64` or `hex` isn't read back intact: take the secret as a parameter of its own, or give the type a `utf8` encoding. The engine stores the value in its history in plaintext, as it already stores the model response that requested the call. A secret that isn't in that response, because a [hook](../hooks.md) added it to the arguments or a validator built it, say from a reference the model passed, newly lands in history. Encrypt that history where the engine supports it, as Temporal does with a [payload codec](../harness/temporal.md#tool-argument-validation), and give a tool secrets your application owns, such as API keys, through [`deps`](../dependencies.md) or the worker's environment rather than tool arguments, so the model never sees or chooses them. To send such bytes as their value, use `utf8` throughout the parameter, or move the secret out of the union into a parameter of its own, held by a model that sets the encoding if the bytes may not be UTF-8. The other engines that ship in Pydantic AI and Pydantic AI Harness run a function tool in the process that validated its arguments, and pass them on unchanged. Each engine's page says how it stores the value.

A secret's value is sent only where the secret's place in the argument's JSON form can be matched to its place in the Python form. Where it can't, the tool gets `'**********'`, and a `UserWarning` names the tool and the argument, once per tool and process. That's the case, for example, for a secret in a `Json` value, which is a JSON string by the time it is sent, one in a set, which has no order to match its JSON list by, one in a list or tuple in an argument with a serializer function of your own over a secret, such as a `field_serializer`, which could reorder it in JSON mode only, and one in an argument whose JSON form has other keys than its Python form, such as a model whose `model_serializer` renames its fields in JSON mode. Take such a secret as a parameter of its own. What can't be detected is a serializer of your own that swaps the values of two keys both forms have, in JSON mode only: each field may then get the other's secret, though never one from outside the call's own arguments. A secret that a computed field returns isn't an argument, as the tool computes it again, so it's sent as `'**********'`, without a warning. A secret taken only inside labelled-union choices stays `'**********'` for the whole argument, with the warning, where a labelled choice holds a `Json` value or an encoded secret such as `Secret[Base64Str]`, where a serializer function of your own covers a secret, where the argument holds a float that isn't finite, where a model, dataclass or `TypedDict` in a choice forbids extra fields and declares a computed field, or where validating the argument's type runs code of your own such as a validator: in these cases the argument can't be sent back as the tool would read it. Run such a check inside the tool function instead. Its bytes stay masked at their place where a config in the parameter reads them as `base64` or `hex`, since no encoding is followed into a union, or where they aren't valid UTF-8. To get the value sent in these cases, take the secret as a parameter of its own, outside the union and outside the `Json` value, or use `utf8` throughout the parameter where its bytes are the reason. A plain secret keeps today's behaviour in every case.

## Direct task access

Some engines register an agent's model requests, tool calls, and capability operations as standalone tasks on the engine. Callers with API access to that engine can submit those tasks directly with arbitrary inputs (tool arguments, `deps`, and serialized run context), bypassing checks in your entry function and agent loop:

- **[Render Workflows](../harness/render-workflows.md#execution-limits)**: callers with Workflow API access can submit generated model and tool tasks directly.
- **[Hatchet](./hatchet.md#task-access-and-retention)**: callers with tenant API access can run registered child tasks directly.

Give engine API credentials only to callers trusted with the worker's tools and credentials, and enforce authorization in tool code rather than relying on checks in the entry function.
