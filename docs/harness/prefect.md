---
description: "Make Pydantic AI agents durable with Prefect, running model requests and tool calls as cached, retryable tasks in a flow you can deploy and run on a schedule."
---

# Prefect Durability

[Prefect](https://www.prefect.io/) is a workflow orchestration framework for building resilient data pipelines in Python, natively integrated with Pydantic AI.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/prefect/)

Import [`PrefectDurability`][pydantic_ai.durable_exec.prefect.PrefectDurability] and its supporting types from `pydantic_ai_harness.prefect`, and install the `pydantic-ai-harness[prefect]` extra. The code lives in `pydantic_ai.durable_exec.prefect` until Pydantic AI v3, when it moves to the harness. Both paths give the same objects, so imports from `pydantic_ai.durable_exec.prefect` keep working until v3, and switching between them doesn't change any recorded flow or task name. The deprecated `PrefectAgent`, `PrefectFunctionToolset`, and `PrefectMCPToolset` are not re-exported here; they stay importable from the core path until v3.

## Durable Execution

Prefect 3.0 brings [transactional semantics](https://www.prefect.io/blog/transactional-ml-pipelines-with-prefect-3-0) to your Python workflows: every task runs within a transaction that governs when and where its result record is persisted.

* **Flows** are the top-level entry points for your workflow. They can contain tasks and other flows.
* **Tasks** are individual units of work that can be retried, cached, and monitored independently.

When a task runs again under an identical context, such as a retry of the same flow run, it loads its recorded result instead of re-executing. This doesn't make external side effects exactly-once; see [Caching and Idempotency](#caching-and-idempotency).

The diagram below shows the overall architecture of an agentic application with Prefect.
Prefect uses client-side task orchestration by default, with optional server connectivity for advanced features like scheduling and monitoring.

```text
            +---------------------+
            |   Prefect Server    |      (Monitoring,
            |      or Cloud       |       scheduling, UI,
            +---------------------+       orchestration)
                     ^
                     |
        Flow state,  |   Schedule flows,
        metadata,    |   track execution
        logs         |
                     |
+------------------------------------------------------+
|               Application Process                    |
|   +----------------------------------------------+   |
|   |              Flow (Agent.run)                |   |
|   +----------------------------------------------+   |
|          |          |                |               |
|          v          v                v               |
|   +-----------+ +------------+ +-------------+       |
|   |   Task    | |    Task    | |    Task     |       |
|   |  (Tool)   | | (MCP Tool) | | (Model API) |       |
|   +-----------+ +------------+ +-------------+       |
|         |           |                |               |
|       Cache &     Cache &          Cache &           |
|       persist     persist          persist           |
|         to           to               to             |
|         v            v                v              |
|   +----------------------------------------------+   |
|   |     Result Storage (Local FS, S3, etc.)     |    |
|   +----------------------------------------------+   |
+------------------------------------------------------+
          |           |                |
          v           v                v
      [External APIs, services, databases, etc.]
```

See the [Prefect documentation](https://docs.prefect.io/) for more information.

## Durable Agent

Add durable execution to any [`Agent`][pydantic_ai.agent.Agent] by attaching the [`PrefectDurability`][pydantic_ai.durable_exec.prefect.PrefectDurability] [capability](../capabilities/overview.md). When the agent runs inside a Prefect flow, the capability routes [model requests](../models/overview.md), [tool calls](../tools.md), and [MCP communication](../mcp/client.md) through Prefect tasks. To make a run durable, call `agent.run()` inside a `@flow`.

The agent stays a normal `Agent` everywhere — outside a Prefect flow the capability is transparent, and the original agent, model, and MCP server can still be used as normal.

See [Streaming](#streaming) for event handling inside tasks and flow code.

Here is a simple but complete example of attaching durable execution to an agent. All it requires is to install Pydantic AI Harness with the `prefect` extra, which brings in Prefect, and the model provider you use:

```bash
pip/uv-add "pydantic-ai-harness[prefect]" "pydantic-ai-slim[openai]"
```

```python {title="prefect_durability.py" test="skip - starts a Prefect server"}
from prefect import flow

from pydantic_ai import Agent
from pydantic_ai_harness.prefect import PrefectDurability

agent = Agent(
    '{{ openai:medium }}',
    instructions="You're an expert in geography.",
    name='geography',  # (1)!
    capabilities=[PrefectDurability()],  # (2)!
)


@flow  # (3)!
async def answer(question: str) -> str:
    result = await agent.run(question)
    return result.output


async def main():
    answer_text = await answer('What is the capital of Mexico?')
    print(answer_text)
    #> Mexico City (Ciudad de México, CDMX)
```

1. The agent's `name` is used to uniquely identify its flows and tasks.
2. Attach durability via `capabilities=[...]`. The capability routes model requests, tool calls, and MCP communication through Prefect tasks when the agent runs inside a flow.
3. Wrap `agent.run()` in your own `@flow` to make the run durable.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

Because the same agent works inside and outside a Prefect flow, [`PrefectDurability`][pydantic_ai.durable_exec.prefect.PrefectDurability] composes with all other [capabilities](../capabilities/overview.md) without each needing a Prefect-specific wrapper variant.

For more information on how to use Prefect in Python applications, see their [Python documentation](https://docs.prefect.io/v3/how-to-guides/workflows/write-and-run).

### Wrapper-agent path (deprecated)

!!! warning "Deprecated"
    [`PrefectAgent`][pydantic_ai.durable_exec.prefect.PrefectAgent] is the original wrapper-agent path for Prefect integration and will be removed in v3. New code should use the [`PrefectDurability`][pydantic_ai.durable_exec.prefect.PrefectDurability] capability shown above.

    **When migrating, you must wrap the run in a flow yourself.** `PrefectAgent` wrapped `run` / `run_sync` as a Prefect flow automatically; `PrefectDurability` deliberately does not — a run is only durable when `agent.run()` is called inside your own `@flow`. Porting the constructor arguments but calling `agent.run()` directly produces a run that works but is **not durable**.

    **In-flight flow runs won't resume from cache across the migration.** Task results recorded under `PrefectAgent` key on the task's source code, so a flow run that retries after you deploy the migration re-executes its model requests and tool calls live instead of replaying the recorded results. Let in-flight flow runs finish before switching if re-execution matters to you.

Any agent can be wrapped in a [`PrefectAgent`][pydantic_ai.durable_exec.prefect.PrefectAgent] to get a durable agent variant that routes model requests, tool calls, and MCP communication through Prefect tasks:

```python {title="prefect_agent.py" test="skip - shows the deprecated PrefectAgent, whose warning fails the docs tests"}
from pydantic_ai import Agent
from pydantic_ai.durable_exec.prefect import PrefectAgent

agent = Agent('{{ openai:medium }}', name='geography')
prefect_agent = PrefectAgent(agent)  # Use `prefect_agent` in place of `agent`.
```

Migrating to the capability means attaching `PrefectDurability` and adding the flow decorator that `PrefectAgent` used to apply for you:

```diff
-prefect_agent = PrefectAgent(agent)
-result = await prefect_agent.run(prompt)
+agent = Agent(..., capabilities=[PrefectDurability()])
+
+@flow
+async def answer(prompt: str) -> str:
+    result = await agent.run(prompt)
+    return result.output
```

## Prefect Integration Considerations

When using Prefect with Pydantic AI agents, there are a few important considerations to ensure workflows behave correctly.

### Agent Requirements

Each agent instance must have a unique `name` so Prefect can correctly identify and track its flows and tasks.

Toolsets that implement their own tool listing and calling (i.e. [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset], [`MCPToolset`][pydantic_ai.mcp.MCPToolset], and [`DynamicToolset`][pydantic_ai.toolsets.DynamicToolset]) must have a unique [`id`][pydantic_ai.toolsets.AbstractToolset.id] set, which is used to identify their tasks within the flow. The hostname a URL `MCPToolset` without one takes as its `id` doesn't count.

A capability's [`get_wrapper_toolset`][pydantic_ai.capabilities.AbstractCapability.get_wrapper_toolset] can add a toolset next to the one it wraps. To register that toolset's tasks, `PrefectDurability` also calls the hook once when the agent is constructed, around an empty placeholder toolset, on the capability instance passed to the agent rather than one [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run] returns. So the hook must work on that instance and be repeatable and free of side effects. A toolset of one of those types that it adds with an explicit, stable `id` then has its tools called in tasks named after that `id`. The tools that run are those of the toolset the hook added at construction, so it can't depend on the toolset it wraps, and a toolset the hook adds for a run must match that one. A `FunctionToolset` matches when it's rebuilt with the same functions and the same settings: the same tools, each with the same function, `prepare` and other callables (the same functions, like module-level ones, or methods of the same object) and equal other settings, including the parameter schema, such as `requires_approval` or `metadata`, and equal toolset settings, such as `requires_approval`, `max_retries` or `instructions`. Any other toolset matches only when it's the same instance, one the capability holds. If it doesn't, the run raises a [`UserError`][pydantic_ai.exceptions.UserError] inside the flow instead of calling the construction-time tools in its place, also for a capability passed to `agent.run(capabilities=...)` that adds a toolset under a registered `id`. A toolset without an `id`, under an `id` that doesn't identify it alone among the agent's toolsets, or added by a capability in the `outermost` [ordering tier](../capabilities/custom.md#ordering), still runs its tools in flow code. So do tools a wrapper toolset handles itself, like the `search_tools` tool of [`ToolSearch`][pydantic_ai.capabilities.ToolSearch].

A [custom toolset](../toolsets.md#building-a-custom-toolset) subclassing [`AbstractToolset`][pydantic_ai.toolsets.AbstractToolset] isn't one of those types, so its own `get_tools()` and `call_tool()` run in flow code rather than in a task. That's fine if they perform no I/O and are deterministic. If they do perform I/O, move that I/O into function tools on a [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset], whose tool calls Prefect runs in tasks, or return the toolset from a dynamic toolset or a [`DynamicCapability`][pydantic_ai.capabilities.DynamicCapability], whose tool listing and tool calls both run inside tasks. For a `FunctionToolset` subclass, only the tool calls are wrapped, so an overridden `call_tool()` is covered here, but I/O in an overridden `get_tools()` still runs in flow code. See [Custom toolsets and durable execution](../toolsets.md#custom-toolsets-and-durable-execution).

### Capabilities at Runtime

Unlike Temporal and DBOS, Prefect creates a task per call rather than registering its durable units up front, so [capabilities](../capabilities/overview.md) passed to `agent.run(capabilities=[...])` inside a flow are accepted. A capability that contributes an executing toolset is still rejected, by the same guard that rejects `run(toolsets=...)`: the toolset arrives after the agent's toolsets were wrapped. So is one with [`@durable_operation`][pydantic_ai.capabilities.durable_operation] methods the agent didn't bind, because operations are bound when the agent is constructed: a capability that replaces the agent's own under the same `id`, with the same operation implementations, dispatches through its tasks, and any other raises a `UserError`. Attach those at agent construction time.

Inside a flow, the deprecated `PrefectAgent` refuses a per-run capability that can't run durably at all, such as [`PlaywrightBrowser`](playwright.md), [`CDPBrowser`](cdp-browser.md) or [`IPythonCodeMode`](ipython-code-mode.md): passing one to `agent.run(capabilities=[...])` raises a `UserError`, as wrapping an agent that uses one does.

[`agent.override(capabilities=...)`][pydantic_ai.agent.AbstractAgent.override] replaces the agent's capabilities, so build its list from `agent.effective_root_capability.capabilities` to keep the bound [`PrefectDurability`][pydantic_ai.durable_exec.prefect.PrefectDurability]: a list without it raises a [`UserError`][pydantic_ai.exceptions.UserError]. Inside a flow, the capabilities the list adds are treated like those passed to `agent.run(capabilities=[...])`.

### Durable Capability Operations

Capability tasks include the agent's name in their cache key, so two agents in one flow never
share a cached result.

Custom [`@durable_operation`][pydantic_ai.capabilities.durable_operation] calls use the run's
[`run_id`][pydantic_ai.tools.RunContext.run_id] and a per-operation call sequence in their task cache
keys. Distinct, stable explicit `run_id=` values keep each run's results attached to that run even
when runs arrive in a different order on a flow retry. Repeated identical calls within one run
keep separate recorded results. For run identity behavior, see
[Run and Conversation IDs](#run-and-conversation-ids).

The operation's arguments are part of the cache key too. An operation whose arguments are measured
in flow code, such as a duration, a timestamp, or a random value, gets different arguments on a
flow retry, misses its recorded result, and runs again. Where running twice matters, pass arguments
that stay the same across retries, measuring a changing value inside the operation where you can. This
is why [online evaluation](../evals/online-evaluation.md#durable-execution) can evaluate a run again
on a flow retry.

!!! warning "Upgrading custom capability task cache keys"

    Persisted custom capability task results from versions before this change use different cache
    keys. Retrying an in-flight flow across the upgrade re-executes these operations, which can
    repeat their external effects. Let in-flight flows using custom durable capability operations
    finish before upgrading. No manual cache deletion is required. Model, tool, workspace, and
    event stream handler cache keys are unchanged by this update.

### Workspaces

Attach the [workspace](../workspace.md) capability, such as `LocalWorkspace`, when you construct the agent, and use `ctx.workspace` as in any run. Each workspace call made in flow code (capability hooks, output functions, `result.workspace`) runs as a task; inside a task, such as a tool, calls go straight to the provider.

Adding a workspace to an agent changes the tasks its flows run, so let running flows finish before
you deploy the change.

Workspace task cache keys include the run's [`run_id`][pydantic_ai.tools.RunContext.run_id] and a
per-run call sequence. With distinct, stable explicit `run_id=` values, concurrent runs keep their
own environments even when their arrival order changes on flow retry. For run identity behavior, see
[Run and Conversation IDs](#run-and-conversation-ids).

!!! warning "Upgrading workspace task cache keys"

    Persisted workspace task results from versions before this change use different cache keys.
    Retrying an in-flight flow across the upgrade re-executes workspace calls, which can create a
    new environment instead of reattaching the original one. Let in-flight workspace flows finish
    before upgrading. No manual cache deletion is required.

Event stream handler tasks include the agent's name in their cache key, so two agents in one
flow never share a cached result. A flow retried across the upgrade that introduced this re-runs those tasks
once instead of reading them from the cache.

!!! warning "Upgrading the model request cache key"
    A [`ModelResponse`][pydantic_ai.messages.ModelResponse] redacts user info and query values from its [`provider_url`][pydantic_ai.messages.ModelResponse.provider_url] when it's built, including when a recorded one is read back. The model request and tool tasks' cache keys include the message history, so when a flow run started before that change, whose provider URL carried user info or a query string, retries after the upgrade, its later model requests and tool calls miss the cache and run again live, tool side effects included. Let such flow runs finish before upgrading if re-execution matters to you.

### Model Selection at Runtime

[`Agent.run(model=...)`][pydantic_ai.agent.Agent.run] supports both model strings (like `'{{ openai:medium }}'`) and model instances. A model instance can't be serialized across the task boundary, and rebuilding one from its `model_id` string would build a *different* model — the same model name on whatever provider the worker's environment implies, so the request would go to another endpoint with other credentials. An instance that isn't registered ahead of time is therefore rejected with a `UserError`. There are two ways to use a specific instance: pre-register it by passing a `models` dict to [`PrefectDurability`][pydantic_ai.durable_exec.prefect.PrefectDurability] and reference it by key (or pass the registered instance), or pass a model-name string and build the instance inside the task with a [`ResolveModelId`](../capabilities/resolve-model-id.md) capability — the right choice when the model depends on the run's `deps`, e.g. per-user credentials. Model-name strings themselves never need registering. The agent's own model, set at construction, is always available as the default.

To use a test model with an agent built at module level, register it in your test setup with `register_model()` on the same `PrefectDurability` instance, then select it with [`agent.override(model=...)`][pydantic_ai.agent.Agent.override], by key or by that instance. The registered key gives the model a stable identity when a task is retried.

To customize how a model string is built — a custom provider, or per-user credentials carried on the run's `deps` — add a [`ResolveModelId`](../capabilities/resolve-model-id.md) capability before `PrefectDurability`: it gets first crack at every string, and the resolver runs again inside the task with the run's actual `deps`, so it must be deterministic for a given `(model_id, deps)` and must not perform external I/O.

### Tool Wrapping

Agent tools are automatically wrapped as Prefect tasks, which means they benefit from:

* **Retry logic**: Failed tool calls can be retried automatically
* **Caching**: Tool results are cached based on their inputs
* **Observability**: Tool execution is tracked in the Prefect UI

Because a tool's recorded result can be replayed without re-running it, a tool running as a task can't load an [on-demand capability](../capabilities/on-demand.md) with [`ctx.load_capability()`][pydantic_ai.tools.RunContext.load_capability]; see [Loading a capability from code](../capabilities/on-demand.md#loading-from-code-durable) for where to load it instead.

For a [`DynamicToolset`][pydantic_ai.toolsets.DynamicToolset], including one contributed by a [`DynamicCapability`][pydantic_ai.capabilities.DynamicCapability], tool discovery and each tool call run as Prefect tasks, and flow retries replay recorded discovery and tool results. When the factory is built with `per_run_step=False`, the run resolves the toolset once and each task reuses it, entering it the first time a task needs it and leaving it entered for the rest of the run. Building a toolset is not the same as connecting it — an `MCPToolset` opens nothing until it is entered — so connecting happens inside a task, where it is retried like any other task failure. The factory itself, and the `for_run` of the toolset it returns (for an [`MCPToolset`][pydantic_ai.mcp.MCPToolset], its `auth` or `headers` function), run in flow code and re-run whenever that replays, so like the capability factory below they must be deterministic given the run's `deps`: build the toolset in the factory and leave its I/O to the tasks. This is the lifecycle a non-durable run gives the toolset, so a toolset's own caching — such as [`cache_tools`][pydantic_ai.mcp.MCPToolset.cache_tools] on an `MCPToolset` the factory returns — works as it does outside a flow, instead of being discarded between tasks. A `per_run_step=True` factory is re-resolved inside each task, as it asks to be, with the run context of that task. If the tool it returns for a call has a different argument schema or [`kind`][pydantic_ai.tools.ToolDefinition.kind] than the one it listed, such as one that needs approval when the listed one didn't, the call raises a [`UserError`][pydantic_ai.exceptions.UserError] instead of running the tool. What a `prepare_tools` or other wrapper changes in the listed tool doesn't count.

For an [`MCPToolset`][pydantic_ai.mcp.MCPToolset], tool discovery and each tool call run as Prefect
tasks, and the server is connected inside the first task that needs it rather than in flow code, so a
failed connection is covered by that task's retry policy. The flow then holds the session until the
run ends, so the server is connected once per run and its own
[`cache_tools`][pydantic_ai.mcp.MCPToolset.cache_tools] answers the later discovery tasks. Concurrent
runs in one process share a server's session, as they do outside a flow, and it is closed once the
last of them ends.

A tool with an [`args_validator`](../tools-advanced.md#args-validator) gets a `Validate Tool Args: {name}` task, so the validator's I/O is checkpointed like the tool call's. A tool without one gets no extra task, and a tool with `metadata={'prefect': False}` is validated in flow code alongside its call. Validation runs before [approval and deferral](../deferred-tools.md), so rejected arguments never reach an approver. Validators can also defer from inside the task; resuming with approval runs validation again with `tool_call_approved` set.

A default [`TaskConfig`][pydantic_ai.durable_exec.prefect.TaskConfig] for all tools can be passed as `tool_task_config` to the [`PrefectDurability`][pydantic_ai.durable_exec.prefect.PrefectDurability] constructor. Per-tool config lives on the tool's [`metadata`][pydantic_ai.toolsets.FunctionToolset.tool] field — `PrefectDurability` looks for a `'prefect'` key. You can set the metadata directly on the tool definition, or apply it across a selection of tools via the [`SetToolMetadata`][pydantic_ai.capabilities.SetToolMetadata] capability. See the [capabilities documentation][pydantic_ai.capabilities.SetToolMetadata] for the full selector vocabulary.

```python {title="prefect_per_tool_config.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import SetToolMetadata
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness.prefect import PrefectDurability, TaskConfig

toolset = FunctionToolset(id='research')


@toolset.tool_plain(metadata={'prefect': TaskConfig(timeout_seconds=10.0)})  # (1)!
def fetch_data(url: str) -> str: ...


@toolset.tool_plain(metadata={'prefect': False})  # (2)!
def simple_tool() -> str: ...


agent = Agent(
    '{{ openai:medium }}',
    name='research',
    toolsets=[toolset],
    capabilities=[
        SetToolMetadata(  # (3)!
            tools=['fetch_data', 'fetch_dataset'],
            prefect=TaskConfig(timeout_seconds=10.0),
        ),
        PrefectDurability(tool_task_config=TaskConfig(retries=3)),  # (4)!
    ],
)
```

1. Inline: declare the task config alongside the tool definition. Per-tool config merges on top of the base `tool_task_config`.
2. Set `'prefect': False` to skip task wrapping entirely for that tool.
3. Selector-based: [`SetToolMetadata`][pydantic_ai.capabilities.SetToolMetadata] applies the same metadata across a selection of tools (`'all'`, a name list, a dict, or a callable).
4. `tool_task_config` sets the default config for every tool.

This opt-out applies to function and dynamic tools only. MCP tools perform I/O and always run in
their Prefect task, so `metadata={'prefect': False}` on an MCP tool raises a `UserError`.

A tool that [submits the run's output](../output.md#submit-output) with `ctx.submit_output()` needs this opt-out, as it can't submit from its own task.

To keep an async function tool out of its task on any engine, set the engine-neutral
[`durable=False`](../durable_execution/overview.md#running-a-tool-outside-the-durable-unit) instead. A `'prefect'`
key on the same tool wins. The deprecated `PrefectAgent` doesn't read `durable` on the tools it wraps, so use
`'prefect': False` there.

### Streaming

[`Agent.run_stream()`][pydantic_ai.agent.Agent.run_stream], [`Agent.run_stream_events()`][pydantic_ai.agent.Agent.run_stream_events], and [`Agent.iter()`][pydantic_ai.agent.Agent.iter] work inside a Prefect flow, but their events are buffered rather than delivered in real time. The model stream runs inside the durable task, and once the task completes the flow replays its final response: each part arrives as one [`PartStartEvent`][pydantic_ai.messages.PartStartEvent] carrying its full content, rather than as the deltas the model streamed, so the deltas aren't recorded in the task's result.

For handlers with I/O side effects, pass `event_stream_handler=` to [`PrefectDurability`][pydantic_ai.durable_exec.prefect.PrefectDurability]. Model events are delivered live inside each model-request task, while each tool event is delivered in its own event-handler task. Configure those per-event tasks with `event_stream_handler_task_config=`. As with any Prefect task, a handler may run more than once if a task retries, so keep its side effects idempotent. A retried model-request task streams its response again, and each model event's [`origin`](../agent.md#replaced-responses) records which run of the task streamed it, so a handler can tell the runs apart.

Alternatively, register [`ProcessEventStream`][pydantic_ai.capabilities.ProcessEventStream]. Its handler runs in flow code and must be deterministic because it re-runs on flow replay. Tool and final-output events arrive live, while model events are replayed from the final response after each model request completes. For examples, see the [streaming docs](../agent.md#streaming-all-events).

A durability `event_stream_handler=` and a separately registered `ProcessEventStream` are two distinct handlers, and each fires once. The durability handler receives live events inside the durable task, while `ProcessEventStream` sees the buffered replay in flow code.

A per-run handler passed to `Agent.run(event_stream_handler=...)` also runs flow-side against replayed model events.

A tool call's task and a capability's [`durable_operation`][pydantic_ai.capabilities.durable_operation] carry what they emit with [`ctx.emit()`][pydantic_ai.tools.RunContext.emit] — including a [capability event](../capabilities/overview.md#capability-events) emitted by a capability's own tool — and enqueue with [`ctx.enqueue()`][pydantic_ai.tools.RunContext.enqueue] in their recorded result. The flow queues those messages when the task returns, and when it fails: the error the task raises carries what it enqueued and emitted before it raised. An event is still delivered live while the task runs, and a flow retry or cache hit, which replays the recorded result without re-running the task, emits the recorded events again, before the tool's result event, and queues the messages again. A crash after a live emit but before the task's result is recorded runs the task again, so that event can be delivered twice. Other tasks don't carry them: inside an `event_stream_handler`'s task, a task you open yourself, or a tool task of the deprecated `PrefectAgent`, `ctx.enqueue()` raises a [`UserError`][pydantic_ai.exceptions.UserError], as a replay would drop the message, and an emitted event is delivered when the task actually runs and *not* re-emitted on replay, like a log line. Capability listeners registered with [`@on_event`][pydantic_ai.capabilities.on_event] run in flow code rather than in a task, so they re-run on a flow retry and must be deterministic; keep I/O in a durability `event_stream_handler=`, which runs in its own task. [`ctx.in_flight`][pydantic_ai.tools.RunContext.in_flight] works in flow code, such as a capability hook, and raises a [`UserError`][pydantic_ai.exceptions.UserError] inside a task. Prefect doesn't record when that work finishes relative to its tasks, so a replay can make the run's wait for `'drain'` work end at a different point: use `'cancel'` work, or run work that must finish first in the tool call itself. See [Work that outlives a step](../capabilities/custom.md#in-flight-work).

Because the model stream is consumed inside the task, cancelling it from the flow side (e.g. with [`AgentStream.cancel()`][pydantic_ai.result.AgentStream.cancel]) is not available across the durable boundary.

[`CancellationToken`][pydantic_ai.CancellationToken] and [`RunContext.cancel()`][pydantic_ai.tools.RunContext.cancel] are same-process cancellation handles and cannot cross the Prefect durable boundary; cancel the Prefect flow instead.

[`Agent.run_stream_sync()`][pydantic_ai.agent.Agent.run_stream_sync] is not for flow code: it requires no running event loop and wraps `run_stream()`. Under [`PrefectDurability`][pydantic_ai.durable_exec.prefect.PrefectDurability], use the buffered async streaming APIs above or [`Agent.run()`][pydantic_ai.agent.Agent.run] with an event stream handler. Outside a flow, an agent with `PrefectDurability` behaves like a normal agent, so `run_stream_sync()` works as usual. (Wrapper `PrefectAgent` forbids `run_stream` inside flows — use `run` + event stream handler there.)

### Run Timeouts

A run's [`timeout=`](../timeouts.md#bounding-a-whole-run) works inside a flow. The run's start time is recorded by a cached `{name}__run_start_time` task, so a flow retry keeps the deadline the run started with, and may find it has already passed. When the deadline passes, the run raises [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut] in flow code, where you can catch it. The deprecated `PrefectAgent` rejects `timeout=`.

The deadline bounds the agent run, not the flow. To bound the whole flow as well, set Prefect's own `timeout_seconds` on the flow.

### Counting Tokens Before a Request

With [`count_tokens_before_request=True`](../agent.md#usage-limits), the token count runs in its own task ahead of each model request task, configured by `model_task_config`. It's keyed on the same inputs as the model request, so a retried flow run loads the recorded count instead of calling the provider again.

### Suspended Turns and Background Mode

When a provider pauses a model turn mid-flight (Anthropic `pause_turn`) or runs it as a server-side job that's polled until it's ready ([OpenAI background mode](../models/openai.md#background-mode)), each segment runs in a separate model request task. The suspended [`ModelResponse`][pydantic_ai.messages.ModelResponse] and background job ID are checkpointed between segments, while the final response is merged and usage is recorded once. A [`message_history`](../message-history.md) ending in a suspended response is passed to the first task. Size `timeout_seconds` in [Task Configuration](#task-configuration) for one provider round trip. If an error abandons a suspended job, its provider teardown runs in a dedicated cancellation task. Prefect has no durable timer (a suspended flow run only resumes when something resumes it), so the wait between polls is a plain sleep in flow code: the flow run's process has to stay up for the whole wait, and a retried flow run sleeps again through the waits it already did. [Batched requests](../batch.md#durable-execution) work the same way: submitting a request and each check on its batch are separate tasks, and the waits between checks are plain sleeps. To wait out a long batch without holding a process, end the run with a [`PendingModelResponse`](../batch.md#ending-a-run-while-it-waits) and schedule the next flow run yourself.

### Waiting for approvals and answers

A [`HandleDeferredToolCalls`](../capabilities/handle-deferred-tool-calls.md#a-handler-that-takes-a-token) handler that takes a resume token, and Pydantic AI Harness's [`AskUser`](ask-user.md), get an answer on a deferred tool call without ending the run, through [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event]. Under `PrefectDurability`, in flow code, the answer is a flow run input stored in the Prefect API, so an answer sent while the flow's process is down is kept, and a retried flow run finds it without asking again.

Prefect has no durable timer for this, so the wait holds the flow run's process: the flow polls the Prefect API for the answer every two seconds for as long as the wait lasts, however long a person takes, as it does for [the waits between polls of a background response](#suspended-turns-and-background-mode). If the process dies, the flow run doesn't recover by itself: give the flow `retries=`, or retry it from a deployment or an automation, and the retried flow run picks up the recorded waits.

- **The token names the flow run**: it's `<flow run ID>:<event key>`, where the event key is a UUID a `{agent}__external_event.{name}` task draws for each wait (`{agent}` is the agent's name, and `{name}` the wait's: the `name` of `HandleDeferredToolCalls`, `'deferred_tool_calls'` by default, or `'ask_user_question'` for `AskUser`), so a token for an earlier wait never resolves a later one. The task is cached per run, agent and wait name in the order the run makes its waits, as the other tasks are.
- **The handler runs in a `{agent}__external_event.{name}.ask` task**, in the flow's process, with the run's own [`RunContext`][pydantic_ai.tools.RunContext]. The task's result is cached, so a retried flow run doesn't call it again, and an answer it returns in place is reused. It takes the default [task configuration](#task-configuration), so Prefect doesn't retry it when it fails, but a task that was running when the process died runs again when the flow is retried: keep it quick and idempotent, for example by keying the message it sends on the token.
- **The answer is a flow run input**: [`resolve_external_event(token, payload)`][pydantic_ai.durable_exec.prefect.resolve_external_event] creates it on the flow run under a key of the wait's own, and [`fail_external_event(token, reason)`][pydantic_ai.durable_exec.prefect.fail_external_event] ends the wait without an answer. Both are `async`, and work from any process that can reach the Prefect API the flow run uses, such as the endpoint your approval UI posts to. The flow looks for the input every two seconds. Prefect keeps one input per key, so the first resolution ends the wait, and a later one has no effect. An input stored under the wait's key by anything else, such as the `DeferredToolResults` JSON stored with a plain `create_flow_run_input`, ends the wait with an [`ExternalEventError`][pydantic_ai.external_events.ExternalEventError] instead of an answer.
- **The outcome is cached in a `{agent}__external_event.{name}.receive` task**, so a retried flow run acts on what the first attempt did: an answer that arrives after the wait timed out doesn't turn the first attempt's denial into an approval on retry. A process that died while polling leaves no cached outcome, and the retried flow run polls again.
- **A `timeout` is a deadline the key task records**: a retried flow run keeps the deadline the wait started with, and may find it has already passed. An input created after the deadline counts as too late, even when the flow only looks after it, as a flow retried after its process died mid-wait does. The deadline is measured by the flow process's clock and an input's creation time by the Prefect server's, so keep the two in sync: a difference between them moves the cutoff by that much. When it passes, the wait raises `ExternalEventError`, and `HandleDeferredToolCalls` denies the pending calls. Without a `timeout`, the flow polls until the input arrives, or until Prefect's own flow `timeout_seconds` ends the flow run.

The event key is in the flow's task results and isn't a secret: anyone who can create flow run inputs on the Prefect API can resolve the wait without going through your approval endpoint, so protect the API as you would the flows themselves, and authorize the approver in your endpoint.

!!! warning "Compatibility impact: cached wait tasks"
    A wait adds three cached tasks to the flow (the key, the handler's answer and the outcome), or two when the handler answers in place, and their names include the wait's `name`. Changing a wait's `name`, or adding or removing a wait, changes the tasks a retried flow run looks for, so let in-flight flow runs finish before deploying the change.

Waiting from inside a task, such as an MCP tool call, isn't possible: the wait has to be made by the flow, so `wait_for_external_event` raises a `UserError` there.

### Toolsets at Runtime

Pass every executing toolset that needs durable wrapping to the agent constructor so its tasks are registered before the flow runs. This includes [`DynamicToolset`][pydantic_ai.toolsets.DynamicToolset]: give it an explicit `id` and pass it to `Agent(toolsets=[...])`. The [`@agent.toolset`][pydantic_ai.agent.Agent.toolset] decorator registers after the engine's durable units were created, so under [`PrefectDurability`][pydantic_ai.durable_exec.prefect.PrefectDurability] using it inside a flow raises a `UserError`. The deprecated `PrefectAgent` doesn't run this check: inside a flow it runs the task-wrapped toolset list frozen at wrap time, so a toolset registered that late is silently left out of the run.

Additional toolsets can be passed per run via `agent.run(toolsets=...)`, but only toolsets that don't need durable wrapping are supported: non-executing toolsets like [`ExternalToolset`][pydantic_ai.toolsets.ExternalToolset], whose tools are executed outside the agent run, and [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset]s whose tools all opt out of task wrapping with `metadata={'prefect': False}`, or are async and set [`durable=False`](../durable_execution/overview.md#running-a-tool-outside-the-durable-unit). Other executing toolsets ([`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset] and [`MCPToolset`][pydantic_ai.mcp.MCPToolset]) and dynamic toolsets passed at runtime raise a `UserError`.

Toolsets swapped in with [`agent.override(toolsets=...)`][pydantic_ai.agent.AbstractAgent.override] inside a flow are held to the same rule, as they also arrive after the agent's tasks were registered. A toolset added at runtime also cannot reuse the `id` of one the agent was constructed with, as the `id` is what identifies which registered toolset's task a tool call is dispatched to.

## Task Configuration

You can customize Prefect task behavior, such as retries and timeouts, by passing [`TaskConfig`][pydantic_ai.durable_exec.prefect.TaskConfig] objects to the [`PrefectDurability`][pydantic_ai.durable_exec.prefect.PrefectDurability] constructor:

- `mcp_task_config`: Configuration for MCP server communication tasks
- `model_task_config`: Configuration for model request tasks
- `event_stream_handler_task_config`: Configuration for event stream handler tasks
- `tool_task_config`: Default configuration for all tool calls (per-tool overrides go on the tool's `'prefect'` metadata — see [Tool Wrapping](#tool-wrapping) above)

Available `TaskConfig` options:

- `retries`: Maximum number of retries for the task (default: `0`)
- `retry_delay_seconds`: Delay between retries in seconds (can be a single value or list for exponential backoff, default: `1.0`)
- `timeout_seconds`: Maximum time in seconds for the task to complete
- `cache_policy`: Custom Prefect cache policy for the task
- `persist_result`: Whether to persist the task result
- `result_storage`: Prefect result storage for the task (e.g., `'s3-bucket/my-storage'` or a `WritableFileSystem` block)
- `log_prints`: Whether to log print statements from the task (default: `False`)

Example:

```python {title="prefect_durability_task_config.py" test="skip - runs a Prefect flow, which starts a Prefect server"}
from prefect import flow

from pydantic_ai import Agent
from pydantic_ai_harness.prefect import PrefectDurability, TaskConfig

agent = Agent(
    '{{ openai:medium }}',
    instructions="You're an expert in geography.",
    name='geography',
    capabilities=[
        PrefectDurability(
            model_task_config=TaskConfig(
                retries=3,
                retry_delay_seconds=[1.0, 2.0, 4.0],  # Exponential backoff
                timeout_seconds=30.0,
            ),
        ),
    ],
)


@flow  # (1)!
async def main():
    result = await agent.run('What is the capital of France?')
    print(result.output)
    #> Paris
```

1. The task configuration only applies inside a Prefect flow. Outside one, the agent runs its model requests directly, without Prefect tasks.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

### Retry Considerations

Pydantic AI and provider API clients have their own retry logic. When using Prefect, you may want to:

* Disable [transport retries](../retries.md#transport-retries) in Pydantic AI
* Turn off your provider API client's retry logic by setting [`ModelSettings['max_retries']`](../retries.md#setting-the-sdk-retry-count-per-request) to `0`, so Prefect is the [one retry owner](../retries.md#choosing-one-retry-owner)
* Rely on Prefect's task-level retry configuration for consistency

This prevents requests from being retried multiple times at different layers. The layers *multiply*: see [Retry multiplication](../retries.md#retry-multiplication) for the arithmetic.

Whatever `retries` says, a task isn't retried when it fails with an error a retry can't fix: a [`UserError`][pydantic_ai.exceptions.UserError], `PydanticUserError`, [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior], [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded], [`SuspendedResponseExpired`][pydantic_ai.exceptions.SuspendedResponseExpired], `WorkspaceTimeoutError`, `WorkspaceOutputLimitError`, `WorkspaceReadOnlyError` or `WorkspaceUnavailableError`, or a subclass of one of them. The same goes for an [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning] raised for a `fallback_on` that names it, and for a [`FallbackExceptionGroup`][pydantic_ai.exceptions.FallbackExceptionGroup] whose every error is one a retry can't fix. A fallback chain that ran into rate limits or outages is still retried.

Prefect doesn't wait the delay a model error asks for in its [`retry_after`][pydantic_ai.exceptions.ModelAPIError.retry_after] (read from a provider's `Retry-After` header, for example), unlike [Temporal](temporal.md#activity-retries) and [DBOS](dbos.md#step-retries). A task's retry delay comes from its `retry_delay_seconds`, and Prefect has no way to set it for one failure, nor a durable timer to wait it with: a task waiting to retry sleeps in the flow's process. So a model request task is retried after `retry_delay_seconds` whatever the provider asked for. Size `retry_delay_seconds` for your provider's rate limits, or give the model request task no retries and let a [fallback model](../capabilities/model-fallback.md) take over.

## Run and Conversation IDs

In a Prefect flow, `PrefectDurability` assigns each logical run without an explicit
[`run_id`][pydantic_ai.tools.RunContext.run_id] a cached, opaque UUIDv4. If no conversation ID is
supplied or inherited from message history, it derives one from that run ID. The cached result must
remain available across retries and workers; losing or refreshing it creates a new ID and can
re-execute tasks keyed by the run ID. Generating a default ID adds one cached Prefect task per run;
explicit run IDs bypass it.

The default-ID task uses the enclosing flow's result storage, or Prefect's configured default
storage. For workers on different machines, configure shared storage on the flow with
`@flow(result_storage='s3-bucket/my-storage')`, or set `PREFECT_RESULTS_DEFAULT_STORAGE_BLOCK` in
every worker environment. A shared mounted directory configured through
`PREFECT_RESULTS_LOCAL_STORAGE_PATH` also works. See Prefect's
[result storage configuration](https://docs.prefect.io/v3/advanced/results#result-storage).
The model and tool `TaskConfig.result_storage` overrides configure those tasks only; they do not
configure the default-ID task.

Run identity uses only these [projected inputs](#caching-and-idempotency):

- The [`PrefectDurability`][pydantic_ai.durable_exec.prefect.PrefectDurability] name (`name=`), which
  defaults to the agent name.
- The prompt and message history.
- The incoming history's ordered `(run_id, conversation_id)` pairs and any supplied conversation ID.
- The dependencies and effective static agent, spec and run metadata.

Keep incoming IDs stable across retries. Calls with identical projected inputs get distinct IDs by
call order, so reordering them across a retry can associate results with different calls.
Non-serializable dependency and metadata values, and values returned by metadata callbacks, are
excluded.

Other run arguments, including `model=`, `instructions=`, `output_type=`, `model_settings=` and
`toolsets=`, do not distinguish default IDs. Pass distinct, retry-stable `run_id=` values for calls
that can reorder and differ only in excluded arguments or values, such as calls sending the same
prompt to different models.

!!! warning "Default ID format migration"

    Cached random UUIDs replace the earlier `<flow run id>:<arrival counter>` defaults for every run
    using `PrefectDurability`, including sequential runs. The default `conversation_id` derived from
    each run ID changes with it. Treat these defaults as opaque identifiers; pass `run_id=` and
    `conversation_id=` explicitly if your application requires a particular format or existing
    externally stored IDs.

    If stored records or durable capability/workspace tasks must retain their current IDs, let in-flight
    flows finish before upgrading. Retrying across the upgrade recomputes defaults and can re-execute
    tasks keyed by those IDs. Model and tool caches keep their existing input projection for that change.
    Explicit IDs, conversation IDs inherited from message history, and execution outside a flow keep their
    existing behavior.

## Caching and Idempotency

Prefect 3.0 provides built-in caching and transactional semantics. A task whose result is already recorded under the same cache key loads that result instead of re-executing, so a retried flow run replays the model requests and tool calls that completed. A task interrupted before its result was recorded runs again, even if its external side effect already happened, so side-effecting tools should be idempotent (for example, by passing an idempotency key to the external service).

!!! warning "Message cache keys changed"
    Cache keys now treat an integral `audio_seconds` as equal to the same integer (`audio_seconds=0` and `0.0`), and project a media item by its public `media_type` and `identifier` rather than its private fields. Two kinds of task input therefore key differently, so a task holding one misses its cache once after upgrading and runs again: a media item ([`ImageUrl`][pydantic_ai.messages.ImageUrl], [`AudioUrl`][pydantic_ai.messages.AudioUrl], [`VideoUrl`][pydantic_ai.messages.VideoUrl], [`DocumentUrl`][pydantic_ai.messages.DocumentUrl] or [`UploadedFile`][pydantic_ai.messages.UploadedFile]) created without an explicit `media_type` or without an explicit `identifier`, either directly or in the message history the task keys on; and a message whose usage holds an integral-float `audio_seconds`, such as one loaded from JSON. Let in-flight flows with such inputs finish before upgrading. Other tasks keep their keys. No manual cache deletion is required.

!!! warning "Dynamic-tool cache keys changed"
    Dynamic-tool task keys now include the prepared tool definition. Existing cached results for dynamic tools will miss once after upgrading and recompute. The discovery, argument-validation and tool-call tasks of a dynamic toolset listed under a prefix or rename also key on those prefixes and renames, and miss once after upgrading in the same way. No manual cache deletion is required; subsequent calls reuse the new value-addressed keys.

!!! warning "Binary cache keys changed"
    Task keys now hash `bytes` and `bytearray` values that aren't valid UTF-8, such as an image in the message history, by value. A task whose inputs hold such a value directly, as a dict value, or in a list, tuple or dataclass misses once after upgrading and runs again, as does one whose dependencies, `metadata`, `validation_context` or tool definition hold it in a Pydantic model that Prefect can't hash, for example because it also holds a lock. Ordinary dictionary keys starting with `__pydantic_ai_binary__` are escaped to keep those inputs distinct from the internal binary encoding; tasks with such keys also miss once, even if their values are only text. Let in-flight flows with either kind of affected input finish before upgrading. Other tasks with only text or UTF-8 bytes keep their keys. No manual cache deletion is required.

!!! warning "Model request cache keys after a server-side compaction changed"
    A model request task whose history holds a [compaction the provider did on its side](../capabilities/compaction.md#provider-native-compaction) is now given only the history from the compaction on, and keys on that. Such a task misses once after upgrading and sends its request again. Let in-flight flows that compact this way finish before upgrading. First-attempt model request tasks without such a compaction keep their keys. No manual cache deletion is required.

!!! warning "Model request cache keys for later attempts changed"
    A model request task for an attempt after the first in a request step — a same-model [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest], a [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] move, or any other retry — now keys on the attempt number, so a flow run started before the upgrade that makes a later attempt misses its recorded task once and sends that request again instead of replaying the rejected response. First attempts keep their keys. Let in-flight flows that retry a request step finish before upgrading if re-execution matters to you. No manual cache deletion is required.

!!! warning "`Tool` instance cache keys changed"
    A [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset] now applies its `strict`, `include_return_schema`, `sequential=True` and `defer_loading=True` to the [`Tool`][pydantic_ai.tools.Tool] instances it holds, and model request and tool call tasks key on the tool definitions those values are part of. A flow retried across the upgrade re-executes the model requests and tool calls of runs holding such a tool, which can repeat their external effects, and under `defer_loading=True` the retried run hides those tools until tool search reveals them. Let in-flight flows holding such tools finish before upgrading. No manual cache deletion is required.

!!! warning "Content item cache keys changed"
    Task keys now include the type of a content item: a file item ([`ImageUrl`][pydantic_ai.messages.ImageUrl], [`AudioUrl`][pydantic_ai.messages.AudioUrl], [`VideoUrl`][pydantic_ai.messages.VideoUrl], [`DocumentUrl`][pydantic_ai.messages.DocumentUrl], [`BinaryContent`][pydantic_ai.messages.BinaryContent] or [`UploadedFile`][pydantic_ai.messages.UploadedFile]), a [`TextContent`][pydantic_ai.messages.TextContent] or [`StructuredContent`][pydantic_ai.messages.StructuredContent], or a [`CachePoint`][pydantic_ai.messages.CachePoint]. A dictionary with the same fields no longer shares its key. A task whose inputs hold such an item, directly or in the message history a model request or tool call task keys on, misses once after upgrading and runs again, which can repeat its external effects. Let in-flight flows with such inputs finish before upgrading. Other tasks keep their keys. No manual cache deletion is required.

!!! warning "Token count cache keys changed"
    A token count now gets the settings a capability adds with [`resolve_model_settings()`](../durable_execution/overview.md#credentials), so its task keys on those settings, or runs without a cache, as a [model request task does](#caching-and-idempotency). A flow retried across the upgrade counts again. A token count no capability adds settings to keeps its key. No manual cache deletion is required.

!!! warning "Streamed responses `ModelFallback` rejects"
    With [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] and a response handler in `fallback_on`, a streamed response the handlers reject now makes another attempt instead of being accepted, which runs another model request task. A flow retried across the upgrade that streams with such a `ModelFallback` can therefore run that task and end with another model's answer. Let in-flight flows that stream with such a `ModelFallback` finish before upgrading.

* **Task inputs**: A model request's messages, settings and parameters, plus its attempt number for an attempt after the first in its request step (so a same-model retry runs the model again instead of replaying the response it rejected); a tool call's name, arguments, definition and [`tool_call_id`][pydantic_ai.tools.RunContext.tool_call_id] (so two parallel calls to the same tool with the same arguments each execute); the prefixes and renames a dynamic toolset is listed under (so one dynamic toolset under two prefixes keeps a result per prefix); and the run state the task's work can depend on: dependencies, [`metadata`][pydantic_ai.tools.RunContext.metadata], [`validation_context`][pydantic_ai.tools.RunContext.validation_context], the prompt, and the message history.

Model and tool task cache keys deliberately leave out per-run identifiers like [`run_id`][pydantic_ai.tools.RunContext.run_id] and [`conversation_id`][pydantic_ai.tools.RunContext.conversation_id], and message timestamps, so identical inputs can reuse results across agent runs in the same flow. A run with a [`timeout=`](#run-timeouts) is the exception: its tool tasks key on the run's [`deadline`][pydantic_ai.tools.RunContext.deadline], so a tool that sizes its work to the time left doesn't replay a result computed under a different budget. A run with a [`user_id`][pydantic_ai.tools.RunContext.user_id] is another: its tool tasks key on it, so one user's result isn't replayed for another. A flow retry keeps the deadline, so its tool results still replay. The default cache policy does include the Prefect flow run ID, so a separate flow run has its own cache scope and executes its tasks afresh.

Settings a capability adds with [`resolve_model_settings()`](../durable_execution/overview.md#credentials) are resolved in the flow, just before the task of a model request, token count or native compaction, because Prefect computes the task's cache key before the task runs. The task gets them without taking them as a parameter, so Prefect never records them, and two nested runs whose inputs are the same but whose enclosing runs add different settings each send their own request. Settings with a credential-shaped `extra_headers` name (`Authorization`, `Proxy-Authorization`, `Cookie`, or a name ending in `-key`, `-token` or `-secret`) aren't keyed at all, as Prefect persists the key and a digest of a low-entropy credential could be guessed back: that request's task runs without a cache, so a retried flow sends it again. Other settings are keyed on a SHA-256 digest of them; if they hold a value that isn't plain JSON, like an HTTP client, a callable or bytes, they can't be digested, so that request's task runs without a cache too, and a `UserWarning` says so once per process. A request no capability added settings to keeps its key. A cached request is replayed without being sent, but the hook is still called for its key. A custom `cache_policy` that doesn't build on `DEFAULT_PYDANTIC_AI_CACHE_POLICY` doesn't key on the digest. To keep a credentialed request cached, set the credential on the provider's HTTP client or auth layer instead.

**Note**: For user dependencies, `metadata` and `validation_context` to be included in cache keys, they must be serializable (e.g., Pydantic models or basic Python types). Non-serializable values are automatically excluded from cache computation.

## Telemetry

`PrefectDurability` emits no spans of its own. Pydantic AI's agent run, model request, and tool spans come from core, and Prefect records the flow and task runs. The integration is the one in [`pydantic_ai.durable_exec.prefect`](https://github.com/pydantic/pydantic-ai/tree/main/pydantic_ai_slim/pydantic_ai/durable_exec/prefect/), re-exported here.

## Observability with Prefect and Logfire

Prefect provides a built-in UI for monitoring flow runs, task executions, and failures. You can:

* View real-time flow run status
* Debug failures with full stack traces
* Set up alerts and notifications

To access the Prefect UI, you can either:

1. Use [Prefect Cloud](https://www.prefect.io/cloud) (managed service)
2. Run a local [Prefect server](https://docs.prefect.io/v3/how-to-guides/self-hosted/server-cli) with `prefect server start`

Run `uvx logfire-cli wizard --task pydantic-ai` once to [set up Pydantic Logfire](../logfire.md#using-logfire) for detailed observability. When using both Prefect and Logfire, you'll get complementary views:

* **Prefect**: Workflow-level orchestration, task status, and retry history
* **Logfire**: Fine-grained tracing of agent runs, model requests, and tool invocations

When using Logfire with Prefect, you can enable distributed tracing to see spans for your Prefect runs included with your agent runs, model requests, and tool invocations.

For more information about Prefect monitoring, see the [Prefect documentation](https://docs.prefect.io/).

## Deployments and Scheduling

To deploy and schedule a Prefect-durable agent, wrap it in a Prefect flow and use the flow's [`serve()`](https://docs.prefect.io/v3/how-to-guides/deployments/create-deployments#create-a-deployment-with-serve) or [`deploy()`](https://docs.prefect.io/v3/how-to-guides/deployments/deploy-via-python) methods:

```python {title="serve_agent.py" test="skip - serves a Prefect deployment, which runs until stopped"}
from prefect import flow

from pydantic_ai import Agent
from pydantic_ai_harness.prefect import PrefectDurability


@flow
async def daily_report_flow(user_prompt: str):
    """Generate a daily report using the agent."""
    agent = Agent(  # (1)!
        '{{ openai:medium }}',
        name='daily_report_agent',
        instructions='Generate a daily summary report.',
        capabilities=[PrefectDurability()],
    )

    result = await agent.run(user_prompt)
    return result.output


# Serve the flow with a daily schedule
if __name__ == '__main__':
    daily_report_flow.serve(
        name='daily-report-deployment',
        cron='0 9 * * *',  # Run daily at 9am
        parameters={'user_prompt': "Generate today's report"},
        tags=['production', 'reports'],
    )
```

1. Each flow run executes in an isolated process, and all inputs and dependencies must be serializable. Because Agent instances cannot be serialized, instantiate the agent inside the flow rather than at the module level.

The `serve()` method accepts scheduling options:

- **`cron`**: Cron schedule string (e.g., `'0 9 * * *'` for daily at 9am)
- **`interval`**: Schedule interval in seconds or as a timedelta
- **`rrule`**: iCalendar RRule schedule string

For production deployments with Docker, Kubernetes, or other infrastructure, use the flow's [`deploy()`](https://docs.prefect.io/v3/how-to-guides/deployments/deploy-via-python) method. See the [Prefect deployment documentation](https://docs.prefect.io/v3/how-to-guides/deployments/create-deployments) for more information.
