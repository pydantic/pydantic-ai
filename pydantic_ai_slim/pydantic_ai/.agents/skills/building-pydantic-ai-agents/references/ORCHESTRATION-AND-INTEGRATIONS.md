# Orchestration and Integrations

Read this file when the user wants multi-agent coordination, graphs, direct model calls, A2A, durable execution, embeddings, image generation, transcription, evals, or third-party integrations.

## Coordinate Multiple Agents

Before splitting work across agents, check [Choosing How Many Agents](./ARCHITECTURE.md#choosing-how-many-agents): several agents reading the same input usually belong in one agent with a combined `output_type`.

Use agent delegation when one agent should call another and return the result.

```python
from pydantic_ai import Agent, RunContext

parent = Agent('openai:gpt-5.2', name='parent_agent')
researcher = Agent('openai:gpt-5.2', name='researcher_agent', output_type=str)


@parent.tool
async def research(ctx: RunContext, topic: str) -> str:
    result = await researcher.run(f'Research: {topic}', usage=ctx.usage)
    return result.output
```

Delegating tools and output functions must be `async def` and use `await delegate.run(...)`; never call
`run_sync()` or `run_stream_sync()` inside them. The parent may still use `run_sync()` at the application boundary.

Under durable execution, `usage=ctx.usage` reliably charges the delegate's usage to the parent run only from some tools, such as Temporal and DBOS child workflows; see [Use Durable Execution](#use-durable-execution).

Text the parent's model writes for the delegate (the `topic` above) is model-authored, not the user's or the
application's. When the delegate needs the user's own words, add them to the delegate's prompt yourself from
`ctx.prompt`, labelled as the user's, rather than relying on the parent's paraphrase. `ctx.prompt` is the parent run's
user prompt: a `str`, a list of content parts, or `None` when the run continues from `message_history`. Word the
parent's guidance as coming from the parent ("The parent agent asks you to research ..."). Label each with a tag
registered once at module level (`pydantic_ai.framing.register_tag('user_request')` and
`register_tag('parent_request')`) and render it with `wrap(tag, body)`, not an f-string, so neither can close the
other's frame or forge `<system>`; when `ctx.prompt` is a list, `wrap` its `str` parts and pass the other parts
through unchanged. Keep both, like any other run-time text, out of the delegate's `instructions=` and system prompt,
which are the application's voice: a delegate that treats whatever the parent model wrote as the application's rules
also inherits anything the parent was talked into.

Good split:

- delegation via tools when the parent keeps control
- output functions or programmatic hand-off when control should move elsewhere

In a programmatic hand-off, the first agent returns a typed result, application code makes the decision, and the next agent gets the decision as data, not the first agent's raw text:

```python
from typing import Literal

from pydantic import BaseModel, Field

from pydantic_ai import Agent


class Triage(BaseModel):
    category: Literal['refund', 'bug', 'question']
    order_id: str | None = Field(default=None, min_length=1)
    amount: float | None = Field(default=None, gt=0)


triage_agent = Agent('openai:gpt-5.2', name='triage_agent', output_type=Triage)
reply_agent = Agent(
    'openai:gpt-5.2',
    name='reply_agent',
    instructions='Write the reply to the customer. Follow the decision you are given; never promise more.',
)


async def handle(message: str) -> str:
    triage = (await triage_agent.run(message)).output
    # the decision is code, not a model call; a missing amount or order goes to a person
    approved = (
        triage.category == 'refund'
        and triage.order_id is not None
        and triage.amount is not None
        and triage.amount <= 50
    )
    decision = 'approved' if approved else 'sent to a person for review'
    order = f' for order {triage.order_id}' if triage.order_id else ''
    prompt = f'Decision: the {triage.category} request{order} was {decision}.\n\nCustomer message:\n{message}'
    return (await reply_agent.run(prompt)).output
```

The per-request data goes in the prompt, so the instructions stay the same on every run (see [Configure Prompt Caching Across Providers](./CAPABILITIES-AND-HOOKS.md#configure-prompt-caching-across-providers)). Pass `message_history=` to the next agent only when it should see the first agent's exchange too.

## Build Multi-Step Workflows with Graphs

Use `pydantic_graph` when the workflow is a state machine rather than a single agent loop. Compose graphs with `GraphBuilder` and typed step functions:

```python
from pydantic_graph import GraphBuilder, StepContext

g = GraphBuilder(input_type=int, output_type=int)


@g.step
async def increment(ctx: StepContext[None, None, int]) -> int:
    return ctx.inputs + 1


@g.step
async def double(ctx: StepContext[None, None, int]) -> int:
    return ctx.inputs * 2


g.add(
    g.edge_from(g.start_node).to(increment),
    g.edge_from(increment).to(double),
    g.edge_from(double).to(g.end_node),
)

graph = g.build()
result = graph.run_sync(inputs=3)
```

Use `await graph.run(inputs=...)` from async code.

For `BaseNode` workflows, use `g.add_reachable(RootNode)` to register reachable classes and infer missing outgoing edges.
Configure bridge paths through steps, decisions and joins before discovery. Existing outgoing paths are preserved.
Connect `g.start_node` explicitly. Node instances and constructor arguments still come from application code.
For independent task functions, import the function and call `g.step(imported_function)` at the composition root.
See [the graph guide](https://pydantic.dev/docs/ai/graph/graph/#registering-reachable-nodes) for recursive registration and module-qualified postponed annotations.

A graph does not snapshot its own state (`pydantic_graph.persistence` was removed), so a graph that must survive a crash runs inside a [durable execution](#use-durable-execution) workflow. Graph steps then execute as workflow code, which the engine replays after a crash:

- Call `await graph.run(...)` in the workflow, not `graph.run_sync()`: Temporal's workflow event loop can't run the synchronous entry point.
- Keep step functions deterministic and free of I/O. Run an agent that has a durability capability (`TemporalDurability`, `DBOSDurability`, ...) from a step, so its model requests and tool calls are the durable units; put any other I/O in the engine's own unit (a Temporal activity, a `@DBOS.step`).
- Don't let a join or reducer depend on arrival order, such as `ReduceFirstValue` or a list that later steps treat as ordered, when the steps run in parallel: key the outputs by index. See [Parallel execution in durable workflows](https://pydantic.dev/docs/ai/graph/builder/parallel/#in-durable-workflows).

Use a graph for a fixed multi-step process and a single durable agent when the model decides the steps; for what a crash costs and which engine to pick, see [Production](./PRODUCTION.md#decide-what-a-crash-costs).


## Call the Model Without Using an Agent

Use the direct API when the user wants a single model request without agent orchestration.

```python
from pydantic_ai import ModelRequest
from pydantic_ai.direct import model_request_sync

response = model_request_sync(
    'openai:gpt-5.2',
    [ModelRequest.user_text_prompt('Summarize this in one sentence.')],
)
```

Reach for this when there is no need for tools, retries, or agent loop state.

## Use Durable Execution

Use the durable execution integrations when the run must survive crashes, retries, or long-lived workflows.

Hatchet: attach `HatchetDurability(hatchet)` from `pydantic_ai.durable_exec.hatchet` to the agent at module level, call the agent from a `@hatchet.durable_task`, and pass `durability.workflows` to `hatchet.worker(workflows=[...])` alongside that task. Each model request, MCP call and tool call is a child task; configure them with `task_config`, `model_task_config` and `toolset_task_config`, or a tool's `'hatchet'` metadata for run options. `event_stream=True` publishes the run's events to a durable stream that `durability.stream_agent_events(workflow_run_id)` reads. See [Hatchet](https://pydantic.dev/docs/ai/capabilities/durable_execution/hatchet/).

Which capabilities and run features each engine supports, limits or refuses is in the [compatibility tables](https://pydantic.dev/docs/ai/capabilities/durable_execution/compatibility/), which each engine's tests check: prefer them over the per-engine notes below when they disagree.

Temporal entry points:

- `Agent(..., capabilities=[TemporalDurability(...)])`
- `PydanticAIWorkflow`
- `PydanticAIPlugin`
- `AgentPlugin`

The [overview](https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/) lists every supported engine and the durability capability or integration each one uses. For an engine that isn't listed, build on the stable [durable execution backend builder](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/) (`BaseDurabilityCapability` and `CallableOperationBackend` or `RegisteredOperationBackend` from `pydantic_ai.durable_exec`), which routes each model request and tool call through the engine as its own durable step; an engine that can record a wait for an external event returns its `ExternalEventWaiter` from `BaseDurabilityCapability.external_event_waiter()`, which `wrap_run` installs for each run. Don't wrap a whole `agent.run()` in one engine step: a crash then replays the run from the start, repeating model and tool calls.

To run an async function tool in the workflow code itself rather than in its activity, step or task, on any engine, pass `durable=False` to `@agent.tool`, `Tool(...)`, `@toolset.tool` or `FunctionToolset(...)`, or set `ToolDefinition.durable` in a `prepare` function or `PrepareTools` for tools you don't define. It then re-runs on every replay, so keep it deterministic and I/O-free. An engine's own metadata key (`'temporal'`, `'prefect'`, ...) wins when set; sync, MCP and dynamic-toolset tools raise a `UserError` where the engine wraps the tool (DBOS doesn't check function tools, which it runs in workflow code anyway). See [Running a tool outside the durable unit](https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/#running-a-tool-outside-the-durable-unit).

Under DBOS, plain function tools are workflow code by default, not steps: `DBOSDurability` checkpoints model requests and MCP calls, but not your tools. On recovery the workflow re-runs every tool call from the start and skips only recorded steps, so a database write or payment in a tool repeats. A tool that delegates to another agent needs that agent to have its own `DBOSDurability` with a unique `name`, shouldn't call it from inside a `@DBOS.step`, and is best run as a DBOS child workflow (below), so the nested run gets a history of its own (see [Delegating to Another Agent](https://pydantic.dev/docs/ai/harness/dbos/#delegating-to-another-agent)). Wrap other I/O in a `@DBOS.step` and make writes idempotent with a key built from `DBOS.workflow_id`, `ctx.run_step` and `ctx.tool_call_id`; a crash inside the step still re-runs it. See [DBOS: Tools with Side Effects](https://pydantic.dev/docs/ai/harness/dbos/#tools-with-side-effects).

For human-in-the-loop approval inside the run, see a `HandleDeferredToolCalls` handler that takes a resume token in [Tools Advanced](./TOOLS-ADVANCED.md#require-tool-approval-human-in-the-loop): it waits in process by default, durably on Temporal (`TemporalDurability`; resolve the token with `pydantic_ai.durable_exec.temporal.resolve_external_event(client, token, decision)`, which signals the workflow), DBOS (`DBOSDurability`; resolve with `await pydantic_ai.durable_exec.dbos.resolve_external_event(token, decision)`, which sends the workflow a DBOS message) and AWS Lambda durable functions, and on Prefect (`PrefectDurability`; resolve the token with `await pydantic_ai.durable_exec.prefect.resolve_external_event(token, decision)`, which stores a flow run input) by polling while it holds the flow's process, so a flow that dies mid-wait recovers only through the flow's `retries=`, and on Hatchet (`HatchetDurability`; resolve with `await pydantic_ai.durable_exec.hatchet.resolve_external_event(hatchet, token, decision)`, which pushes a Hatchet event) with the handler as a capability `@durable_operation` (`AskUser`, or a `HandleDeferredToolCalls` given an `id`), since `ask` runs in a child task; Hatchet evicts a waiting durable task, so work the run has running doesn't survive the wait; on other durable engines the engine refuses it with `UserError` (an unrecorded wait could diverge from the journal on replay), so end the run with `DeferredToolRequests` output there.

A realtime session can't be durable: every Pydantic AI and Harness engine, through its durability capability or wrapper agent, raises a `UserError` when `agent.realtime(...).session()`, `answer_webrtc_offer()`, `create_client_secret()` or `hang_up()` is called in the code the engine replays (a workflow, flow or orchestration, an AWS Lambda durable handler, or an Absurd or pgtask task), before the provider is contacted; a durability capability passed per call counts too. Inside an activity, step or task (on the Harness engines, one Pydantic AI runs, such as a tool call's), and outside the workflow, they run as usual (outside, the session isn't durable; inside a unit, a retry re-runs the whole call). Open the session in the call-handling process and start durable work from its tools, using `ctx.tool_call_id` as the workflow ID. See [Realtime deployment: durable execution](https://pydantic.dev/docs/ai/realtime/deployment/#durable-execution).

For runs long enough to approach Temporal's history limit, pass `TemporalDurability(continue_as_new=...)`. Before each model request where Temporal suggests continuing as new, it calls your function with the `RunContext`. The function calls `workflow.continue_as_new()` with everything the workflow's run method needs to resume, typically `None` as the prompt plus `ctx.messages`, `ctx.usage`, and `ctx.usage_limits`, or returns to defer.

To delegate to a nested durable agent under Temporal, run the delegating async function tool as a child workflow with `metadata={'temporal': {'child_workflow': ChildWorkflowConfig(...)}}` (or the same metadata through `SetToolMetadata`). The nested agent's model requests and tool calls then become activities in the child's own history instead of the parent's. List the nested agent in `__pydantic_ai_agents__` too, and register the worker through `PydanticAIPlugin` or `AgentPlugin`: `TemporalDurability.temporal_activities` raises when a tool uses a child workflow, because it would leave the child workflow definition unregistered. On a worker that only runs activities, use `AgentPlugin(agent, register_workflows=False)` so it doesn't also register the child workflow. The metadata must be in place when the worker is configured; tools added with `@agent.tool` count. An exception in the tool body fails the child workflow, like a failed activity. Child workflows aren't supported for sync, dynamic, or MCP tools.

A Temporal or DBOS child-workflow tool returns the usage it adds to `ctx.usage` (such as a delegate run with `usage=ctx.usage`) with its result; the parent adds it to its own usage and checks token and cost limits then. Inside the child, limits see the usage as of its start, and a child that fails returns none. Elsewhere, delegate usage is not reliably carried back to the parent run under durable execution ([#16262](https://github.com/pydantic/pydantic-ai/issues/16262), open): on Temporal a tool's `RunContext` is a copy rebuilt inside the activity, so a delegate run with `usage=ctx.usage` never reaches the parent's `result.usage` or `UsageLimits`. DBOS steps and Prefect tasks pass the live context, so it accrues only while the step or task body runs, not when its recorded result is replayed or cached. There, run the delegating tool as a child workflow, or return the delegate's `result.usage` from the tool, or write it to an external store your `deps` holds a client for (not to `deps` itself, which is also a copy inside a Temporal activity), and add it to the parent's total yourself. The parent's `UsageLimits` won't count usage you add after the fact, so enforce a budget with `usage_limits` on the nested run. See [Temporal: child workflow usage](https://pydantic.dev/docs/ai/harness/temporal/#usage-and-usage-limits).

Under DBOS, use `metadata={'dbos': {'child_workflow': ChildWorkflowConfig(...)}}` (from `pydantic_ai.durable_exec.dbos`, or through `SetToolMetadata`) on an async tool in a `FunctionToolset` with a unique `id`, set before the agent is constructed (not with a later `@agent.tool`). The child's inputs (tool arguments, serialized run context, `deps`) must be serializable.

When a durable engine owns model request retries, set `model_settings={'max_retries': 0}` so the provider SDK doesn't retry inside the durable unit. A model error's `retry_after` (a provider's `Retry-After`) is then waited durably before the engine's next attempt, capped: on Temporal by the retry policy's `maximum_interval`, on DBOS (with `model_step_config` retries) by the step's backoff or a minute, whichever is longer; on Hatchet (with model request task `retries`, engine v0.111.0 or later) by a minute. Prefect applies `retry_delay_seconds` whatever the provider asked for.

`TemporalAgent`, `DBOSAgent`, and `PrefectAgent` are deprecated wrapper agents.

To integrate an engine Pydantic AI doesn't ship, [build a backend](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/) and check it by subclassing `pydantic_ai.durable_exec.conformance.DurableEngineSuite` (or `pydantic_ai_harness.conformance.HarnessDurableEngineSuite`, which adds the Pydantic AI Harness capabilities' cases) and providing its `engine` fixture. Declare each cell that isn't supported in `support`, and set `unlisted = 'pending'` so a case a new release adds doesn't fail CI until you declare it. See [Checking an engine](https://pydantic.dev/docs/ai/capabilities/durable_execution/backends/#checking-an-engine).

For latency-tolerant work at batch prices, add the `BatchModelRequests` capability from `pydantic_ai.capabilities`
(Anthropic, OpenAI Responses and Gemini API models have batch APIs; not through Pydantic AI Gateway) and run the
agent as usual; runs started together in one process share batches, and so do agents and runs given the same
instance. Runs awaited one after another each wait `max_wait` (default 30 seconds) alone and get a batch each, so
start them together, for example with `asyncio.gather`. Don't write a submission or polling loop: a waiting request
suspends the turn through the agent graph's continuation loop, so it works in a plain `agent.run(...)`, and a run
resumed from its message history picks up the same batch. Streamed runs and event stream handlers work, getting each
response's events all at once when its batch result arrives, and each tool turn or output retry is another batch
round trip. For a job that submits and exits, add `PendingModelResponse` to `output_type`: the run ends with it once
the request is submitted, and running the agent again with `result.all_messages()` checks the batch once and
continues or ends pending again; the collecting agent needs `BatchModelRequests` too, or resuming raises
`UserError`, and a model chosen dynamically (e.g. by `SelectModel`) must be passed as `run(model=...)`. A
submit-only script can lower `max_wait` so it doesn't wait for more requests to join the batch. The same works for
OpenAI background mode.

Under durable execution, put the capability on the agent. With Temporal, DBOS or Prefect, submitting and each check
are durable steps and a recovered run continues with the same batch; the waits between checks are durable on
Temporal and DBOS, and plain sleeps on Prefect. Under the Harness's Azure Durable Task engine, submitting and each
check are activities and the waits between them are durable timers, so a recovered run continues with the same batch.
Under the Harness's AWS Lambda, Absurd and pgtask engines, submitting and each check are durable steps, and each wait
between checks suspends the execution until it's over, so no process is held while the batch is processed and a
recovered run doesn't wait again through waits it already did (Lambda rounds waits up to whole seconds). Render
Workflows has no durable timer, so it sleeps in-process between checks and the task must stay up for the whole batch.
Engines build this on `BaseDurabilityCapability.durable_sleep`. Restate and Airflow don't record
batched requests, so recovery submits them again, in a new batch that's billed too. Where an engine can't wait out a long
batch, use `PendingModelResponse` and schedule the next run from the stored history yourself. See
https://pydantic.dev/docs/ai/core-concepts/batch/#durable-execution for each engine's details.

Don't write resubmission logic either: requests a batch didn't run (expired or missing, not cancelled) or that failed
with a rate limit or server error are submitted again automatically, up to `max_resubmissions` (default 2), a check
that fails transiently is retried at the next poll, and a history whose batch the provider no longer has raises
`SuspendedResponseExpired`.

Capability hooks that must behave differently in deterministic workflow code check `ctx.in_durable_context`: `True` inside the durable workflow or flow, `False` in Temporal activities (where Temporal tools run), inside DBOS steps, and outside durable execution. Under DBOS, the hooks around model requests, MCP calls and tool calls run in workflow code and see `True`, even when the call itself (or a `@DBOS.step` the tool calls) runs in a step; only code inside the step sees `False`. Prefect tasks inherit their flow's context, so it is `True` there. Don't detect the engine by module or class name: to adapt to it, read `ctx.durability`, an always-set `RunDurability` (like `ctx.instrumentation`) whose properties say what the engine does with this code: `active`, `replays_code`, `thread_wakeable_loop`, `suspends_by_ending_run`, `runs_function_tools_inline`, `nondeterminism_error_types`, `waits_for_external_events` (the engine records a mid-run wait for an approval or answer; `False` on Render, which refuses it with `UserError`) and `keeps_tasks_across_waits` (`ctx.in_flight` work keeps running while the run waits; `False` on AWS Lambda, Absurd, pgtask and Hatchet, which park a run by ending it), plus `name` and `container_noun` for messages only. Outside a durable workflow or flow, `active` is `False` and the rest are neutral: both wait properties are `True` there, as the run waits in process. `ctx.in_durable_context` only considers the agent's own engine; `ctx.durability.active` also counts one passed to `run(capabilities=...)`.

A capability that can't survive durable replay at all (a live browser, connection or process) overrides `durable_unsupported_reason(self, spec: DurabilityEngineSpec) -> str | None` instead of raising from `for_agent` or `before_run`: return a clause saying why, decided from the capability's options and the spec's fields (never `spec.engine_name`), or `None` (the default). The agent raises a `UserError` naming the capability and engine when an agent is built with a durability capability or a run or `override(capabilities=...)` adds one, before anything binds (deferred capabilities included), and when a run inside the workflow or flow adds it via `run(capabilities=...)`, `override(capabilities=...)`, a capability function or a `DynamicCapability`. The deprecated wrapper agents refuse it the same way.

Pass every executing toolset that needs durable wrapping to the agent constructor. In particular, construct a `DynamicToolset` with an explicit `id` and pass it to `Agent(toolsets=[...])`; the `@agent.toolset` decorator registers after the engine's durable units were created. Toolsets that arrive later — via the decorator, `run(toolsets=...)`, `override(toolsets=...)`, or a per-run capability — are never wrapped for durable execution. Inside a workflow or flow, Temporal and Prefect reject runtime `MCPToolset` and `DynamicToolset` leaves, plus `FunctionToolset` leaves unless every async tool opts out of durable wrapping with `durable=False` (or the engine's own `metadata={'temporal': False}` / `metadata={'prefect': False}`, which takes precedence when set on the tool); DBOS accepts a `FunctionToolset`, whose tools it runs inline either way, but rejects `MCPToolset` and `DynamicToolset`. A custom executing `AbstractToolset` leaf is not recognized by this guard and runs unwrapped, so do not add one at run time. The deprecated wrapper agents don't run this check — inside a workflow or flow they run the toolset list frozen at wrap time, so a toolset registered that late is silently left out. A toolset added at run time also cannot reuse a construction-time toolset's `id`.

Only `MCPToolset` and dynamic toolsets have both their listing and their calls wrapped on all three engines; a `FunctionToolset`'s tool calls are wrapped by Temporal and Prefect, while DBOS runs function tools in workflow code unless they are decorated with `@DBOS.step`. A custom `AbstractToolset` runs its `get_tools`/`call_tool` in workflow/flow code: fine when pure, but if it does I/O, move that I/O into function tools on a `FunctionToolset` (never into an overridden `get_tools`, which no engine wraps; an overridden `call_tool` is wrapped on Temporal and Prefect, which call the toolset's own `call_tool` inside the activity or task, but not on DBOS), or return the toolset from a dynamic toolset or `DynamicCapability`, whose listing and calls are both wrapped by Temporal, DBOS and Prefect.

Engines that register durable units before their workers start (Temporal, DBOS, Hatchet) need capabilities attached at agent construction time. Inside one of their workflows or durable tasks, a per-run `run(capabilities=[...])` capability that only adds hooks, instructions or settings is allowed. One that contributes an executing toolset (anything but an `ExternalToolset`, or a `FunctionToolset` whose tools all opt out with `metadata={'temporal': False}` on Temporal or are async with `durable=False`), declares `@durable_operation` methods, wraps the run's toolsets (`get_wrapper_toolset`), supplies a workspace (`get_workspace`), or chooses or wraps the model (`resolve_model_id`, `get_model`, `get_wrapper_model`) raises a `UserError`. To use a test model with a durable agent built at module level, call `durability.register_model('test', model)` in test setup and select it with `agent.override(model='test')`; on Temporal, enter the override inside the workflow body and run the test worker with `UnsandboxedWorkflowRunner()`. Prefect creates tasks per call, so it has no such registration boundary and accepts a per-run capability that contributes no executing toolset; one that does is still rejected by the runtime-toolset guard.

`override(capabilities=[...])` replaces the agent's capabilities, so build the list from `agent.effective_root_capability.capabilities` to keep the bound durability capability: a list without it, or with it inside another capability, raises a `UserError`. Inside a workflow or flow, the capabilities the list adds follow the same rules as `run(capabilities=[...])`. The deprecated `TemporalAgent` refuses `override(capabilities=...)` inside a workflow. Inside a workflow or flow, the deprecated wrapper agents also refuse a `run(capabilities=[...])` capability that can't run durably at all, such as the harness's `PlaywrightBrowser`, `CDPBrowser`, `Peers` or `IPythonCodeMode`, which they also refuse on the agent they wrap.

A run-time `model=` inside a workflow must be a model-name string or an instance registered in the durability capability's `models=`. An unregistered `Model` instance raises a `UserError`: it can't be serialized into the activity/step/task, and rebuilding it from its `model_id` would build a different model. To build a specific instance inside the durable unit (e.g. per-user credentials from `deps`), pass a string and use a `ResolveModelId` capability.

## Handle MCP Tool Errors

Set `MCPToolset(tool_error_behavior=...)` according to the server error semantics:

- `'retry'` asks the model to correct and retry the call. This is the default.
- `'failed'` reports a completed failed result via `ToolFailed` without consuming retry budget.
- `'error'` propagates the underlying exception to application code.

Structured server error content is serialized as JSON for both `'retry'` and `'failed'`. Protocol and transport errors (as opposed to completed tool errors) stay retryable even under `'failed'`.

## Render MCP Apps in a Frontend

[MCP Apps](https://modelcontextprotocol.io/extensions/apps/overview) are HTML pages a server attaches to tools. `MCPToolset` needs no setup: a call to a tool with `_meta.ui.resourceUri` keeps an `MCPAppToolResult` in `ToolReturnPart.metadata['mcp_app']` (resource URI, tool input, full result, toolset `id`), which the model never sees. The AG-UI adapter sends it as an `mcp-apps` activity, the Vercel AI adapter as a `data-mcp-apps` chunk, unless the tool's `ui_visibility` isn't `'public'`, since the record holds the full result. Read the page with `read_resource_for_app(uri)`, which returns the MCP result as is, keeping the MIME type and `_meta.ui` (CSP, permissions).

Relay the page's requests with `call_tool_for_app(name, arguments)` (app-visible tools only, `isError` results returned, no `process_tool_call`) and `read_resource_for_app(uri)` (any resource); both return the MCP wire result to send back as is. Use one `MCPToolset` per server.

## Read MCP Tool Result Metadata and Audience

`MCPToolset` filters MCP content blocks by `annotations.audience` and preserves `_meta` without sending either to the model:

- Blocks with no `audience` or with `'assistant'` in `audience` become the model-visible return value. Blocks restricted to `'user'` only are withheld from the model and preserved for application code; blocks with `audience == []` are omitted from both. When every block is excluded and no `structuredContent` was returned, the model receives `[]`.
- When application `_meta` (protocol-reserved and FastMCP-internal keys are ignored) or user-only blocks are present, `direct_call_tool` returns a `ToolReturn` carrying an opaque metadata record (merged with `'mcp_app'` on MCP Apps tools); plain results keep returning the bare mapped value. `process_tool_call` hooks and `WrapperToolset` wrappers receive that same `ToolReturn`, so check `isinstance(result, ToolReturn)` before inspecting or editing `result.return_value`.
- Read the typed `MCPToolResultMetadata` (`meta`, `content_meta`, `user_content`) with `get_mcp_tool_result_metadata(part_or_result)` — it returns the same typed values in-process and after `ModelMessagesTypeAdapter` or durable-execution JSON round-trips.

## Use Embeddings for RAG

Use `Embedder(...)` for query/document embeddings when the user is building retrieval or semantic search.

```python
from pydantic_ai import Embedder

embedder = Embedder('openai:text-embedding-3-small')
```

## Generate Images

Use `ImageGenerator(...)` when the application, rather than an agent, decides that an image should be created or edited.

```python
from pydantic_ai import ImageGenerator

generator = ImageGenerator('openai:gpt-image-2')
result = generator.generate_sync('A watercolor map of a floating city.')
image_bytes = result.image.data
```

Use `await generator.generate(...)` from async code. `result.image` is the first generated image as a `BinaryImage`; use `result.images` when you asked for several or need per-image metadata such as `revised_prompt`.

`ImageGenerationSettings` carries only the portable settings — `dimensions`, `aspect_ratio`, `extra_headers`, `extra_body`. Everything else, including image count, quality, output format, and background, is provider-prefixed on `OpenAIImageGenerationSettings`, `GoogleImageGenerationSettings`, or `XaiImageGenerationSettings`.

Pass reference images through `images=[...]` to edit or transform them. A provider content block raises `ContentFilterError` instead of returning an empty result, so a rejected prompt can be retried explicitly.

When the agent rather than the application should decide, use the `ImageGeneration` capability with `fallback_image_model='openai:gpt-image-2'` (or an `ImageGenerationModel`; an `ImageGenerator` goes on `local`), which calls the direct image model as a tool when the conversational model has no native image generation.

The image such a run generates is in its message history, not in `result.output`: a local fallback returns it from the `generate_image` tool call (`ToolReturnPart.files`), and the native tool puts it in that response's `ModelResponse.images`. `output_type=BinaryImage` requires the agent's model itself to support image output, and the output is then that model's own image, even beside `native=False`, not the fallback's.

## Transcribe Audio

Use `Transcriber(...)` for batch speech-to-text: one request per clip, audio in and text out. It's the way to handle voice input for an agent whose model doesn't take audio; for live voice conversations, use realtime instead.

```python
from pathlib import Path

from pydantic_ai import BinaryContent, Transcriber

transcriber = Transcriber('openai:gpt-transcribe', settings={'languages': ['en']})
result = transcriber.transcribe_sync(BinaryContent.from_path(Path('voice-message.ogg')))
text = result.text
```

Use `await transcriber.transcribe(...)` from async code. Built-in providers: `openai:`, `azure:`, `groq:`, `elevenlabs:`, `deepgram:`, `cohere:`, and `fishaudio:` (plus `gateway/openai:` and `gateway/groq:`, or any OpenAI-compatible provider via `OpenAITranscriptionModel`). Audio input is `AudioUrl`, `VideoUrl`, or `BinaryContent` (including `BinaryAudio`). Providers that support remote URLs (Groq, ElevenLabs, and Deepgram) pass `AudioUrl`/`VideoUrl` directly unless `force_download=True`; OpenAI, Cohere, and Fish Audio always download URL inputs locally.

Shared `TranscriptionSettings` carries `languages` (ISO-639-1 or BCP-47; pass whenever known because detection can guess wrong on short clips), `timestamps` (`True`, `False`, `'word'`, or `'segment'`), `diarize`, `keyterms`, `timeout`, `extra_headers`, `extra_body`, and `extra_query`; provider-specific options live on `<Provider>TranscriptionSettings` (e.g. `OpenAITranscriptionSettings`, `DeepgramTranscriptionSettings`, `ElevenLabsTranscriptionSettings`, `GroqTranscriptionSettings`, `CohereTranscriptionSettings`, `FishAudioTranscriptionSettings`). Override per-model capability flags (such as multi-language support on a custom Azure deployment) via `profile=` (`TranscriptionModelProfile`). `TranscriptionResult` holds `text`, detected `language`, `timestamps` (`SpeechTimestamp`, including optional `speaker_id`), `usage` (tokens or `audio_seconds`), `provider_details`, and `cost()`, plus `to_speech_part()` to turn it into a `SpeechPart`. Use `TestTranscriptionModel` with `transcriber.override(model=...)` in tests.

## Synthesize Speech

Use `SpeechGenerator(...)` for text-to-speech: text in and audio out, with both batch (`generate()` / `generate_sync()`) and streaming (`generate_stream()` / `generate_stream_sync()`).

```python
from pydantic_ai import SpeechGenerator

generator = SpeechGenerator('openai:gpt-4o-mini-tts')
result = generator.generate_sync('Hello world!', settings={'voice': 'alloy', 'output_format': 'wav'})
part = result.to_speech_part()
```

Built-in providers: `openai:`, `elevenlabs:`, `google:`, `google-cloud:`, and `fishaudio:` (plus `gateway/openai:` and `gateway/google:`). Use `TestSpeechModel` with `generator.override(model=...)` in tests.

## Use LangChain Tools

Third-party integrations to reach for:

- `tool_from_langchain`
- `LangChainToolset`

Use these when the user explicitly wants the LangChain ecosystem instead of native Pydantic AI tools.

## Systematically Verify Agent Behavior with Evals

Use `pydantic_evals` when the user wants repeatable evaluation datasets and evaluators rather than ad hoc tests.

Common entry points:

- `Case`
- `Dataset`
- evaluator classes from `pydantic_evals.evaluators`, or plain functions taking an `EvaluatorContext` for checks without parameters (saved to dataset files under the function's name, so pass them in `custom_evaluator_types` to load)

`LLMJudge` grades an output against one rubric per request and records the judge's reason. When the user
wants typed answers instead, or several measures of the same output, reach for `StructuredJudge`: it takes
one question (`StructuredJudge('Is the reply polite?', output_type=bool)`, where `output_type` can also be a
`Literal`, a string `Enum` or a `float` bounded by its type, such as `Annotated[float, Field(ge=0, le=1)]`),
a mapping of measure name to rubric, or a Pydantic model, dataclass or `TypedDict` whose fields are the
questions, and answers all of them in one request. A confidence the judge reports, as a decision model does,
becomes each answer's reason. The trade is that one failed request loses every measure at once and the
answers can shift, since each question is answered in the presence of the others.

### Compare two versions of a flow

When the question is "is the new version better?", run both versions as two experiments over the same dataset, not as two sets of hand-picked examples. The cases and evaluators stay fixed and only the task changes, so any difference in outcome scores, cost and latency comes from the change. Each report carries per-case scores, `duration` and the automatic `cost` and token metrics (see the [metrics docs](https://pydantic.dev/docs/ai/evals/how-to/metrics-attributes/)):

```python
from pydantic_ai import Agent
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import LLMJudge

dataset = Dataset(
    name='support_replies',
    cases=[Case(name='refund', inputs='I want my money back')],
    evaluators=[LLMJudge(rubric='Polite, and states the refund policy', include_input=True)],
)

old_agent = Agent('openai:gpt-5.2', instructions='Answer support questions.')
new_agent = Agent('openai:gpt-5.2', instructions='Answer support questions. Cite the policy.')


async def run_old(inputs: str) -> str:
    return (await old_agent.run(inputs)).output


async def run_new(inputs: str) -> str:
    return (await new_agent.run(inputs)).output


baseline = dataset.evaluate_sync(run_old, name='old', metadata={'version': 'old'})
candidate = dataset.evaluate_sync(run_new, name='new', metadata={'version': 'new'})
candidate.print(baseline=baseline, include_input=True, include_averages=True)  # per-case and average diffs
```

- Run each case with `repeat=N` when outputs vary, so a single lucky run doesn't decide the comparison. See [multi-run](https://pydantic.dev/docs/ai/evals/how-to/multi-run/).
- With Logfire configured, both experiments show up side by side for [comparison over time](https://pydantic.dev/docs/ai/evals/how-to/logfire-integration/).
- Compare a change to the model, instructions, tools or capabilities the same way: only one thing differs between the two tasks.

### Evaluate a multi-agent flow as one unit

Evaluating each agent on its own misses failures that only appear end to end, such as one event fanning out to several agents whose results conflict or get dropped. Make a case the flow's input (the incoming email, webhook or ticket), make the task run the entire flow, and have evaluators score the final state (the replies sent, tickets created, records changed), not any one agent's output. Return that final state from the task so evaluators and reports can see it. Keep per-agent evals for pinpointing which agent to fix once the end-to-end eval fails; [span-based evaluators](https://pydantic.dev/docs/ai/evals/evaluators/span-based/) can check which agents and tools ran.

### Turn human corrections into cases

Cases that a person corrected, rejected or dismissed are the best labeled data: they are real inputs where the agent was wrong, and the correction is the expected output. Capture them from production as they happen (store the input, the agent's output and the correction), and add them with `dataset.add_case(name=..., inputs=..., expected_output=...)` or by writing `Case`s, then save with `dataset.to_file(...)`. Production inputs often contain personal or confidential data: redact or anonymise them before saving, and only commit the file to version control once it's scrubbed (otherwise keep it in access-controlled storage). A dismissal with no correction can still be a case: set the expectation in a case-specific evaluator. Re-run the dataset on every change so a fixed mistake stays fixed.

### Run a dataset in pytest

To run a dataset in CI, evaluate it in an ordinary pytest test, with its fixtures and parametrization, and call `report.assert_passed()` on the result; it raises an `AssertionError` when an assertion fails or a case errors. This needs no plugin. To also see reports in pytest's terminal summary, mark a test with `pytest.mark.eval(dataset)` instead: the test function is the task, called with each case's inputs, and the test fails when an assertion fails or a case errors. Pass `task_factory=True` when the test needs fixtures and returns the task instead. Enable the plugin with `pytest_plugins = ['pydantic_evals.pytest']` in `conftest.py` or `-p pydantic_evals.pytest`; it doesn't configure Logfire, so configure it in `conftest.py` to send the runs there. See [Pytest integration](https://pydantic.dev/docs/ai/evals/how-to/pytest/).

## Build Custom Toolsets, Models, or Agents

Extensibility entry points:

- `AbstractToolset` / `WrapperToolset`
- `Model` / `WrapperModel`
- `AbstractAgent` / `WrapperAgent`
- `AbstractCapability`

Reach for these only when the built-in primitives are genuinely insufficient.

For bulk model requests without an agent, use `pydantic_ai.direct.model_request_batch()`. To submit in one process and collect in another, use `model.batch_encode()`, `batch_create()`, `batch_status()`, `batch_results()`, `batch_cancel()` and `batch_decode()`, and store the returned `Batch` handle with the requests' settings and parameters.
