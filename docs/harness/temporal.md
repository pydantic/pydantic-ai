---
description: "Make Pydantic AI agents durable with Temporal, running model requests and tool calls as activities so agents recover from crashes and resume long-running work."
---

# Temporal Durability

[Temporal](https://temporal.io) is a popular [durable execution](https://docs.temporal.io/evaluate/understanding-temporal#durable-execution) platform that's natively supported by Pydantic AI.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/temporal/)

Import [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability] and its supporting types from `pydantic_ai_harness.temporal`, and install the `pydantic-ai-harness[temporal]` extra. The code lives in `pydantic_ai.durable_exec.temporal` until Pydantic AI v3, when it moves to the harness. Both paths give the same objects, so imports from `pydantic_ai.durable_exec.temporal` keep working until v3, and switching between them doesn't change any recorded activity name. The deprecated `TemporalAgent` is not re-exported here; it stays importable from the core path until v3.

## Durable Execution

In Temporal's durable execution implementation, a program that crashes or encounters an exception while interacting with a model or API will retry until it can successfully complete.

Temporal relies primarily on a replay mechanism to recover from failures.
As the program makes progress, Temporal saves key inputs and decisions, allowing a re-started program to pick up right where it left off.

The key to making this work is to separate the application's repeatable (deterministic) and non-repeatable (non-deterministic) parts:

1. Deterministic pieces, termed [**workflows**](https://docs.temporal.io/workflow-definition), execute the same way when re-run with the same inputs.
2. Non-deterministic pieces, termed [**activities**](https://docs.temporal.io/activities), can run arbitrary code, performing I/O and any other operations.

Workflow code can run for extended periods and, if interrupted, resume exactly where it left off.
Critically, workflow code generally _cannot_ include any kind of I/O, over the network, disk, etc.
Activity code faces no restrictions on I/O or external interactions, but if an activity fails part-way through it is restarted from the beginning.


!!! note

    If you are familiar with celery, it may be helpful to think of Temporal activities as similar to celery tasks, but where you wait for the task to complete and obtain its result before proceeding to the next step in the workflow.
    However, Temporal workflows and activities offer a great deal more flexibility and functionality than celery tasks.

    See the [Temporal documentation](https://docs.temporal.io/evaluate/understanding-temporal#temporal-application-the-building-blocks) for more information

In the case of Pydantic AI agents, integration with Temporal means that [model requests](../models/overview.md), [tool calls](../tools.md) that may require I/O, and [MCP server communication](../mcp/client.md) all need to be offloaded to Temporal activities due to their I/O requirements, while the logic that coordinates them (i.e. the agent run) lives in the workflow. Code that handles a scheduled job or web request can then execute the workflow, which will in turn execute the activities as needed.

The diagram below shows the overall architecture of an agentic application in Temporal.
The Temporal Server is responsible for tracking program execution and making sure the associated state is preserved reliably (i.e., stored to an internal database, and possibly replicated across cloud regions).
Temporal Server manages data in encrypted form, so all data processing occurs on the Worker, which runs the workflow and activities.


```text
            +---------------------+
            |   Temporal Server   |      (Stores workflow state,
            +---------------------+       schedules activities,
                     ^                    persists progress)
                     |
        Save state,  |   Schedule Tasks,
        progress,    |   load state on resume
        timeouts     |
                     |
+------------------------------------------------------+
|                      Worker                          |
|   +----------------------------------------------+   |
|   |              Workflow Code                   |   |
|   |       (Agent Run Loop)                       |   |
|   +----------------------------------------------+   |
|          |          |                |               |
|          v          v                v               |
|   +-----------+ +------------+ +-------------+       |
|   | Activity  | | Activity   | |  Activity   |       |
|   | (Tool)    | | (MCP Tool) | | (Model API) |       |
|   +-----------+ +------------+ +-------------+       |
|         |           |                |               |
+------------------------------------------------------+
          |           |                |
          v           v                v
      [External APIs, services, databases, etc.]
```

See the [Temporal documentation](https://docs.temporal.io/evaluate/understanding-temporal#temporal-application-the-building-blocks) for more information.

## Durable Agent

To make a run durable, call `agent.run()` inside a Temporal workflow executed on a worker; outside one, the agent runs as a normal, non-durable agent.

Add durable execution to any [`Agent`][pydantic_ai.agent.Agent] by attaching the [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability] [capability](../capabilities/overview.md). The agent stays a normal `Agent` everywhere — outside a workflow it behaves transparently, and inside a workflow the capability routes model requests, tool calls, and MCP server communication through Temporal activities.

!!! warning "A run is durable only inside a workflow"
    Attaching `TemporalDurability` does not by itself make runs durable — durability comes from executing the run inside a Temporal workflow that your application starts (via a Temporal client, as in the example below). Calling `agent.run()` or a streaming method from ordinary code — including indirectly, e.g. through a [UI adapter](../ui/overview.md) in a web endpoint — is a plain, non-durable agent run. To serve a durable agent behind an API, have the endpoint start (or signal) a workflow and bridge its results or events back to the client, rather than running the agent in the endpoint itself.

Here is a simple but complete example of attaching durable execution to an agent, creating a Temporal workflow with durable execution logic, connecting to a Temporal server, and running the workflow from non-durable code. All it requires is to install Pydantic AI Harness with the `temporal` extra, which brings in the Temporal SDK, and the model provider you use:

```bash
pip/uv-add "pydantic-ai-harness[temporal]" "pydantic-ai-slim[openai]"
```

You'll also need a Temporal server to be [running locally](https://github.com/temporalio/temporal#download-and-start-temporal-server-locally):

```sh
brew install temporal
temporal server start-dev
```

```python {title="temporal_durability.py" test="skip - connects to a Temporal server"}
import uuid

from temporalio import workflow
from temporalio.client import Client
from temporalio.worker import Worker

from pydantic_ai import Agent
from pydantic_ai_harness.temporal import (
    PydanticAIPlugin,
    PydanticAIWorkflow,
    TemporalDurability,
)

agent = Agent(
    '{{ openai:medium }}',
    instructions="You're an expert in geography.",
    name='geography',  # (1)!
    capabilities=[TemporalDurability()],  # (2)!
)


@workflow.defn
class GeographyWorkflow(PydanticAIWorkflow):  # (3)!
    __pydantic_ai_agents__ = [agent]  # (4)!

    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await agent.run(prompt)  # (5)!
        return result.output


async def main():
    client = await Client.connect(  # (6)!
        'localhost:7233',  # (7)!
        plugins=[PydanticAIPlugin()],  # (8)!
    )

    async with Worker(  # (9)!
        client,
        task_queue='geography',
        workflows=[GeographyWorkflow],
    ):
        output = await client.execute_workflow(  # (10)!
            GeographyWorkflow.run,
            args=['What is the capital of Mexico?'],
            id=f'geography-{uuid.uuid4()}',
            task_queue='geography',
        )
        print(output)
        #> Mexico City (Ciudad de México, CDMX)
```

1. The agent's `name` is used to uniquely identify its activities.
2. Attach durability via `capabilities=[...]`. The capability discovers the agent's name, model, and toolsets when bound to the agent, and registers an activity for each. Outside a workflow, the capability is transparent — the agent behaves as a normal `Agent`.
3. The workflow represents a deterministic piece of code that can use non-deterministic activities for operations that require I/O. Subclassing [`PydanticAIWorkflow`][pydantic_ai.durable_exec.temporal.PydanticAIWorkflow] is optional but provides proper typing for the `__pydantic_ai_agents__` class variable.
4. List the agents used by this workflow. The [`PydanticAIPlugin`][pydantic_ai.durable_exec.temporal.PydanticAIPlugin] automatically registers the activities and child workflows contributed by each agent's [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability] capability with the worker. Alternatively, if modifying the worker initialization is easier than the workflow class, you can use [`AgentPlugin`][pydantic_ai.durable_exec.temporal.AgentPlugin] to register an agent's activities and child workflows directly on the worker. Use one of these plugin paths when any tool is configured with `child_workflow`; registering only `TemporalDurability.temporal_activities` is rejected because it would omit the required workflow definitions. A worker that only runs activities uses `AgentPlugin(agent, register_workflows=False)`, as [Child workflows](#child-workflows) describes.
5. `agent.run()` works as usual; inside the workflow, model requests, tool calls, and MCP server communication are routed through Temporal activities.
6. We connect to the Temporal server which keeps track of workflow and activity execution.
7. This assumes the Temporal server is [running locally](https://github.com/temporalio/temporal#download-and-start-temporal-server-locally).
8. The [`PydanticAIPlugin`][pydantic_ai.durable_exec.temporal.PydanticAIPlugin] tells Temporal to use Pydantic for serialization and deserialization, and automatically registers activities for agents listed in `__pydantic_ai_agents__`. Activity retry policies treat [`UserError`][pydantic_ai.exceptions.UserError], `PydanticUserError`, [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior], [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded], and [`SuspendedResponseExpired`][pydantic_ai.exceptions.SuspendedResponseExpired] as non-retryable, along with Temporal's own over-limit-payload failure types, `PayloadsTooLarge` and (before `temporalio` 1.31) `PayloadSizeError` (see [Large Payloads](#large-payloads)), and the workspace errors `WorkspaceTimeoutError`, `WorkspaceOutputLimitError`, `WorkspaceReadOnlyError` and `WorkspaceUnavailableError`. A subclass of one of these errors, like [`ContentFilterError`][pydantic_ai.exceptions.ContentFilterError] or your own `UserError` subclass, isn't retried either: since a retry policy's `non_retryable_error_types` only matches exact class names, the activity marks such an error as non-retryable itself. A [`FallbackExceptionGroup`][pydantic_ai.exceptions.FallbackExceptionGroup] is retried unless every error in it is non-retryable; see [Activity Retries](#activity-retries). The worker registers `UserError`, `PydanticUserError`, [`AgentRunError`][pydantic_ai.exceptions.AgentRunError], `FallbackExceptionGroup`, `UnsupportedEventLoopError`, and [`WorkspaceError`][pydantic_ai.workspaces.WorkspaceError] as `workflow_failure_exception_types`.
9. We start the worker that will listen on the specified task queue and run workflows and activities. In a real world application, this might be run in a separate service.
10. We call on the server to execute the workflow on a worker that's listening on the specified task queue.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

Because the same agent works inside and outside a workflow, [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability] composes with all other [capabilities](../capabilities/overview.md) (instrumentation, [`SetToolMetadata`][pydantic_ai.capabilities.SetToolMetadata], [`ProcessEventStream`][pydantic_ai.capabilities.ProcessEventStream], etc.) without each needing a Temporal-specific wrapper variant.

Workflow code has to use the async API: [`Agent.run_sync()`][pydantic_ai.agent.Agent.run_sync] drives the event loop itself, which Temporal's workflow event loop doesn't allow, so calling it inside a workflow raises a [`UserError`][pydantic_ai.exceptions.UserError] telling you to `await agent.run()` instead. Outside a workflow, an agent with `TemporalDurability` behaves like a normal agent, so `run_sync()` works as usual.

In a real world application, the agent, workflow, and worker are typically defined separately from the code that calls for a workflow to be executed.
Because Temporal workflows need to be defined at the top level of the file and the agent is needed inside the workflow and when starting the worker (to register the activities), it needs to be defined at the top level of the file as well.

For more information on how to use Temporal in Python applications, see their [Python SDK guide](https://docs.temporal.io/develop/python).

### Wrapper-agent path (deprecated)

!!! warning "Deprecated"
    [`TemporalAgent`][pydantic_ai.durable_exec.temporal.TemporalAgent] is the original wrapper-agent path for Temporal integration and will be removed in v3. New code should use the [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability] capability shown above.

    [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability] accepts the activity names and payload shapes recorded by `TemporalAgent` (as long as the agent's `name`, toolset `id`s, and `models=` registry keys stay the same, and `event_stream_handler=` remains on `TemporalDurability` while `TemporalAgent`-era workflows are still in flight), so workflows started under `TemporalAgent` will replay correctly after switching — there's no need to drain or version your workflows first. Histories recorded with an event stream handler registered a per-event activity; migrating to [`ProcessEventStream`][pydantic_ai.capabilities.ProcessEventStream] before those workflows finish breaks replay.

Any agent can be wrapped in a [`TemporalAgent`][pydantic_ai.durable_exec.temporal.TemporalAgent] to get a durable agent variant that can be used inside a Temporal workflow. At the time of wrapping, the agent's model and toolsets are frozen, activities are dynamically created for each, and the original model and toolsets are wrapped to call on the worker to execute the corresponding activities instead of directly performing the actions inside the workflow. The original agent can still be used as normal outside the Temporal workflow, but any changes to its model or toolsets after wrapping will not be reflected in the durable agent.

```python {title="temporal_agent.py" test="skip - shows the deprecated TemporalAgent, whose warning fails the docs tests"}
from pydantic_ai import Agent
from pydantic_ai.durable_exec.temporal import TemporalAgent

agent = Agent('{{ openai:medium }}', name='geography')
temporal_agent = TemporalAgent(agent)
# Use `temporal_agent` from inside a workflow, list it in `__pydantic_ai_agents__`,
# and connect with `PydanticAIPlugin()` exactly like the capability example above.
```

## Temporal Integration Considerations

There are a few considerations specific to agents and toolsets when using Temporal for durable execution. These are important to understand to ensure that your agents and toolsets work correctly with Temporal's workflow and activity model.

### Agent Names and Toolset IDs

To ensure that Temporal knows what code to run when an activity fails or is interrupted and then restarted, even if your code is changed in between, each activity needs to have a name that's stable and unique.

When [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability] dynamically creates activities for the agent's model requests and toolsets (specifically those that implement their own tool listing and calling, i.e. [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset] and [`MCPToolset`][pydantic_ai.mcp.MCPToolset]), their names are derived from the agent's [`name`][pydantic_ai.agent.AbstractAgent.name] and the toolsets' [`id`s][pydantic_ai.toolsets.AbstractToolset.id]. These fields are normally optional, but are required to be set when using Temporal, and the hostname a URL `MCPToolset` without one takes as its `id` doesn't count. They should not be changed once the durable agent has been deployed to production as this would break active workflows.

Upgrading to this version changes the activity sequence for tools that have an `args_validator`, so workflows already in flight that call such a tool need [Temporal worker versioning](https://docs.temporal.io/production-deployment/worker-deployments/worker-versioning) or a [patch](https://python.temporal.io/temporalio.workflow.html#patched). Workflows that don't call a tool with an `args_validator` are unaffected.

Upgrading to this version adds two event stream handler activities to a run in which stateless [`OpenAICompaction`][pydantic_ai.models.openai.OpenAICompaction] compacts, for its [compaction events](../capabilities/compaction.md#compaction-events), so workflows already in flight that compact this way and have an `event_stream_handler` need [Temporal worker versioning](https://docs.temporal.io/production-deployment/worker-deployments/worker-versioning) or a [patch](https://python.temporal.io/temporalio.workflow.html#patched). Workflows without an `event_stream_handler`, or that don't use `OpenAICompaction(stateless=True)`, are unaffected by that.

With [`ModelFallback`][pydantic_ai.capabilities.ModelFallback], or a hook of your own that raises [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest], stateless `OpenAICompaction` now compacts in each request attempt, for the model serving it. Every attempt that reaches compaction emits a compaction start event, even when its candidate isn't an `OpenAIResponsesModel` and declines to compact; only an `OpenAIResponsesModel` candidate makes the compaction call. When an attempt fails, its compaction is discarded and a later `OpenAIResponsesModel` candidate compacts again. Stateless `OpenAICompaction` also makes a run retry a request that exceeds the model's context window, even without `ModelFallback`: the request is compacted and sent again, which is one more compaction call and one more model request. A workflow already in flight that used stateless `OpenAICompaction` and hits either case can therefore see extra activities on replay, and needs worker versioning or a patch too. Without `ModelFallback`, a hook that raises `RetryModelRequest`, or an overflow, a step makes one attempt and compacts once, as before.

[`ModelFallback`][pydantic_ai.capabilities.ModelFallback] falls back from a streamed response its response handlers reject. Workflows started before it did so keep accepting such a response, with the warning it gave then, so that their histories replay unchanged.

A [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset] applies its `sequential=True` and `defer_loading=True` to the [`Tool`][pydantic_ai.tools.Tool] instances it holds. Workflows started before Pydantic AI did so keep listing those tools without them, so that their histories replay unchanged.

[`DynamicToolset`][pydantic_ai.toolsets.DynamicToolset] and toolsets contributed by [`DynamicCapability`][pydantic_ai.capabilities.DynamicCapability] are supported. Their factory is re-resolved inside activities when tools are listed and called, so it must be deterministic given the run dependencies. The activity's context has the same `ctx.run_step` as when the workflow listed the tools, since a step's tools are listed and called on that step, so a [per-step](../capabilities/on-demand.md#per-step) factory that depends only on `ctx.run_step` and on `ctx.deps` set from workflow code is supported. A factory that reads state that moves between the two isn't, such as `ctx.usage`, which counts the model request made in between, or messages added since: the activity can rebuild a different toolset than the one the workflow listed and approved. If the tool it returns for a call has a different argument schema or [`kind`][pydantic_ai.tools.ToolDefinition.kind] than the one it listed, such as one that needs approval when the listed one didn't, the call raises a [`UserError`][pydantic_ai.exceptions.UserError] instead of running the tool. What a `prepare_tools` or other wrapper changes in the listed tool doesn't count. Like other wrapped toolsets, every `DynamicToolset` requires an explicit `id`: pass `id=` when constructing one directly, or set a stable capability `id` on `DynamicCapability`. Note that with Temporal, `per_run_step=False` is not respected, as the toolset always needs to be created on-the-fly in the activity: an activity may run in a different worker process than the workflow, so it cannot reuse a toolset the workflow resolved. Engines whose durable units run in the workflow's own process, like [DBOS](dbos.md) and [Prefect](prefect.md), do reuse it, which lets an `MCPToolset` returned by the factory keep one session for the run.

For the same reason, an [`MCPToolset`][pydantic_ai.mcp.MCPToolset] attached to the agent is connected inside every activity that lists or calls its tools: an activity cannot use a session the workflow holds, and its worker may not be the process holding one. Each activity's session is closed when it returns, so the server's [`cache_tools`][pydantic_ai.mcp.MCPToolset.cache_tools] only ever covers the activity that filled it. The workflow does keep the tool definitions its `get_tools` activity recorded (as long as `cache_tools` is enabled), so discovery costs one activity per run rather than one per model request.

[Capabilities](../capabilities/overview.md) that contribute a toolset — a [`Capability`][pydantic_ai.capabilities.Capability] with `tools=`, or an [`MCP`][pydantic_ai.capabilities.MCP] server running locally — derive the toolset's `id` from the capability's own [`id`][pydantic_ai.capabilities.AbstractCapability.id], so set `Capability(id='...', tools=[...])` or `MCP(id='...', url='...')`. (`MCP` falls back to the server URL's hostname when no `id` is given.) A toolset passed to a capability via `toolsets=` keeps its own `id`, which must be set on the toolset itself.

A capability's [`get_wrapper_toolset`][pydantic_ai.capabilities.AbstractCapability.get_wrapper_toolset] can add a toolset next to the one it wraps. To register that toolset's activities, `TemporalDurability` also calls the hook once when the agent is constructed, around an empty placeholder toolset, on the capability instance passed to the agent rather than one [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run] returns. So the hook must work on that instance and be repeatable and free of side effects. A [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset], [`MCPToolset`][pydantic_ai.mcp.MCPToolset] or [`DynamicToolset`][pydantic_ai.toolsets.DynamicToolset] it adds with an explicit, stable `id` then has its tools called in activities named after that `id`. The tools that run are those of the toolset the hook added at construction, so it can't depend on the toolset it wraps, and a toolset the hook adds for a run must match that one. A `FunctionToolset` matches when it's rebuilt with the same functions and the same settings: the same tools, each with the same function, `prepare` and other callables (the same functions, like module-level ones, or methods of the same object) and equal other settings, including the parameter schema, such as `requires_approval` or `metadata`, and equal toolset settings, such as `requires_approval`, `max_retries` or `instructions`. Any other toolset matches only when it's the same instance, one the capability holds. If it doesn't, the run raises a [`UserError`][pydantic_ai.exceptions.UserError] inside the workflow instead of calling the construction-time tools in its place, also for a capability passed to `agent.run(capabilities=...)` that adds a toolset under a registered `id`. A toolset without an `id`, under an `id` that doesn't identify it alone among the agent's toolsets, or added by a capability in the `outermost` [ordering tier](../capabilities/custom.md#ordering), still runs its tools in workflow code. So do tools a wrapper toolset handles itself, like the `search_tools` tool of [`ToolSearch`][pydantic_ai.capabilities.ToolSearch]. Workflows started before Pydantic AI recorded these tools keep running them in workflow code, so their histories replay unchanged. New ones schedule an `agent__<name>__toolset__<id>__call_tool` activity, which workers running an earlier version don't register, so upgrade every worker on the task queue before starting runs on the new version.

A [custom toolset](../toolsets.md#building-a-custom-toolset) subclassing [`AbstractToolset`][pydantic_ai.toolsets.AbstractToolset] isn't one of the types above, so its own `get_tools()` and `call_tool()` run in workflow code rather than in an activity. That's fine if they perform no I/O and are deterministic. If they do perform I/O, move that I/O into function tools on a [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset], whose tool calls Temporal runs in activities, or return the toolset from a dynamic toolset or a [`DynamicCapability`][pydantic_ai.capabilities.DynamicCapability], whose tool listing and tool calls both run inside activities. For a `FunctionToolset` subclass, only the tool calls are wrapped, so an overridden `call_tool()` is covered here, but I/O in an overridden `get_tools()` still runs in workflow code. See [Custom toolsets and durable execution](../toolsets.md#custom-toolsets-and-durable-execution).

All other agents and toolsets are supported.

### Tool Argument Validation

A tool's [`args_validator`](../tools-advanced.md#args-validator) runs in a `validate_args` activity, so it may perform I/O and dynamic-tool validators survive the workflow boundary. A tool without one schedules no extra activity. Validation runs before [approval and deferral](../deferred-tools.md), so rejected arguments never reach an approver. A validator may also raise `ApprovalRequired` or `CallDeferred`; resuming an approved call runs validation again with `tool_call_approved` set.

Each activity derives its typed arguments independently, so schema validators must be idempotent. A Pydantic validation context is rebuilt from the `validation_context` configured on [`Agent`][pydantic_ai.agent.Agent]; a callable context builder runs again with the activity's own run context.

Function tool arguments cross into the activity as JSON, and the activity validates them again with the tool's schema, which reads each field's alias. Pydantic models and Pydantic dataclasses, and the values nested in them, cross by alias. A `TypedDict` or standard-library dataclass outside one crosses by Python name, so the second validation reads none of its aliased fields: a required one fails, and an optional one is left out or takes its default. Let such a type validate by name as well; the same decorator works on a standard-library dataclass:

```python
from typing import Annotated

from pydantic import ConfigDict, Field, with_config
from typing_extensions import TypedDict


@with_config(ConfigDict(validate_by_name=True))
class Venue(TypedDict):
    room: Annotated[str, Field(alias='roomName')]
```

A field whose serialization alias is not a name it validates by crosses under a name the second validation doesn't read, with the same result. That covers a `serialization_alias` alone, a `validation_alias` that differs from it, an `alias_generator` that sets only serialization aliases, and any alias under `validate_by_alias=False`. Keep `validate_by_alias` on, and add the serialization alias to the names the field validates by, next to the ones it already has:

```python
from pydantic import AliasChoices, BaseModel, Field


class Room(BaseModel):
    room: str = Field(serialization_alias='roomOut', validation_alias=AliasChoices('room', 'roomOut'))
    floor: int = Field(validation_alias=AliasChoices('floorIn', 'floorOut'), serialization_alias='floorOut')
```

A `SecretStr`, `SecretBytes` or `Secret[T]` argument crosses with its value, at the top level or nested in a model, so the tool gets the secret rather than the `'**********'` Pydantic writes for it in JSON mode. Temporal stores the value in the workflow history in plaintext, as it already stores the model response that requested the call. A secret that isn't in the model response, because a [hook](../hooks.md) added it to the arguments or a validator built it, say from a reference the model passed, is stored there too. Encrypt history with a [payload codec](https://docs.temporal.io/develop/python/converters-and-encryption#custom-payload-codec), and give the tool secrets your application owns, such as API keys, through [`deps`](../dependencies.md) rather than tool arguments, so the model never sees or chooses them. Temporal stores `deps` in history as well, so the payload codec covers both. A call that an earlier Pydantic AI version scheduled recorded the mask as its input, so its retries still get `'**********'`. Where a secret's place in the argument's JSON form can't be matched to its place in the Python form, as for one inside a `Json` value, a set, or a list that a serializer of your own may reorder, the tool gets the mask; see [Secrets in tool arguments](../durable_execution/overview.md#secrets-in-tool-arguments) for when a warning is issued.

### Agent Run Context and Dependencies

As workflows and activities run in separate processes, any values passed between them need to be serializable. As these payloads are stored in the workflow execution event history, Temporal limits their size to 2MB by default — see [Large Payloads](#large-payloads) for what that budget actually buys you.

To account for these limitations, tool functions and the [event stream handler](#streaming) running inside activities receive a limited version of the agent's [`RunContext`][pydantic_ai.tools.RunContext], and it's your responsibility to make sure that the [dependencies](../dependencies.md) object provided to [`Agent.run()`][pydantic_ai.agent.Agent.run] can be serialized using Pydantic.

`deps` isn't the only value that crosses into an activity: [`model_settings`](../agent.md#model-run-settings), the `RunContext` `metadata` and `tool_call_metadata`, and [tool metadata](#per-tool-activity-config) do too, and all need to be serializable by Pydantic. A value that isn't raises a `UserError` naming the type it couldn't serialize. This includes some values that are otherwise supported: pass [`model_settings['timeout']`][pydantic_ai.settings.ModelSettings.timeout] as a number of seconds rather than an `httpx.Timeout`.

Values that Pydantic AI carries across the boundary as untyped dictionaries — [tool metadata](#per-tool-activity-config), the `RunContext` `metadata` and `tool_call_metadata`, the `metadata` on [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] and [`CallDeferred`][pydantic_ai.exceptions.CallDeferred], and the `metadata`, `provider_details`, and `vendor_metadata` carried on messages and their parts — arrive as their JSON shapes rather than the original Python objects: a `set` or `tuple` becomes a `list`, a dataclass or Pydantic model becomes a `dict`, UTF-8-decodable `bytes` become a `str`, and non-string dictionary keys become strings. Arbitrary binary doesn't make it onto the wire at all — encode it as base64 first. There's no type information on the wire to restore any of this from, so keep these payloads JSON-native, or re-validate them into the type you expect (with a [`TypeAdapter`](https://docs.pydantic.dev/latest/api/type_adapter/)) on the receiving side. Every field with a declared type — the rest of each message, [`ToolDefinition`][pydantic_ai.tools.ToolDefinition], and [`ModelRequestParameters`][pydantic_ai.models.ModelRequestParameters], as well as the run context's `usage`, `usage_limits`, `loaded_capability_ids`, and `discovered_tool_names` — round-trips faithfully.

!!! warning "Persisted payload schemas"
    Temporal deserializes persisted workflow and activity payloads using the models and type annotations available in the currently deployed worker, so treat these models as durable contracts across deployments. Adding an optional field with a default stays compatible, but adding a required field or making another incompatible change can cause payload decoding to fail before the workflow or activity body executes. This is especially relevant to application-owned workflow inputs and dependency models: since Pydantic AI does not own or migrate Temporal workflow history, applications with long-running workflows should adopt a versioning or migration strategy when changing them.

Specifically, only the `deps`, `run_id`, `conversation_id`, `user_id`, `metadata`, `retries`, `tool_call_id`, `tool_name`, `tool_call_approved`, `tool_call_metadata`, `retry`, `max_retries`, `run_step`, `partial_output`, `usage`, `usage_limits`, `trace_include_content`, `instrumentation_version`, `loaded_capability_ids`, `discovered_tool_names`, and `capability_active` fields are available by default. `agent` and `root_capability` are re-attached from the worker's agent instance, `tracer` is resolved from that agent's instrumentation (the tracer of its [`Instrumentation`][pydantic_ai.capabilities.Instrumentation] capability, `agent.instrument`, or [`Agent.instrument_all()`][pydantic_ai.agent.Agent.instrument_all], or the no-op tracer an uninstrumented run uses, so a tool that opens spans works inside an activity as it does in-process; an `Instrumentation` passed to a single `run()` isn't visible to the worker; `trace_include_content` stays `True` only if that instrumentation also includes content, since the activity's spans go to it), `tool_manager` is `None` (so [`available_tool_names`][pydantic_ai.tools.RunContext.available_tool_names] returns the snapshot resolved when the activity was dispatched, and falls back to `discovered_tool_names` only for a subclass whose `serialize_run_context` doesn't carry it; [`active_capability_ids`][pydantic_ai.tools.RunContext.active_capability_ids] is carried the same way, which is what lets [`is_tool_available`][pydantic_ai.tools.RunContext.is_tool_available] answer for a tool owned by a capability), and `pending_messages` holds a guard, since the activity's recorded result is replayed without re-running your code. In a tool call's activity, or a capability's [`@durable_operation`][pydantic_ai.capabilities.durable_operation], a message from [`ctx.enqueue()`][pydantic_ai.tools.RunContext.enqueue] is recorded in the activity's result, and the workflow queues it when the activity returns, on replay too. An activity that fails delivers what its tool or durable operation enqueued before it raised as well: it crosses as one more detail of the failure, so a run that recovers from the error, such as with an [`on_tool_execute_error`][pydantic_ai.capabilities.AbstractCapability.on_tool_execute_error] hook, sees it. In other activities, such as the event stream handler's or a model request's, `ctx.enqueue()` raises, as the message would be dropped. [`ctx.dequeue()`][pydantic_ai.tools.RunContext.dequeue] and [`ctx.set_enqueue_priority()`][pydantic_ai.tools.RunContext.set_enqueue_priority] raise in every activity, as changes to queued messages would be lost. [`ctx.load_capability()`][pydantic_ai.tools.RunContext.load_capability] and [`ctx.in_flight`][pydantic_ai.tools.RunContext.in_flight] raise inside an activity for the same reason; see [Loading a capability from code](../capabilities/on-demand.md#loading-from-code-durable) for where to load on-demand capabilities instead. A capability's [`CapabilityState`][pydantic_ai.capabilities.CapabilityState] lives in workflow code, so reading it inside an activity raises too, unless it's declared with `tool_access='copy'`: then a tool call's activity, or a durable operation's, works on a copy serialized into the activity, and the workflow writes back what it changed when the activity returns, on replay too. Other activities, such as a model request's, where the event stream handler runs, refuse it even then, as their results don't carry changes back. See [Tool access and durable execution](../capabilities/custom.md#tool-access-and-durable-execution). In workflow code, `ctx.in_flight` works: the work runs on the workflow's event loop, so it is workflow code and must be deterministic, calling activities and `workflow.sleep()` rather than doing I/O itself, and the activities it calls are recorded like the run's own. See [Work that outlives a step](../capabilities/custom.md#in-flight-work).

Trying to access any other field — `model`, `prompt`, `messages`, `model_settings`, or `capabilities` — raises a `UserError` rather than returning that field's default value, so a field that didn't cross the boundary can't be mistaken for real run state. `validation_context` isn't serialized either, but it's rebuilt from the agent's `validation_context` setting the first time it's read inside an activity. A multi-modal `prompt` can carry large [`BinaryContent`][pydantic_ai.messages.BinaryContent], and carrying it would put that content in every activity payload, creating the same Temporal [payload size](#large-payloads) concern as `messages`.
If you need one or more of these attributes to be available inside activities, you can create a [`TemporalRunContext`][pydantic_ai.durable_exec.temporal.TemporalRunContext] subclass with custom `serialize_run_context` and `deserialize_run_context` class methods and pass it as the `run_context_type` argument to [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability]. A subclass can opt in to carrying `prompt` if it knows its prompts are text-only.

The activity's `RunContext` is rebuilt from the serialized payload, so its fields are copies: mutating them inside an activity does not affect the run, apart from the usage a capability operation adds. In particular, `usage` is a snapshot of the run's usage at the time the activity was scheduled. If a tool [delegates to another agent](../multi-agent-applications.md#agent-delegation) with `usage=ctx.usage`, the delegate's tokens and requests stay behind in the activity: they're missing from the parent run's [`result.usage`][pydantic_ai.agent.AgentRunResult.usage] and are never charged against its [usage limits](../agent.md#usage-limits). To account for delegate usage, carry it yourself: return the delegate's [`result.usage`][pydantic_ai.agent.AgentRunResult.usage] from the tool, or record it in an external store your `deps` can reach. Temporal always loses these mutations in a tool's activity. A tool that runs as a [child workflow](#usage-and-usage-limits) does return its usage to the parent run, and so does a [capability operation](../capabilities/custom.md#durable-capability-operations) that runs in its own activity. [DBOS](dbos.md) and [Prefect](prefect.md) pass the live `RunContext` into their in-process durable units, so mutations do accrue while a step or task body actually runs — but they're lost there too whenever the body doesn't run because its recorded result is replayed (DBOS workflow recovery) or reused (a Prefect task cache hit), which makes the same code account differently from one run to the next. Don't rely on the in-process engines' behavior. Carrying usage back from these units on all three engines is tracked in [pydantic-ai#16262](https://github.com/pydantic/pydantic-ai/issues/16262).

!!! warning "Compatibility impact: usage from capability operations"

    What a [capability operation](../capabilities/custom.md#durable-capability-operations) adds to `ctx.usage` in its activity now counts even when a parallel operation or tool call changes the run's usage while it runs. That usage was dropped before, so a run near a [usage limit](../agent.md#usage-limits) can stop earlier with [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded] (see the [version policy](../version-policy.md)).

    A workflow records the deprecated `pydantic_ai:unit_usage` patch marker the first time an operation's activity returns usage it added. Runs whose operations add no usage record no marker. An upgraded worker replaying a history that got past an operation's result without the marker keeps its original totals. A worker on an older version replays a history that carries the marker and drops the usage again, so rolling back is safe unless the extra usage changed what the run did, such as by making a usage limit fire. Keep such a workflow on the upgraded version until it closes.

If you don't pass `run_id` or `conversation_id` to [`Agent.run()`][pydantic_ai.agent.Agent.run] in a workflow, the defaults are derived from the workflow run rather than generated at random, so they stay the same when Temporal replays the workflow on another worker, and every activity of the run sees the same IDs as the run's result. Workflows started before Pydantic AI derived these defaults for agents without a workspace keep random IDs, so that their histories replay unchanged.

A tool's [`prepare`](../tools-advanced.md#tool-prepare) function is not affected by these limitations: for tools in a [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset] (including those defined on the agent itself), it runs in workflow code with the complete `RunContext`, once per run step like outside a workflow. The tool definition it returns is sent to the tool-call activity, which uses it as-is, so the tool the model saw is the tool that runs, down to its [`timeout`](../tools-advanced.md#tool-timeout). Tools from a `DynamicToolset` are the exception: as the toolset is re-resolved inside activities, their `prepare` functions run there as well and see the limited `RunContext`.

A `native=` factory on [`XSearch`][pydantic_ai.capabilities.XSearch] or [`ImageGeneration`][pydantic_ai.capabilities.ImageGeneration] is resolved twice, on either side of the boundary: once in workflow code to configure the native tool, and again inside the fallback subagent's tool-call activity, where it sees the limited `RunContext`. Read `ctx.deps` there, not `ctx.messages`.

### Workspaces

Attach the [workspace](../workspace.md) capability, such as `LocalWorkspace`, when you construct the agent, and use `ctx.workspace` as in any run: in a tool it is rebuilt inside the activity and calls the provider directly, and in workflow code (capability hooks, output functions, `result.workspace`) each call runs as an activity. Because an activity can run on any worker:

- Construct every worker's agent with the same workspace capabilities as the workflow's.
- In a custom [`get_workspace`][pydantic_ai.capabilities.AbstractCapability.get_workspace], read only `deps` and the [run context fields listed above](#agent-run-context-and-dependencies).
- Move large files inside a tool: a workflow-side call carries the file in the activity payload, which counts against the [payload size limit](#large-payloads).
- With `LocalWorkspace`, give every worker the directory at the same absolute path, on shared storage.

Adding a workspace to an agent changes its workflows' history, so drain in-flight workflows first or
deploy the change with Temporal worker versioning or on a new task queue.

Temporal stores workflow-side workspace call arguments (commands, `env=`, file contents) in history.
Keep secrets in the workspace capability's `env=` or use them inside a tool rather than passing
secrets as workflow-side arguments; use a [payload codec](#large-payloads) to protect history.

### Harness Workspace Capabilities {#harness-workspace-capabilities}

[Harness](index.md) workspace capabilities such as `Coder`, `Shell` and `FileSystem` work in a
Temporal workflow, as they do on DBOS and Prefect. Three things are specific to Temporal.

**Events.** Tools that write files ask for approval and report the write from the workflow, so
`FileChangeRequestedEvent`, `FileWrittenEvent`, `FileEditedEvent` and `DirectoryCreatedEvent` reach your
listeners as they happen. Other tools run in activities, and their events arrive when the activity completes,
before the tool's result: `FileReadEvent`, `DirectoryListedEvent` and `FilesSearchedEvent` from the file
tools, and `CommandStartedEvent`, `CommandOutputEvent`, `CommandProgressEvent` and `CommandFinishedEvent` from
`shell`, so a `CommandProgressEvent` says the log grew, not that the command is still running. A replay
delivers the same events again from the activity's recorded result. When Temporal replays a workflow,
approval listeners run again, so make their external effects idempotent. Keep the write tools in the workflow: one moved into an activity, for example with
`SetToolMetadata(temporal=...)`, raises `UserError` rather than writing without asking listeners.

**Delegation.** `Coder`'s delegate, `self`, runs in the workflow, so the child's model requests and tools
become activities of the same agent. Any `SubAgents` with `include_self=True` does the same, also with a
`models` menu: register a `Model` instance from the menu with `TemporalDurability(models=...)`. Alongside
`self`, delegations to other agents run in the `delegate` capability activity, which carries the parent run's
model across. Without `include_self`, delegations run in a tool activity, where the parent run's model is
unavailable, so each delegate needs a model of its own or a `models` option. Sub-agents read from
`agent_folders` are not supported: reading the folders at run start adds a toolset at run time, which Temporal
refuses, so leave `agent_folders` unset when you compose `SubAgents` yourself.

#### Command timeouts {#harness-command-timeouts}

An activity has 60 seconds by default. `run_command` and `shell` get 300 seconds, which covers the `shell`
tool's 270-second foreground wait. Inside an activity, that wait is read from the clock and ends early enough
for the call to return the command's handles before the activity times out, on a slow workspace or under a
shorter timeout too. A `run_command` given a longer timeout, through
`Shell(default_timeout=...)` or the model's `timeout`, needs a longer activity: without one, the command
is stopped five seconds before the activity times out and returns as timed out, so a `timeout=600` ends at
about 295 seconds (see [durable execution](shell.md#durable-execution)). Set it with `SetToolMetadata` in
the agent's capabilities:

```python
from datetime import timedelta

from temporalio.workflow import ActivityConfig

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace, SetToolMetadata
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.temporal import TemporalDurability

agent = Agent(
    '{{ openai:medium }}',
    name='coder',
    capabilities=[
        LocalWorkspace('.'),
        Coder(),
        TemporalDurability(),
        SetToolMetadata(tools=['run_command'], temporal=ActivityConfig(start_to_close_timeout=timedelta(minutes=30))),
    ],
)
```

For longer work, use `start_command` or `shell(mode='background')`, which return while the command keeps
running.

### Capabilities at Runtime

Attach [capabilities](../capabilities/overview.md) that need registering when the agent is constructed, so `TemporalDurability.for_agent()` can register their activities before the worker starts. A per-run capability (`agent.run(capabilities=[...])`) that only adds hooks, instructions or settings is allowed inside a workflow. One that contributes an executing toolset or [`@durable_operation`][pydantic_ai.capabilities.durable_operation] methods raises a `UserError`, since it has no registered activities, as does one that wraps the run's toolsets (`get_wrapper_toolset`), since its wrapper runs outside the durable wrapping, one that supplies a workspace (`get_workspace`), since activities rebuild it from the agent's own capabilities, and one that chooses or wraps the model (`resolve_model_id`, `get_model` or `get_wrapper_model`), since only the model ID reaches the model request activity. A contributed toolset counts as non-executing only if it's an [`ExternalToolset`][pydantic_ai.toolsets.ExternalToolset] or a [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset] whose tools all opt out with `metadata={'temporal': False}`, or are async and set [`durable=False`](../durable_execution/overview.md#running-a-tool-outside-the-durable-unit). This applies to capabilities, not raw per-run `toolsets=` entries, whose restrictions are unchanged. A capability whose [`durable_traits()`][pydantic_ai.capabilities.AbstractCapability.durable_traits] sets `safe_at_runtime=True`, like [`Instrumentation`][pydantic_ai.capabilities.Instrumentation], skips this check. Outside a workflow the durability capability is transparent, so per-run capabilities are fine there.

Inside a workflow, the deprecated `TemporalAgent` refuses a per-run capability that can't run durably at all, such as [`PlaywrightBrowser`](playwright.md), [`CDPBrowser`](cdp-browser.md) or [`IPythonCodeMode`](ipython-code-mode.md): passing one to `agent.run(capabilities=[...])` raises a `UserError`, as wrapping an agent that uses one does.

[`agent.override(capabilities=...)`][pydantic_ai.agent.AbstractAgent.override] replaces the agent's capabilities, so build its list from `agent.effective_root_capability.capabilities` to keep the bound [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability]: a list without it raises a [`UserError`][pydantic_ai.exceptions.UserError]. Inside a workflow, the capabilities the list adds are held to the same rule as `agent.run(capabilities=[...])`.

### Instructions that read external data

Inside a workflow, [instruction functions](../agent.md#instructions), like one registered with [`@agent.instructions`][pydantic_ai.agent.Agent.instructions], run in workflow code rather than in an activity, so they have to be deterministic: they can't query a database or call an API. A function that only formats `ctx.deps` is fine.

To put external data in the instructions, read it in an async method of a [`Capability`][pydantic_ai.capabilities.Capability] subclass with a stable `id`, decorate the method with [`@durable_operation`][pydantic_ai.capabilities.durable_operation], and register it with [`self.instructions(...)`][pydantic_ai.capabilities.Capability.instructions]. The method then runs in an activity, and on replay the workflow uses its recorded result instead of reading again:

```python {title="temporal_durable_instructions.py"}
from dataclasses import dataclass

from temporalio import workflow

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Capability, durable_operation
from pydantic_ai_harness.temporal import PydanticAIWorkflow, TemporalDurability


async def fetch_user_name(user_id: int) -> str:
    return 'Jane'  # Stand-in for a database query.


@dataclass
class UserDeps:
    user_id: int


class UserProfile(Capability[UserDeps]):
    def __init__(self) -> None:
        super().__init__(id='user_profile')  # (1)!
        self.instructions(self.user_name)

    @durable_operation('user_name')
    async def user_name(self, ctx: RunContext[UserDeps]) -> str:  # (2)!
        name = await fetch_user_name(ctx.deps.user_id)
        return f"The user's name is {name}."


agent = Agent(
    '{{ openai:medium }}',
    name='support',
    deps_type=UserDeps,
    capabilities=[UserProfile(), TemporalDurability()],
)


@workflow.defn
class SupportWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [agent]

    @workflow.run
    async def run(self, prompt: str, user_id: int) -> str:
        result = await agent.run(prompt, deps=UserDeps(user_id))
        return result.output
```

1. The agent's `name`, the capability's `id` and the operation's name identify the activity, so keep all three stable once workflows that use them are running. See [Durable capability operations](../capabilities/custom.md#durable-capability-operations).
2. Like any instruction function, the method runs before every model request, so every request adds an activity. It receives the activity's [`RunContext`](#agent-run-context-and-dependencies), so `deps` must be serializable.

Run the workflow as in the [example above](#durable-agent). Outside a workflow, the method runs directly, as part of a normal run.

### Waiting for approvals and answers

A [`HandleDeferredToolCalls`](../capabilities/handle-deferred-tool-calls.md#a-handler-that-takes-a-token) handler that takes a resume token, and Pydantic AI Harness's [`AskUser`](ask-user.md), get an answer on a deferred tool call without ending the run, through [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event]. Under `TemporalDurability`, the workflow records the wait and holds no worker while it lasts, so a person can take days and a worker restart doesn't lose it. [The same agent on Temporal](../capabilities/handle-deferred-tool-calls.md#the-same-agent-on-temporal) shows an approval flow end to end.

- **With an `id`, the handler runs in the capability's own activity**, `agent__<name>__capability__<id>__ask`, from the worker's agent, with the worker-side [`RunContext`][pydantic_ai.tools.RunContext] a tool gets: `deps` are serialized and deserialized, and `messages` and `prompt` aren't on it (see [`TemporalRunContext`][pydantic_ai.durable_exec.temporal.TemporalRunContext]). `AskUser` has one by default, `'ask_user'`; give a `HandleDeferredToolCalls` one with `id='approvals'`. Keep the `id` stable, since the history records it. The history records the activity's result, so a replay doesn't call it again, and an answer it returns in place is reused. It takes the timeouts, retry policy and cancellation type from `activity_config`. Temporal retries it when it fails, so keep it quick and idempotent, for example by keying the message it sends on the token.
- **Without an `id`, and for an `ask` you pass to `wait_for_external_event` directly, the handler runs in a local activity**, `agent__<name>__external_event_ask`, on the worker running the workflow. It gets the run's own `RunContext`, and the same timeouts, retries and replay behavior apply.
- **The wait is published while the workflow waits**: when the handler hands the token on, the workflow emits a [`DeferredToolCallsWaitStartEvent`][pydantic_ai.messages.DeferredToolCallsWaitStartEvent], which reaches the run's [Workflow Stream topic](#streaming-events-to-a-frontend-with-workflow-streams) and `event_stream_handler` while it waits, and a [`DeferredToolCallsWaitEndEvent`][pydantic_ai.messages.DeferredToolCallsWaitEndEvent] when it ends. The events carry no token: the handler receives it, so your server keeps it under an ID of its own for the pending request, since tool call IDs can repeat across runs, and authorizes who may decide before it resolves it. Workflows started before this was added replay without the events.
- **The token names the workflow**: it's `<workflow ID>:<event key>`, where the event key is a UUID the workflow draws for each wait, so a token for an earlier wait never resolves a later one. The key is in the workflow history and isn't a secret: whoever may signal the workflow can resolve its waits without going through your approval endpoint, so limit who may signal workflows in the namespace, and authorize the approver in your endpoint. Resolve it with [`resolve_external_event(client, token, payload)`][pydantic_ai.durable_exec.temporal.resolve_external_event], or end the wait with [`fail_external_event(client, token, reason)`][pydantic_ai.durable_exec.temporal.fail_external_event]. Both signal the workflow, which doesn't declare the signal: `TemporalDurability` registers a handler for it the first time the workflow waits. Once the wait ended, another resolution has no effect. When the workflow is no longer running, the signal raises Temporal's `RPCError`.
- **A `timeout` becomes a workflow timer**: when it fires, the wait raises [`ExternalEventError`][pydantic_ai.external_events.ExternalEventError], and `HandleDeferredToolCalls` denies the pending calls. Adding or removing a timeout changes the commands the workflow issues, so treat it like any other workflow change that in-flight workflows replay.

- **Running `'drain'` work doesn't hold the run back**: once the wait has its answer, the run goes on to its next model request while [`ctx.in_flight`](../capabilities/custom.md#in-flight-work) work that drains keeps running, and waits for that work only at its end.

!!! warning "Compatibility impact: rolling upgrades with `'drain'` work at a wait"

    A run that has running `'drain'` work when it starts waiting records the `pydantic_ai.in_flight.no_drain_after_durable_wait` patch marker there, and goes on to its next model request without waiting for that work. An upgraded worker replaying a history from before the upgrade finds no marker and keeps waiting for the work after the answer, so in-flight workflows replay as before. A worker on an older version replaying a history that carries the marker waits for the work and reaches the next model request at a different point, which fails with a nondeterminism error, so upgrade every worker before new workflows with running `'drain'` work reach a wait. Runs with no such work at a wait record no marker.

Like the agent's other activities, `AgentPlugin`, `PydanticAIPlugin` and `temporal_activities` register both activities with the worker. A handler that gets an `id` schedules an activity type that workers running an earlier version don't register, so upgrade every worker on the task queue before starting runs on the new version; a wait already recorded in the local activity is replayed there. Waiting from a tool that runs in an activity isn't possible: the wait has to be recorded by the workflow, so `wait_for_external_event` raises a `UserError` there.

The handler without an `id` comes from the agent the workflow runs, which in Temporal's workflow sandbox is the sandbox's re-import of your module, with its own copies of module-level state such as clients and connection pools. Give the `HandleDeferredToolCalls` an `id` to run it from the worker's agent, or pass the module that defines the agent through with `workflow.unsafe.imports_passed_through()`.

### Large Payloads

Temporal stores every payload it records in the workflow execution event history — both what an activity returns and the arguments it was scheduled with — and caps each one at 2MB by default. Two things commonly breach that cap:

- **Binary content**, such as an image a tool returns or a model puts on its response. Binary data is base64-encoded on its way into the payload, so the usable budget for raw bytes is about three quarters of the cap — roughly 1.5MB. An image whose size reads as comfortably under 2MB can still be rejected.
- **A large [dependencies object](../dependencies.md)**, which is copied into history every time Pydantic AI schedules a model, tool, MCP, or event-handler activity — so a wide tool fan-out can both bloat history permanently and breach the per-payload limit.

#### When a tool return or model response is too large

A tool returning a [`BinaryImage`][pydantic_ai.messages.BinaryImage] — whether the direct image generator or the subagent fallback behind the [`ImageGeneration`][pydantic_ai.capabilities.ImageGeneration] capability, or your own `local=` tool — sends those bytes back as the activity's result payload, and Pydantic AI raises a `UserError` naming the tool if Temporal rejects it. The same applies to an image a model returns on its response, as with a [native image generation tool](../native-tools.md#image-generation-tool), since the model request is itself an activity; there the `UserError` names the model.

For a tool you control, the simplest fix is to keep the bytes out of history entirely: write the image to object storage and return a reference — an [`ImageUrl`][pydantic_ai.messages.ImageUrl], or a key your application resolves later. Small payloads also keep workflow replay fast, so this pays off beyond just staying under the cap. When the bytes come back from a provider, or the payload is a large `deps` object rather than media, use external storage instead.

#### Offloading payloads to your own storage

Temporal solves this generally with [external storage](https://docs.temporal.io/external-storage), which transparently offloads any payload above a size threshold to your own store and puts a reference in history instead. It applies to every payload in both directions, so it covers the cases the `UserError` cannot. Configure it with an [`ExternalStorage`](https://docs.temporal.io/develop/python/data-handling/external-storage) on your `DataConverter`:

```python {title="temporal_external_storage.py" test="skip - fragment: my_app is your own module" lint="skip"}
import dataclasses

from temporalio.client import Client
from temporalio.converter import DataConverter, ExternalStorage

from pydantic_ai_harness.temporal import PydanticAIPlugin

from my_app.storage import my_storage_driver  # your `StorageDriver` implementation


async def connect() -> Client:
    data_converter = dataclasses.replace(
        DataConverter.default,
        external_storage=ExternalStorage(drivers=[my_storage_driver]),
    )
    return await Client.connect(
        'localhost:7233',
        data_converter=data_converter,
        plugins=[PydanticAIPlugin()],
    )
```

[`PydanticAIPlugin`][pydantic_ai.durable_exec.temporal.PydanticAIPlugin] replaces only Temporal's default payload *converter* with its Pydantic-aware one, so your `external_storage` — like a custom `payload_codec` or `failure_converter_class` — is preserved.

Payloads below the threshold (256 KiB by default) are untouched, so this costs nothing on runs with small dependencies. See Temporal's documentation for the available storage drivers and for writing your own; note that external storage is in public preview, so its API may still change.

!!! warning "Stored payloads are part of your workflow history"
    A payload that is missing, expired, or inaccessible prevents workers from decoding and replaying the workflow. Keep stored payloads available for at least as long as their histories can be replayed.

Because offloading happens per payload, a fan-out of N activities still emits N (small) references. External storage removes the size ceiling and the history bloat; it does not deduplicate identical dependencies within a single workflow-task completion.

If you cannot adopt a public-preview API, Temporal also documents a hand-written [claim check codec](https://docs.temporal.io/ai-cookbook/claim-check-pattern-python) built on [`PayloadCodec`](https://docs.temporal.io/develop/python/converters-and-encryption#custom-payload-codec), which `PydanticAIPlugin` preserves in the same way.

As a last resort, if the bytes genuinely need to sit in the workflow history, raise the `limit.blobSize.error` [dynamic config](https://docs.temporal.io/references/dynamic-configuration) on your Temporal server. Note that Temporal's own gRPC message limit still applies above it, so this raises the ceiling rather than removing it — see Temporal's [blob size limit](https://docs.temporal.io/troubleshooting/blob-size-limit-error) guidance.

!!! warning "Only what an activity *returns* gets the friendly error"
    Values travelling *into* an activity — the message history a model request carries, or a streamed event handed to an `event_stream_handler` — are encoded in workflow code, where Temporal fails the workflow *task* instead of the activity. That failure never reaches Pydantic AI, and because it's a workflow-task failure rather than an activity one, the retry policy doesn't bound it either: the run retries indefinitely rather than raising. So a tool return that fits can still be too large once it's part of the history of the *next* model request. External storage is the reliable fix here, as it applies to every payload in both directions.

    The `UserError` also relies on Temporal's default failure converter to identify an over-limit payload, so it won't fire if you supply your own `failure_converter_class`, or run against a server that doesn't report its limits to the worker.

!!! note "Image output types are not supported at all"
    An agent whose [`output_type`](../output.md) includes [`BinaryImage`][pydantic_ai.messages.BinaryImage] raises a `UserError` before the request is even made, rather than failing on size: every such run would have to carry the generated image across the boundary.

### Streaming

[`Agent.run_stream()`][pydantic_ai.agent.Agent.run_stream], [`Agent.run_stream_events()`][pydantic_ai.agent.Agent.run_stream_events], and [`Agent.iter()`][pydantic_ai.agent.Agent.iter] work inside a Temporal workflow, but their events are buffered rather than delivered in real time. The model stream runs inside the durable activity, and once the activity completes the workflow replays its final response: each part arrives as one [`PartStartEvent`][pydantic_ai.messages.PartStartEvent] carrying its full content, rather than as the deltas the model streamed, so the deltas aren't recorded in the activity's result.

For handlers with I/O side effects, pass `event_stream_handler=` to [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability]. Model events are delivered live inside each model-request activity. Tool call events that are ready together cross the durable boundary in one event-handler activity, and every other event, including each tool result, crosses in an activity of its own. The handler is still invoked once for each event, in order, and tools keep running while call events are being handled. A burst's activity gets the `start_to_close_timeout` and `schedule_to_close_timeout` of `event_stream_handler_activity_config` once per event it carries, and shares its retry policy: a retry handles every event of the burst again. Other durable execution engines deliver each tool event in its own durable unit. As with any Temporal activity, a handler may run more than once if an activity retries, so keep its side effects idempotent. A [`ModelResponseRejectedEvent`][pydantic_ai.messages.ModelResponseRejectedEvent] gets its own activity too, except in a history recorded by an earlier version, which didn't hand it to the handler and replays the same way: a `workflow.patched()` marker tells the two apart. A retried activity streams its response again under the same [`response_id`][pydantic_ai.messages.ModelResponseOrigin.response_id], and each model event's [`origin`](../agent.md#replaced-responses) records which execution of the activity streamed it, so a handler can tell the executions apart.

!!! warning "Compatibility impact: rolling upgrades with an event stream handler"

    Batched event-handler activities are recorded with the `pydantic_ai:batched_event_dispatch` patch marker. An upgraded worker replaying a history from before the upgrade finds no marker and keeps the original per-event activity sequence, so in-flight workflows replay as before. A worker on an older version can't decode a batched event-handler activity or replay a history that carries the marker, so upgrade every worker before new workflows start.

!!! warning "Compatibility impact: upgrading across v2.60.0 or v2.62.0 with an event stream handler"

    Two releases added events that a durability `event_stream_handler=` receives, each in an event-handler activity of its own, so they change the activity sequence of the workflows that emit them:

    - v2.60.0 ([#9405](https://github.com/pydantic/pydantic-ai/pull/9405)) emits a [`ToolAvailabilityDeltaEvent`][pydantic_ai.messages.ToolAvailabilityDeltaEvent] when a tool joins the agent's tools mid-run, such as one a [`PrepareTools`][pydantic_ai.capabilities.PrepareTools] callback or a dynamic toolset starts offering after the first model request. Its activity is scheduled before the next model request.
    - v2.62.0 ([#11111](https://github.com/pydantic/pydantic-ai/pull/11111)) emits a [`ModelSettingsDeltaEvent`][pydantic_ai.messages.ModelSettingsDeltaEvent] when a model request's `thinking` effort level differs from the one in effect: on the first model request that names a level, as `thinking='low'` in model settings or [`Thinking(effort='high')`][pydantic_ai.capabilities.Thinking] do, and again whenever it changes after that. Its activity is scheduled before that model request. A run whose `thinking` never names a level, such as one that only uses `thinking=True`, emits none.

    A workflow that got past one of those points on an earlier release has a model-request activity in its history where the upgraded worker now schedules an event-handler activity. Replaying it fails with `[TMPRL1100] Nondeterminism error: Activity type of scheduled event '..._model_request...' does not match activity type of activity command '...__event_stream_handler'`, whether a worker picks the workflow up again or a [`Replayer`](https://python.temporal.io/temporalio.worker.Replayer.html) checks its history. This affects workflows with a durability `event_stream_handler=` that are in flight across the upgrade, including ones paused waiting for a signal. Workflows without one, and workflows started after the upgrade, are unaffected.

    Before upgrading past either release, let those workflows finish, or keep workers on the earlier version deployed to serve them while new workflows start on the upgraded one, for example with [Temporal worker versioning](https://docs.temporal.io/production-deployment/worker-deployments/worker-versioning).

Alternatively, register [`ProcessEventStream`][pydantic_ai.capabilities.ProcessEventStream]. Its handler runs in workflow code and must be deterministic because it re-runs on workflow replay. Tool and final-output events arrive live, while model events are replayed from the final response after each model request completes. For examples, see the [streaming docs](../agent.md#streaming-all-events).

A durability `event_stream_handler=` and a separately registered `ProcessEventStream` are two distinct handlers, and each fires once. The durability handler receives live events inside the durable activity, while `ProcessEventStream` sees the buffered replay in workflow code.

A per-run handler passed to `Agent.run(event_stream_handler=...)` also runs workflow-side against replayed model events.

As the streaming model request activity, workflow, and workflow execution call all take place in separate processes, passing data between them requires some care:

- To get data from the workflow call site or workflow to the event stream handler, you can use a [dependencies object](#agent-run-context-and-dependencies).
- To get data from the event stream handler to the workflow, workflow call site, or a frontend, you can publish events to a [Workflow Stream](#streaming-events-to-a-frontend-with-workflow-streams) (recommended, no extra infrastructure), or use an external system that the event stream handler can write to and the event consumer can read from, like a message queue. You can use the dependency object to make sure the same connection string or other unique ID is available in all the places that need it.

#### Streaming events to a frontend with Workflow Streams

Rather than standing up a message queue, you can use Temporal's built-in [Workflow Streams](https://docs.temporal.io/develop/python/workflows/workflow-streams) as the transport: the workflow itself becomes the durable, offset-addressed channel that a consumer outside it subscribes to.

Set `event_stream_topic` on [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability] and host an [`AgentEventStream`][pydantic_ai.durable_exec.temporal.AgentEventStream] in your workflow. Setting the topic enables streaming on its own, and it's orthogonal to `event_stream_handler`: if you also pass a handler, it still sees every event.

```python {title="temporal_workflow_streams_workflow.py"}
from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from pydantic_ai import Agent
    from pydantic_ai_harness.temporal import (
        AgentEventStream,
        PydanticAIWorkflow,
        TemporalDurability,
    )

durability = TemporalDurability(event_stream_topic='agent-events')
agent = Agent('{{ openai:medium }}', name='assistant', capabilities=[durability])


@workflow.defn
class AssistantWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [agent]  # registers the agent's activities with the worker

    @workflow.init
    def __init__(self, prompt: str) -> None:
        self.events = AgentEventStream()

    @workflow.run
    async def run(self, prompt: str) -> str:
        async with self.events:
            result = await agent.run(prompt)
        return result.output
```

A consumer that holds only a workflow handle then observes the run as it happens, with
[`stream_agent_events()`][pydantic_ai.durable_exec.temporal.TemporalDurability.stream_agent_events].
This and the following snippets continue the workflow module above (they use its `agent`, `durability` and workflow classes) and take a `client` connected with [`PydanticAIPlugin`][pydantic_ai.durable_exec.temporal.PydanticAIPlugin], as in the [first example](#durable-agent):

```python {title="temporal_workflow_streams_consumer.py" lint="skip"}
from uuid import uuid4

from temporalio.client import Client


async def relay_events(client: Client, prompt: str) -> str:
    handle = await client.start_workflow(
        AssistantWorkflow.run, prompt, id=f'assistant-{uuid4()}', task_queue='my-task-queue'
    )
    async for event in durability.stream_agent_events(client, handle, output_type=str):
        ...  # for a UI, `yield` it from a generator passed to `UIAdapter.transform_stream()`
    return await handle.result()
```

Assign each independent workflow chain a unique workflow ID. Continue-as-new keeps that ID across
the whole chain automatically, so do not reuse it for an unrelated workflow.

This is effectively a durable [`run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events] across the workflow boundary: the same [`AgentStreamEvent`][pydantic_ai.messages.AgentStreamEvent]s, in order, ending with the [`AgentRunResultEvent`][pydantic_ai.run.AgentRunResultEvent] that carries the run's result — except the events crossed into another process to get here. The `async for` therefore ends on its own when the run does; you don't need a separate signal to know when to stop. When the worker runs a later Pydantic AI version than the consumer, a consumer on v2.77 or later skips the event kinds it doesn't know yet, with a warning to upgrade, instead of failing the stream.

Leaving the `async with` block is what makes that work. A Workflow Stream is served by the workflow itself, so once the workflow returns, its stream can no longer be read and anything a subscriber hadn't polled yet is gone. The block holds the workflow open until a subscriber acknowledges the terminal event — automatically, from inside `stream_agent_events()`. Nobody watching is not an error: the wait is bounded by `drain_timeout` (30 seconds by default), and the workflow's result stays authoritative either way.

A model can stream a [`ThinkingPartDelta`][pydantic_ai.messages.ThinkingPartDelta] whose `provider_details` is a function that updates the part's details, rather than the details themselves. A function can't cross the workflow boundary, so that delta is published with `provider_details` set to `None`, and the part's final `provider_details` reach the consumer on its [`PartEndEvent`][pydantic_ai.messages.PartEndEvent].

##### Driving a UI protocol

Because the stream ends in an `AgentRunResultEvent`, it is exactly what a [`UIAdapter`][pydantic_ai.ui.UIAdapter] consumes, so an HTTP handler can start the workflow and serve a [UI event stream protocol](../ui/overview.md) straight off the topic — including `on_complete`, which receives the run result the same way it would for an in-process run.

The adapter's two jobs split across the boundary: the HTTP handler turns the request into a protocol stream, and the workflow rebuilds the run arguments from the same request body.

```python {title="temporal_workflow_streams_ui_workflow.py" test="skip - fragment: agent and the imports come from the examples above" lint="skip"}
@workflow.defn
class ChatWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [agent]

    @workflow.init
    def __init__(self, body: bytes) -> None:
        self.events = AgentEventStream()

    @workflow.run
    async def run(self, body: bytes) -> str:
        adapter = VercelAIAdapter(agent=agent, run_input=VercelAIAdapter.build_run_input(body))
        async with self.events:
            result = await agent.run(
                message_history=adapter.messages,
                deferred_tool_results=adapter.deferred_tool_results,
                conversation_id=adapter.conversation_id,
            )
        return result.output
```

The handler starts that workflow under an ID the frontend can come back to, and streams the topic:

```python {title="temporal_workflow_streams_ui_handler.py" lint="skip"}
from starlette.requests import Request
from starlette.responses import Response

from pydantic_ai.ui.vercel_ai import VercelAIAdapter


async def post_chat(request: Request) -> Response:
    body = await request.body()
    run_input = VercelAIAdapter.build_run_input(body)

    handle = await client.start_workflow(
        ChatWorkflow.run,
        body,
        id=f'chat-{run_input.id}-{uuid4()}',
        task_queue='my-task-queue',
    )

    adapter = VercelAIAdapter(agent=agent, run_input=run_input)
    events = durability.stream_agent_events(client, handle, output_type=str)
    return adapter.streaming_response(adapter.transform_stream(events))
```

The workflow is the queue. Starting it hands the run to a Temporal worker, and the HTTP request is only a subscriber to what that worker produces: it can go away without touching the run, Temporal retries the run's activities on its own, and the run survives the process that started it.

That also means the frontend can come back. Store the workflow ID alongside the conversation — under the same ownership you already enforce on the conversation itself — and a second endpoint reattaches a reconnecting client to a run it did not start:

```python {title="temporal_workflow_streams_ui_reattach.py" test="skip - fragment: Request, load_chat and client come from your web app" lint="skip"}
async def get_chat(request: Request) -> Response:
    # Resolve the run through the conversation the caller owns. A workflow ID taken
    # straight off the path would let anyone replay anyone else's conversation, since
    # a Temporal handle carries no authorization of its own.
    chat = await load_chat(request.path_params['chat_id'], user=request.state.user)
    handle = client.get_workflow_handle(chat.workflow_id)

    adapter = VercelAIAdapter(agent=agent, run_input=chat.run_input)
    events = durability.stream_agent_events(client, handle, output_type=str)
    return adapter.streaming_response(adapter.transform_stream(events))
```

Subscribing from the default `from_offset=0` replays every event the run has published so far and then continues live, so a refreshed tab rebuilds the whole message rather than picking up mid-sentence. A client that still holds what it received can pass `from_offset=offset + 1` instead and take the rest as a continuation; see [Reconnecting](#reconnecting).

The window is bounded: a run whose terminal event nobody acknowledges finishes after the `AgentEventStream`'s `drain_timeout` (30 seconds by default), and its stream goes with it. A client that reconnects later than that gets the run's outcome from `handle.result()` rather than from the topic; raise `drain_timeout` if your clients need a longer window.

##### Reconnecting

Workflow Streams are offset-addressed, so a consumer that drops can resume where it left off — which is more than ordinary in-process streaming can offer. Checkpoint [`offset`][pydantic_ai.durable_exec.temporal.DurableAgentRunEvents.offset] as you go and reconnect with `from_offset=offset + 1`:

```python {title="temporal_workflow_streams_resume.py" test="skip - fragment: awaits at the top level, inside your own handler" lint="skip"}
from temporalio.service import RPCError

last_offset = -1
while True:
    events = durability.stream_agent_events(client, handle, from_offset=last_offset + 1)
    try:
        async for event in events:
            print(event)  # for a UI, `yield` it from a generator passed to `UIAdapter.transform_stream()`
            last_offset = events.offset
    except RPCError:
        continue  # the connection dropped: resubscribe at the next offset
    break  # the iterator ended on its own, so the run is over

return await handle.result()  # the output, or the workflow's failure
```

A clean end of the `async for` means the run is over, whether or not it produced a result:
`events.result` is the run's `AgentRunResult` on success and `None` when the workflow ended some
other way, and `handle.result()` propagates the failure or cancellation in that case. Only an
interrupted iteration is worth resubscribing for.

Offsets run over the whole stream rather than per topic, so a topic-filtered subscription sees gaps wherever the workflow published to another topic — which is why they have to be read off the stream rather than counted.

##### Choosing what to publish

A model stream emits a [`PartDeltaEvent`][pydantic_ai.messages.PartDeltaEvent] per token, and every published event stays in the workflow's state for the life of the run. To keep both cost and workflow size down, pass a [`WorkflowStreamTopic`][pydantic_ai.durable_exec.temporal.WorkflowStreamTopic] instead of a bare name and filter:

```python {title="temporal_workflow_streams_filter.py"}
from pydantic_ai.messages import PartDeltaEvent
from pydantic_ai_harness.temporal import TemporalDurability, WorkflowStreamTopic

TemporalDurability(
    event_stream_topic=WorkflowStreamTopic(
        'agent-events',
        events=lambda event: not isinstance(event, PartDeltaEvent),  # skip per-token deltas
    )
)
```

The terminal `AgentRunResultEvent` is always published, as it's what ends a subscription.

Under the hood, the live model stream is published by [`workflow_stream_event_handler()`][pydantic_ai.durable_exec.temporal.workflow_stream_event_handler], which returns a regular `EventStreamHandler` you can compose or wrap yourself. Prefer `event_stream_topic`: it also publishes the run's workflow-side events from workflow code and the terminal event that ends a subscription, neither of which a handler on its own can do.

!!! note "Caveats"
    - Workflow Streams add roughly 100ms of latency per roundtrip (tunable via the topic's `batch_interval`); they're suited to driving a UI, not to ultra-low-latency use cases like real-time voice.
    - Each `stream_agent_events()` subscription holds a long-poll against the Temporal service, so opening one per frontend connection scales your Temporal usage with your user count and can run into Temporal Cloud's connection limits. Run a single consumer per workflow run and fan its events out to frontend connections yourself (e.g. through pub/sub or an SSE broadcast); a subscription per subscriber works in development and falls over at the cap.
    - Model events are published from inside the model-request activity, so if that activity retries, its events are published again at new offsets. Each model event's [`origin`](../agent.md#replaced-responses) records which execution of the activity published it, so a consumer drops the events of an execution a later one supersedes, including late events an earlier execution publishes after the later one started. Events published from workflow code — tool events and the terminal event — are not affected, as replay rebuilds the log rather than appending to it.
    - The stream is durable, so events may be produced and consumed by processes running different Pydantic AI versions. Event shapes are stable within a major version; keep producer and consumer on the same major version.
    - One iterator covers one agent run. A workflow that runs the agent repeatedly publishes a terminal event per run, so a consumer that wants the next one reconnects with `from_offset=offset + 1`.
    - The terminal event is published after every capability has transformed the result, but before the run lifecycle's own finalization, which nothing in the capability system wraps. A run cancelled at that last step publishes a result and then fails, so the workflow's return value stays the authoritative outcome.
    - The initial subscription is pinned to the requested workflow execution, but after continue-as-new the Temporal SDK follows the chain using an unpinned workflow ID. Do not reuse that workflow ID for an independent execution while a subscriber may still be following the chain, or it can attach to the new execution.
    - Live events reach consumers outside the workflow only; `run_stream_events()` inside workflow code still buffers.

Events emitted via [`ctx.emit()`][pydantic_ai.tools.RunContext.emit] from a tool, which runs inside an activity that can't reach the run's event stream, are recorded in the activity's result, and the workflow emits them when the activity completes, before the tool's [`FunctionToolResultEvent`][pydantic_ai.messages.FunctionToolResultEvent]. A replay emits them again from the recorded result, and only the attempt that completes counts. This covers both [custom events](../agent.md#custom-events) emitted by application tools and [capability events](../capabilities/overview.md#capability-events) emitted by a capability's own tools or its [`@durable_operation`][pydantic_ai.capabilities.durable_operation] methods. Emitting from an event stream handler, or emitting a capability event that's dispatched immediately from any activity, raises a `UserError`: emit those from [capability](../capabilities/overview.md) hooks, which run in the workflow, instead.

Capability listeners registered with [`@on_event`][pydantic_ai.capabilities.on_event] run in workflow code rather than in a durable unit, so they re-run on every workflow replay and must be deterministic. Keep I/O in a durability `event_stream_handler=`, which runs in its own activity.

[State functions](../capabilities/custom.md#state) (`get_state()` and `@agent.state` or `@capability.state` functions) also run in workflow code and must be deterministic. Read values from `deps`, or fetch them through a [durable operation](../capabilities/custom.md#durable-capability-operations).

[`Agent.run_stream_sync()`][pydantic_ai.agent.Agent.run_stream_sync] is not for workflow code: it requires no running event loop and wraps `run_stream()`. Under [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability], use the buffered async streaming APIs above or [`Agent.run()`][pydantic_ai.agent.Agent.run] with an event stream handler. Outside a workflow, an agent with `TemporalDurability` behaves like a normal agent, so `run_stream_sync()` works as usual. (Wrapper `TemporalAgent` forbids `run_stream` inside workflows — use `run` + event stream handler there.)

### Cancellation

Because the model stream is consumed inside the activity, cancelling it from the workflow side (e.g. with [`AgentStream.cancel()`][pydantic_ai.result.AgentStream.cancel]) is not available across the durable boundary. To stop an in-flight model request, cancel the Temporal workflow: the cancellation is delivered to the activity (via its heartbeats), which cancels any server-side job before the activity completes.

Whole-run cancellation (see [Cancelling a Run](../agent.md#cancelling-a-run)) follows the same split, with Temporal-specific consequences:

- Calling [`AgentRun.cancel()`][pydantic_ai.run.AgentRun.cancel] from workflow code raises [`RunCancelled`][pydantic_ai.exceptions.RunCancelled] as an ordinary application outcome: a workflow that catches it completes normally rather than ending as *Cancelled*, and the run remains replay-deterministic. An uncaught `RunCancelled` fails the workflow as a typed application error, and the run state does not cross the failure boundary -- catch it inside the workflow if you need [`all_messages()`][pydantic_ai.exceptions.RunCancelled.all_messages].
- [`RunContext.cancel()`][pydantic_ai.tools.RunContext.cancel] requires being in the same process as the run, so calling it from a tool running inside an activity raises a clear [`UserError`][pydantic_ai.exceptions.UserError] instead of hanging.
- A [`CancellationToken`][pydantic_ai.CancellationToken] lets an external actor (a user hitting "stop") cancel the run first-party without cancelling the workflow, when the token is created in workflow code and fired from a [`@workflow.signal`](https://docs.temporal.io/develop/python/message-passing#signals) handler (see below). Uncaught, the resulting `RunCancelled` fails the workflow just like with `AgentRun.cancel()`.
- Cancelling the Temporal workflow itself remains an external cancellation: `CancelledError` keeps propagating and the workflow still ends as *Cancelled*.

A signal handler runs on the workflow event loop and is recorded in history, so a token fired from one cancels the run at the same point on replay. Only fire the token from a signal handler (or other workflow code). Fired from anywhere else -- another thread, an activity, or code outside the workflow -- while a run is using it, it raises a [`UserError`][pydantic_ai.exceptions.UserError] and leaves the run and the token untouched, since that cancellation couldn't be replayed. Fired from elsewhere before any run has taken it, it can't be detected: the run then starts already cancelled at a point history doesn't record, and the workflow won't replay.

```python {title="temporal_signal_cancellation.py" requires="temporal_durability.py"}
from temporalio import workflow

from pydantic_ai import CancellationToken, RunCancelled
from pydantic_ai_harness.temporal import PydanticAIWorkflow

with workflow.unsafe.imports_passed_through():
    from temporal_durability import agent


@workflow.defn
class MyAgentWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [agent]

    def __init__(self) -> None:
        self.cancellation_token = CancellationToken()

    @workflow.run
    async def run(self, prompt: str) -> str:
        try:
            result = await agent.run(prompt, cancellation_token=self.cancellation_token)
            return result.output
        except RunCancelled:
            return 'The run was cancelled.'

    @workflow.signal
    def cancel(self) -> None:
        self.cancellation_token.cancel()
```

An external actor then cancels the run by signalling the workflow: `await handle.signal(MyAgentWorkflow.cancel)`. A signal that arrives before the run starts cancels it as soon as it does. A cancelled token stays cancelled, so a workflow that runs the agent more than once (e.g. once per chat turn) should create a fresh token before each run.

#### What a cancelled stream keeps

By default, cancelling a run while its model request activity streams stops it at once, and the streamed output is lost: [`RunCancelled.all_messages()`][pydantic_ai.exceptions.RunCancelled.all_messages] ends with an empty [`ModelResponse`][pydantic_ai.messages.ModelResponse] with `state='interrupted'`, even though your frontend may already have received the text through [Workflow Streams](#streaming-events-to-a-frontend-with-workflow-streams). The model request activity uses Temporal's default `ActivityCancellationType.TRY_CANCEL`, so the workflow doesn't wait for the activity's result.

To keep what was streamed, set `cancellation_type=ActivityCancellationType.WAIT_CANCELLATION_COMPLETED` in `model_activity_config`. A run then cancelled by its [`CancellationToken`][pydantic_ai.CancellationToken], by cancelling the workflow, or by `asyncio.wait_for()` waits for the activity, which returns what the stream produced when the cancellation reaches it. The message history keeps it as the run's last [`ModelResponse`][pydantic_ai.messages.ModelResponse], with `state='interrupted'`, as a cancelled run does outside durable execution: read it from `RunCancelled.all_messages()`, or from [`RunCancelled.from_cancellation()`][pydantic_ai.exceptions.RunCancelled.from_cancellation] after a workflow cancel or `wait_for()`.

```python {title="temporal_keep_partial.py"}
from datetime import timedelta

from temporalio.workflow import ActivityCancellationType, ActivityConfig

from pydantic_ai import Agent, CancellationToken, ModelResponse, RunCancelled
from pydantic_ai_harness.temporal import TemporalDurability

agent = Agent(
    '{{ openai:medium }}',
    name='support',
    capabilities=[
        TemporalDurability(
            model_activity_config=ActivityConfig(
                cancellation_type=ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
                heartbeat_timeout=timedelta(seconds=10),  # (1)!
            )
        )
    ],
)


async def run_until_cancelled(prompt: str, token: CancellationToken) -> ModelResponse | None:  # (2)!
    try:
        await agent.run(prompt, cancellation_token=token)
    except RunCancelled as exc:
        last = exc.all_messages()[-1]
        if isinstance(last, ModelResponse):  # (3)!
            return last  # state='interrupted', with what was streamed before the cancellation
    return None
```

1. A cancellation reaches the activity with its next heartbeat, so a shorter `heartbeat_timeout` stops the run sooner. See the cost below.
2. Call this from workflow code, with a token fired from a signal handler as shown above. After a workflow cancel or `wait_for()`, read the partial from `RunCancelled.from_cancellation()` instead.
3. A run cancelled before its first model request was sent ends with a `ModelRequest`, so there's no partial to keep.

The wait has a cost. A cancellation reaches the activity with its next heartbeat, which Temporal throttles to one per 80% of the activity's `heartbeat_timeout`, so the run can take that long to stop: about 24 seconds with the default `heartbeat_timeout` of 30 seconds. A shorter `heartbeat_timeout` makes cancelling faster.

The cancellation type applies to every cancellation of the activity, deadlines included: a [`request_timeout`](../timeouts.md#model-request-deadlines) and a run's [`timeout=`](#run-timeouts) wait for the activity too, so they can take as long to raise [`ModelRequestTimeout`][pydantic_ai.exceptions.ModelRequestTimeout] or [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut], and a fallback to another model, such as with the [`ModelFallback`](../capabilities/model-fallback.md#durable-execution) capability, starts only after that wait. A run's `timeout=` keeps the partial too: [`RunTimedOut.all_messages()`][pydantic_ai.exceptions.RunCancelled.all_messages] ends with it, as `RunCancelled.all_messages()` does. A `request_timeout` raises `ModelRequestTimeout`, an error that carries no run state, so the partial isn't handed back with it. Either way, an activity that streamed output before a cancellation reached it returns that output, so Temporal's history records it as completed rather than cancelled. An activity stopped by a worker shutting down, rather than by a cancellation, still fails and is retried.

### Run Timeouts

A run's [`timeout=`](../timeouts.md#bounding-a-whole-run) works inside a workflow. Its deadline is computed from `workflow.now()` and enforced with a workflow timer, so a replayed workflow computes the same deadline and fires the same timer. When it fires, the in-flight activity is cancelled according to its `cancellation_type`, and the run raises [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut] in workflow code. Like `RunCancelled`, an uncaught `RunTimedOut` fails the workflow as a typed application error, so catch it inside the workflow if you need [`all_messages()`][pydantic_ai.exceptions.RunCancelled.all_messages].

[`RunContext.deadline`][pydantic_ai.tools.RunContext.deadline] is serialized into activities, so an agent run by a tool inside an activity inherits the deadline too. The deprecated `TemporalAgent` rejects `timeout=`.

The deadline bounds the agent run, not the workflow: a workflow's `execution_timeout` would end it without recording the run's history, so keep using it only as a backstop.

### Counting Tokens Before a Request

With [`count_tokens_before_request=True`](../agent.md#usage-limits), the token count calls the provider in an `agent__{name}__model_count_tokens` activity ahead of each model request activity, configured like the model request activities. A model that can't count raises `NotImplementedError`, and a request it can't count raises [`UserError`][pydantic_ai.exceptions.UserError], in workflow code, without the activity being retried. `openai-codex:` and `openai-chatgpt:` models raise a `UserError` that is also a `NotImplementedError`, and it reaches workflow code as a `UserError`. Any other error from the count, another subclass of `UserError` included, fails the activity as it would fail a model request activity. A history recorded by an earlier version, which counted in workflow code, replays the same way: a `workflow.patched()` marker tells the two apart.

### Suspended Turns and Background Mode

Some providers can pause a model turn mid-flight (Anthropic `pause_turn`) or run it as a server-side job that's polled until it's ready ([OpenAI background mode](../models/openai.md#background-mode)). Pydantic AI transparently continues such a suspended turn until it completes. Each segment runs in a separate model request activity, while the workflow checkpoints the suspended [`ModelResponse`][pydantic_ai.messages.ModelResponse] and its background job ID between segments. The final response is merged and usage is recorded once. A [`message_history`](../message-history.md) ending in a suspended response resumes with that response passed to the first activity.

This has a few operational implications:

- **Timeouts and heartbeats**: size `start_to_close_timeout` and `heartbeat_timeout` for one provider round trip. A [`request_timeout`](../timeouts.md#model-request-deadlines) model setting covers all segments of the turn: it runs as a workflow timer, and cancels the in-flight activity when it fires. With the [`ModelFallback`](../capabilities/model-fallback.md#durable-execution) capability, each model it tries gets an activity and a workflow timer of its own. With a [`FallbackModel`](../models/overview.md#fallback-model), the deadlines run inside the activities instead, and the picked model's deadline carries over from one segment's activity to the next. A [`first_event_timeout`](../timeouts.md#waiting-for-the-first-event) always runs inside the activity, which is what sees the stream's events, and carries over the same way until the turn has produced output. Model request activities are given a default `heartbeat_timeout` of 30 seconds; see [Activity Configuration](#activity-configuration) for how heartbeating works across the other activities.
- **Retries and waits**: a failed segment retries independently. Delays between background polls use durable Temporal timers and do not consume activity wall-clock time.
- **Cancellation**: if an error abandons a suspended job, its provider teardown runs in a dedicated cancellation activity.
- **Batching**: [batched requests](../batch.md#durable-execution) work the same way: submitting a request and each check on its batch are separate activities, with durable timers between checks.

!!! note
    If you use a custom [`TemporalRunContext`][pydantic_ai.durable_exec.temporal.TemporalRunContext] subclass with your own `serialize_run_context`, keep including the `usage` and `usage_limits` fields: tools and capabilities running inside activities read them from the [`RunContext`][pydantic_ai.tools.RunContext], e.g. to adapt to the run's remaining [usage budget](../agent.md#usage-limits).

### Continuing as New for Long-Running Agents

A Temporal workflow's execution history is capped at around 50,000 events or 50MB. An agent run with enough turns can eventually hit that ceiling. Temporal's answer is [`continue_as_new`](https://docs.temporal.io/develop/python/continue-as-new), which completes the current workflow execution and starts a fresh one with a clean history while carrying forward the arguments you provide.

[`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability] can do this at a point the agent can resume from. Pass `continue_as_new`, a sync or async function that receives the run's [`RunContext`][pydantic_ai.tools.RunContext]. Just before each model request, the capability checks `workflow.info().is_continue_as_new_suggested()`. If Temporal suggests continuing, it calls your function, which calls `workflow.continue_as_new()` with the arguments your workflow's `@workflow.run` method needs to resume, including the conversation so far. At that point, every tool result from the previous step is already in the history and nothing is in flight.

The Temporal server decides when to suggest continuing, based on the history's event count and size. To continue earlier or later, tune its `limit.historyCount.suggestContinueAsNew` and `limit.historySize.suggestContinueAsNew` [dynamic config](https://docs.temporal.io/references/dynamic-configuration) values, which can be set per namespace.

As an async function, yours can first [execute an activity](https://docs.temporal.io/develop/python/core-application#activity-execution), for example to store the history somewhere else and pass a reference instead. It can also return without calling `workflow.continue_as_new()` to wait for a condition only your application can judge; it is then called again before the next model request. Setting `continue_as_new=None`, the default, leaves the feature disabled.

When the run continues, the events it emitted for that model request, like the [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent] of [queued messages](../message-history.md#injecting-messages-mid-run) the request delivers, reach your `on_event` listeners, `event_stream_handler` and `event_stream_topic` before your function is called, from the execution that emitted them. The new execution doesn't emit them again, and if your function returns without continuing, the run doesn't deliver them a second time.

!!! warning "`continue_as_new` arguments share Temporal's per-payload size limit"
    Like activity and workflow inputs, each argument passed to `continue_as_new` counts against Temporal's per-payload size limit (see [Large Payloads](#large-payloads)), including the queued messages the example below hands over. Bound the history you carry, for example by compacting it with a history-processing capability like [`ProcessHistory`][pydantic_ai.capabilities.ProcessHistory], or [offload large payloads to your own storage](#offloading-payloads-to-your-own-storage).

```python {title="temporal_continue_as_new.py" test="skip - connects to a Temporal server"}
from dataclasses import dataclass

from temporalio import workflow
from temporalio.client import Client
from temporalio.worker import Worker

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.run import PendingMessagePriority
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_harness.temporal import (
    PydanticAIPlugin,
    PydanticAIWorkflow,
    TemporalDurability,
)


@dataclass
class QueuedMessages:
    priority: PendingMessagePriority
    messages: list[ModelMessage]


def continue_as_new(ctx: RunContext) -> None:
    queued = [
        QueuedMessages(priority=pending.priority, messages=pending.messages)
        for pending in ctx.pending_messages or []
    ]
    workflow.continue_as_new(
        args=[None, ctx.messages, ctx.usage, ctx.usage_limits, queued],
    )


agent = Agent(
    '{{ openai:medium }}',
    name='investigator',
    capabilities=[TemporalDurability(continue_as_new=continue_as_new)],
)


@workflow.defn
class InvestigatorWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [agent]

    @workflow.run
    async def run(
        self,
        prompt: str | None,
        message_history: list[ModelMessage] | None = None,
        usage: RunUsage | None = None,
        usage_limits: UsageLimits | None = None,
        queued: list[QueuedMessages] | None = None,
    ) -> str:
        async with agent.iter(
            prompt,
            message_history=message_history,
            usage=usage,
            usage_limits=usage_limits,
        ) as agent_run:
            for item in queued or []:
                agent_run.enqueue(*item.messages, priority=item.priority)
            async for _ in agent_run:
                pass
            assert agent_run.result is not None
            return agent_run.result.output


async def main():
    client = await Client.connect('localhost:7233', plugins=[PydanticAIPlugin()])
    async with Worker(client, task_queue='investigator', workflows=[InvestigatorWorkflow]):
        await client.execute_workflow(
            InvestigatorWorkflow.run,
            args=['Start the investigation.'],
            id='investigator-1',
            task_queue='investigator',
        )
```

The continuation passes `None` as the prompt: the carried-over history already ends with the request the model was about to receive (such as the latest tool results), so the new run sends it as is instead of adding a new user message.

Carrying `usage` and `usage_limits` across the boundary keeps [usage limits](../agent.md#usage-limits) like `request_limit` bounding the whole logical run rather than resetting on each continuation. A continuation passes `usage_limits` explicitly, even when the first run used the defaults, so it never emits the [`RequestLimitApproachingWarning`][pydantic_ai.exceptions.RequestLimitApproachingWarning] a default-limit run gives near its `request_limit`. `message_history`, `usage`, `usage_limits`, and the queued messages are ordinary workflow arguments here, not a feature of `TemporalDurability` itself. The function and the `@workflow.run` signature that receives them are yours to shape.

[Messages still queued](../message-history.md#injecting-messages-mid-run) live in the run's queue, not in its history, so carrying `ctx.messages` alone would drop them. `ctx.pending_messages` holds what the run hasn't delivered yet, and the successor puts it back with [`AgentRun.enqueue()`][pydantic_ai.run.AgentRun.enqueue] before the first model request, which is why the example iterates the run with [`iter()`][pydantic_ai.agent.AbstractAgent.iter] instead of calling `run()`. Each message keeps the priority it was enqueued with, so a `'when_idle'` follow-up still waits until the agent would otherwise end. By the time your function is called, `'asap'` messages have already been delivered into the request that was about to be sent, so they're part of the carried history and no longer queued: carrying the queue doesn't deliver them twice. An async function of yours should read `ctx.pending_messages` after its awaits, not before: a message enqueued while it awaited an activity is in the queue by then, and snapshotting the queue earlier loses it.

The handover is by value, so some of what the queue tracked doesn't survive it: each message is enqueued again under a new `enqueue_id`, so an ID an earlier execution handed out no longer [dequeues it or changes its priority](../message-history.md#dequeuing-a-message-or-changing-its-priority); a message queued with `placement='before_prompt'` comes back as the default `'append'`, since complete messages are re-enqueued as themselves; and a message that would have been delivered next to a tool call's result is delivered as its own request instead. A message enqueued after `workflow.continue_as_new()` has been called isn't carried at all: the successor's arguments are fixed at that point.

#### Workflows that run the agent many times

`continue_as_new` is scoped to a single run: it's called from inside one run, with that run's `RunContext`, so it can carry that run's conversation forward but knows nothing about the rest of the workflow. That doesn't help a workflow whose history grows because it fans out many small runs, say one per document. Check `workflow.info().is_continue_as_new_suggested()` yourself between runs instead, and continue with the work that's left:

```python {title="temporal_continue_as_new_fan_out.py"}
from temporalio import workflow

from pydantic_ai import Agent
from pydantic_ai_harness.temporal import PydanticAIWorkflow, TemporalDurability

summarizer = Agent(
    '{{ openai:medium }}',
    name='summarizer',
    capabilities=[TemporalDurability()],
)


@workflow.defn
class SummarizeWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [summarizer]

    @workflow.run
    async def run(
        self, documents: list[str], summaries: list[str] | None = None
    ) -> list[str]:
        summaries = summaries or []
        for i, document in enumerate(documents):
            if workflow.info().is_continue_as_new_suggested():
                workflow.continue_as_new(args=[documents[i:], summaries])
            result = await summarizer.run(f'Summarize: {document}')
            summaries.append(result.output)
        return summaries
```

Alternatively, run each agent run in a [child workflow](https://docs.temporal.io/develop/python/child-workflows) of its own, started with `workflow.execute_child_workflow()`. Its model requests and tool calls are then recorded in the child's history, and the parent's history grows by only a few events per run.

### Sending messages to a running workflow

Attach [`Inbox`][pydantic_ai.capabilities.Inbox] (without a `source`) alongside
[`TemporalDurability`][pydantic_ai_harness.temporal.TemporalDurability] to let external callers fold
mid-run messages into an active workflow via
[`send_to_run`][pydantic_ai_harness.temporal.send_to_run]:

```python {test="skip - connects to a Temporal server" gateway_toggle="skip"}
from temporalio import workflow
from temporalio.client import Client

from pydantic_ai import Agent
from pydantic_ai.capabilities import Inbox
from pydantic_ai_harness.temporal import PydanticAIWorkflow, TemporalDurability, send_to_run

agent = Agent(
    '{{ openai:medium }}',
    name='assistant',
    capabilities=[TemporalDurability(), Inbox()],
)


@workflow.defn
class AssistantWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [agent]

    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await agent.run(prompt)
        return result.output


async def steer(client: Client, workflow_id: str) -> None:
    status = await send_to_run(
        client,
        workflow_id,
        'Focus only on the EU region.',
        message_id='steer-1',
    )
    if status == 'not_running':
        # The run already ended (or hasn't entered Inbox yet); start a follow-up workflow instead.
        ...
```

`send_to_run` invokes a run-scoped Temporal Workflow Update so callers learn synchronously whether
an active run buffered the message (`'accepted'`) or no matching run is currently accepting
messages (`'not_running'`). `message_id` is deduplicated for the lifetime of the targeted run, and
idle runs incur zero Update history events. When running multiple concurrent agents inside one
workflow, pass `address=` to both `Inbox(address=...)` and `send_to_run(..., address=...)`.

If the run pauses on `DeferredToolRequests`, accepted messages are recorded in the paused history.
If the run instead pauses on `PendingModelResponse`, exits a finalized `run_stream()`, or fails
with an error, buffered messages remain on the closed `AgentRun.pending_messages` — which is
readable via `agent.iter()`, not via `agent.run()` or `run_stream()`. For application-owned
recovery across those exits, typed parts (such as `PeerMessagePart`), authorization, or
cross-engine mailbox transactions, pass a custom
[`InboxSource`][pydantic_ai.capabilities.InboxSource] instead (see
[Folding external messages into durable runs](../message-history.md#folding-external-messages-into-durable-runs)).

### Responses WebSocket connections

An OpenAI Responses model can reuse a [Responses WebSocket](../models/openai.md#responses-websockets) across model activities when the worker holds the registered model open. Install `pydantic-ai-slim[openai-realtime]`, set [`openai_transport='websocket'`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_transport], and enter the model around the worker's lifetime:

```python {test="skip - connects to a Temporal server" gateway_toggle="skip"}
from temporalio import workflow
from temporalio.client import Client
from temporalio.worker import Worker

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
from pydantic_ai_harness.temporal import PydanticAIPlugin, PydanticAIWorkflow, TemporalDurability

model = OpenAIResponsesModel(
    '{{ openai:medium.name }}',
    settings=OpenAIResponsesModelSettings(openai_transport='websocket', max_retries=0),
)
agent = Agent(model, name='triage', capabilities=[TemporalDurability()])


@workflow.defn
class TriageWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [agent]

    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await agent.run(prompt)).output


async def main():
    client = await Client.connect('localhost:7233', plugins=[PydanticAIPlugin()])
    async with model:
        async with Worker(client, task_queue='triage', workflows=[TriageWorkflow]):
            await client.execute_workflow(
                TriageWorkflow.run,
                'Triage this request.',
                id='triage-1',
                task_queue='triage',
            )
```

Each activity still checkpoints its result independently. Activities borrow the socket only on the event loop where an outer model context holds it; without that owner, or for a model created only inside an activity, requests use HTTP. Capacity overflow also uses HTTP. Set [`max_retries=0`][pydantic_ai.settings.ModelSettings.max_retries] when Temporal owns the retry budget; this disables transport retries for both WebSocket requests and HTTP overflow, compaction and token counting.

Connections are worker-local resources. A replacement worker uses its own model and connection; it can resend the retained conversation when a previous response is unavailable on that connection. Keep the full message history, especially with [`openai_store=False`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_store]. Replaying completed activities uses their recorded results without opening a connection or sending another model request.

With [instrumentation](../logfire.md) enabled, inspect `pydantic_ai.transport` on the model activity span within each request's `chat` span. It records `'websocket'` for a socket request or `'http'` for HTTP fallback in WebSocket mode.

### Model Selection at Runtime

[`Agent.run(model=...)`][pydantic_ai.agent.Agent.run] normally supports both model strings (like `'{{ openai:medium }}'`) and model instances. Under Temporal, a model instance can't be serialized for the replay mechanism, and rebuilding one from its `model_id` string would build a *different* model — the same model name on whatever provider the worker's environment implies, so the request would go to another endpoint with other credentials. An instance that isn't registered ahead of time is therefore rejected with a `UserError`. There are two ways to use a specific instance inside a workflow:

- pre-register it by passing a `models` dict to [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability], then reference it by name or by passing the registered instance directly to `agent.run(model=...)`;
- pass a model-name string and build the instance on the worker with a [`ResolveModelId`](../capabilities/resolve-model-id.md) capability — the right choice when the model depends on the run's `deps`, e.g. per-user credentials.

Model-name strings themselves never need registering. The agent's own model, set at construction, is always available as the default; the agent must have a model set when it's created, or a capability that supplies one, like [`ModelFallback`](../capabilities/model-fallback.md) or [`SelectModel`](../capabilities/select-model.md). The models a `ModelFallback` falls back to follow the same rules: a model-name string is built on the worker, and a model instance is registered in `models` and given to `ModelFallback` by name, as in [Model Fallback](../capabilities/model-fallback.md#durable-execution).

Model strings work as expected. To customize how a model string is built — a custom provider, API keys injected from configuration, per-user credentials carried on the run's `deps` — add a [`ResolveModelId`](../capabilities/resolve-model-id.md) capability before `TemporalDurability`: it gets first crack at every string, both at run setup and when the model is rebuilt inside the activity, where the resolver runs again with the run's actual `deps`. Since the resolver re-runs on the worker, it must be deterministic for a given `(model_id, deps)` and must not perform external I/O — carry credentials on `deps` or close over configuration loaded at startup.

To use a test model with an agent built at module level, register it in your test setup with `register_model()` on the same `TemporalDurability` instance, then select it with [`agent.override(model=...)`][pydantic_ai.agent.Agent.override], by key or by that instance. Two things differ from DBOS and Prefect, because the workflow runs on the worker:

- `agent.override(model=...)` sets a context variable, so enter it inside the workflow body, around the `agent.run` call, not around `client.execute_workflow`.
- Temporal's sandboxed workflow runner re-imports your agent's module, so a registration made in test setup doesn't reach the workflow. Run the test worker with `workflow_runner=UnsandboxedWorkflowRunner()`, so the workflow uses the same agent and registry. The model activity then resolves the registered key in the test process.

Here's an example showing how to pre-register and use multiple models:

```python {title="multi_model_temporal.py"}
import os

from temporalio import workflow

from pydantic_ai import Agent
from pydantic_ai.capabilities import ResolveModelId
from pydantic_ai.models import Model, ModelResolutionContext, infer_model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai_harness.temporal import PydanticAIWorkflow, TemporalDurability

# Create models from different providers
default_model = OpenAIResponsesModel('{{ openai:medium.name }}')
fast_model = AnthropicModel('{{ anthropic:small.name }}')
reasoning_model = GoogleModel('{{ google:large.name }}')


# Optional: customize how model-name strings are built.
def resolve_model(ctx: ModelResolutionContext, model_id: str) -> Model | None:
    if model_id.startswith('openai:'):
        provider = OpenAIProvider(api_key=os.environ['OPENAI_API_KEY'])
        return infer_model(model_id, provider_factory=lambda _: provider)
    return None  # everything else takes the default `infer_model` path


agent = Agent(
    default_model,
    name='multi_model_agent',
    capabilities=[
        ResolveModelId(resolve_model),  # Optional
        TemporalDurability(
            models={
                'fast': fast_model,
                'reasoning': reasoning_model,
            },
        ),
    ],
)


@workflow.defn
class MultiModelWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [agent]

    @workflow.run
    async def run(self, prompt: str, use_reasoning: bool, use_fast: bool) -> str:
        if use_reasoning:
            # Select by registered name
            result = await agent.run(prompt, model='reasoning')
        elif use_fast:
            # Or pass the registered instance directly
            result = await agent.run(prompt, model=fast_model)
        else:
            # Or pass a model string (resolved by `ResolveModelId` if it matches)
            result = await agent.run(prompt, model='{{ openai:small }}')
        return result.output
```

### Toolsets at Runtime

Pass every executing toolset that needs durable wrapping to the agent constructor so its activities can be registered with the worker before the workflow runs. This includes [`DynamicToolset`][pydantic_ai.toolsets.DynamicToolset]: give it an explicit `id` and pass it to `Agent(toolsets=[...])`. The [`@agent.toolset`][pydantic_ai.agent.Agent.toolset] decorator registers after the engine's durable units were created, so under [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability] using it inside a workflow raises a `UserError`. The deprecated `TemporalAgent` doesn't run this check: inside a workflow it runs the toolset list frozen at wrap time, so a toolset registered that late is silently left out of the run.

Additional toolsets can be passed per run via `agent.run(toolsets=...)`, but only toolsets that don't need durable wrapping are supported: non-executing toolsets like [`ExternalToolset`][pydantic_ai.toolsets.ExternalToolset], whose tools are executed outside the agent run, and [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset]s whose tools all opt out of activity wrapping with [`metadata={'temporal': False}`](#per-tool-activity-config), or are async and set [`durable=False`](../durable_execution/overview.md#running-a-tool-outside-the-durable-unit). Other executing toolsets ([`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset] and [`MCPToolset`][pydantic_ai.mcp.MCPToolset]) and dynamic toolsets must be set when constructing the agent so their activities can be registered with the worker before the workflow runs; passing them at runtime raises a `UserError`.

Toolsets swapped in with [`agent.override(toolsets=...)`][pydantic_ai.agent.AbstractAgent.override] inside a workflow are held to the same rule, as they also arrive after the agent's activities were registered. A toolset added at runtime also cannot reuse the `id` of one the agent was constructed with, as the `id` is what identifies which registered toolset's activity a tool call is dispatched to.

### Limiting Tool Concurrency

Set `max_tool_concurrency` on [`Agent`][pydantic_ai.Agent] to bound the number of tool activities
scheduled concurrently by each workflow:

```python {title="temporal_tool_concurrency.py"}
from pydantic_ai import Agent
from pydantic_ai_harness.temporal import TemporalDurability

agent = Agent(
    'openai:gpt-5',
    name='bounded_agent',
    max_tool_concurrency=8,
    capabilities=[TemporalDurability()],
)
```

Use an integer or [`ConcurrencyLimit`][pydantic_ai.ConcurrencyLimit], which creates a fresh limiter
for every run and is safe for workflow replay. Do not pass a process-shared concurrency limiter
unless its acquisition behavior is deterministic under Temporal workflow replay.

Tool execution ordering remains controlled by
[`Agent.parallel_tool_call_execution_mode()`][pydantic_ai.agent.AbstractAgent.parallel_tool_call_execution_mode].
Temporal needs no durability-specific ordering setting: its default parallel completion order is
recorded in workflow history and replays deterministically.

## Activity Configuration

Temporal activity configuration, like timeouts and retry policies, can be customized by passing [`temporalio.workflow.ActivityConfig`](https://python.temporal.io/temporalio.workflow._activities.ActivityConfig.html) objects to the [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability] constructor:

- `activity_config`: The base Temporal activity config to use for all activities. If no config is provided, a `start_to_close_timeout` of 60 seconds is used.
- `model_activity_config`: The Temporal activity config to use for model request activities. This is merged with the base activity config. Model request activities carry the [durable-execution retry layer](../retries.md#the-layers): Temporal's default `RetryPolicy.maximum_attempts` of `0` means unbounded re-execution of the model request — see [Retry multiplication](../retries.md#retry-multiplication) for how it stacks with the SDK client's and transport's retries.
- `event_stream_handler_activity_config`: The Temporal activity config to use for event stream handler activities. This is merged with the base activity config.
- `toolset_activity_config`: The Temporal activity config to use for get-tools and call-tool activities for specific toolsets identified by ID. This is merged with the base activity config.

Because `ActivityConfig` is a `TypedDict`, a misspelled or misplaced key is not caught at runtime by Python and would only fail once the config is handed to Temporal inside the workflow, where the failure is retried indefinitely. Config keys are therefore checked when [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability] is constructed, so a key Temporal doesn't know raises a `UserError` up front.

Per-tool activity config lives on the tool itself — see [Per-tool activity config](#per-tool-activity-config) below.

Every activity Pydantic AI registers heartbeats in the background while it runs, so that a long-but-healthy activity isn't mistaken for a crashed worker and so that cancelling the Temporal workflow can be delivered to it — see [Streaming](#streaming) for how that stops an in-flight model request. Only model request activities get a `heartbeat_timeout` by default, of 30 seconds; setting one on any other activity is up to you.

!!! warning "Don't set a `heartbeat_timeout` on activities that can block the event loop"
    Heartbeats are emitted from a background task, so an activity that occupies the event loop without yielding — a CPU-bound tool function, say — stops beating and has its attempt failed once the timeout elapses. Such an activity is better served by `start_to_close_timeout` alone.

### Per-tool activity config

Per-tool activity config lives on the tool's [`metadata`][pydantic_ai.toolsets.FunctionToolset.tool] field — [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability] looks for a `'temporal'` key. You can set the metadata directly on the tool definition, or apply it across a selection of tools via the [`SetToolMetadata`][pydantic_ai.capabilities.SetToolMetadata] capability. See the [capabilities documentation][pydantic_ai.capabilities.SetToolMetadata] for the full selector vocabulary.

```python {title="temporal_per_tool_config.py"}
from datetime import timedelta

from temporalio.workflow import ActivityConfig

from pydantic_ai import Agent
from pydantic_ai.capabilities import SetToolMetadata
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness.temporal import TemporalDurability

toolset = FunctionToolset(id='research')


@toolset.tool_plain(metadata={'temporal': ActivityConfig(start_to_close_timeout=timedelta(minutes=5))})  # (1)!
async def fetch_paper(arxiv_id: str) -> str:
    ...


@toolset.tool_plain(metadata={'temporal': False})  # (2)!
async def now() -> str:
    ...


agent = Agent(
    '{{ openai:medium }}',
    name='research',
    toolsets=[toolset],
    capabilities=[
        SetToolMetadata(  # (3)!
            tools=['fetch_paper', 'fetch_dataset'],
            temporal=ActivityConfig(start_to_close_timeout=timedelta(minutes=5)),
        ),
        TemporalDurability(),
    ],
)
```

1. Inline: declare the activity config alongside the tool definition. Per-tool config merges on top of the toolset and base configs.
2. Set `'temporal': False` to skip activity wrapping entirely (only valid for `async` tools — sync tools always need an activity since threads aren't deterministic).
3. Selector-based: [`SetToolMetadata`][pydantic_ai.capabilities.SetToolMetadata] applies the same metadata across a selection of tools (`'all'`, a name list, a dict, or a callable).

The opt-out applies to function and dynamic tools only. MCP tools perform I/O and always run in
their Temporal activity, so `metadata={'temporal': False}` on an MCP tool raises a `UserError`.

A tool that [submits the run's output](../output.md#submit-output) with `ctx.submit_output()` needs this opt-out, as it can't submit from its own activity.

To keep an async function tool out of its activity on any engine, set the engine-neutral
[`durable=False`](../durable_execution/overview.md#running-a-tool-outside-the-durable-unit) instead. A `'temporal'`
key on the same tool wins.

!!! tip "Configuring third-party tools"
    [`SetToolMetadata`][pydantic_ai.capabilities.SetToolMetadata] is the recommended path when the activity config doesn't belong on the tool definition — for example, tools defined in third-party packages, or a group of tools that share the same timeout profile but live in different files.

### Child workflows

An async function tool can run as a Temporal child workflow instead of an activity. This is useful
when the tool runs a nested agent with its own `TemporalDurability`: the nested model requests and
tool calls remain durable operations with their own timeouts and retries, recorded in the child's
separate workflow history instead of growing the parent's.

Set the `'temporal'` metadata value to a dictionary whose only key is `'child_workflow'`. Its value
accepts the same options as [`workflow.start_child_workflow()`](https://python.temporal.io/temporalio.workflow.html#start_child_workflow):

```python {title="temporal_child_workflow.py"}
from datetime import timedelta

from temporalio import workflow
from temporalio.workflow import ChildWorkflowConfig

from pydantic_ai import Agent
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness.temporal import PydanticAIWorkflow, TemporalDurability

researcher = Agent(
    '{{ openai:medium }}',
    name='researcher',
    capabilities=[TemporalDurability()],
)

delegation = FunctionToolset(id='delegation')


@delegation.tool_plain(
    metadata={
        'temporal': {
            'child_workflow': ChildWorkflowConfig(execution_timeout=timedelta(minutes=10))
        }
    }
)
async def research(topic: str) -> str:
    """Research a topic in depth."""
    result = await researcher.run(f'Research: {topic}')
    return result.output


lead = Agent(
    '{{ openai:medium }}',
    name='lead',
    toolsets=[delegation],
    capabilities=[TemporalDurability()],
)


@workflow.defn
class LeadWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [lead, researcher]

    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await lead.run(prompt)
        return result.output
```

Each `research` call starts a child workflow, and the `researcher` agent's model requests and tool
calls are activities in that child's history rather than the parent's. List both agents in
`__pydantic_ai_agents__` (or pass an [`AgentPlugin`][pydantic_ai.durable_exec.temporal.AgentPlugin]
for each) so the worker registers the nested agent's activities as well as the child workflow
definition.

When `id` is omitted, the child workflow ID is the parent's workflow ID followed by a UUID generated
deterministically by the workflow. The `id`, `task_queue`, `execution_timeout`, `run_timeout`,
`task_timeout`, `id_reuse_policy`, `retry_policy`, `cron_schedule`, `cancellation_type`,
`parent_close_policy`, `memo`, `search_attributes`, `versioning_intent`, `static_summary`,
`static_details`, and `priority` options are passed through to Temporal. The tool body
runs as deterministic workflow code, so it must delegate I/O to durable operations, such as a nested
agent's activities. Child workflows are not supported for sync, dynamic, or MCP tools.

The child gets copies of what crosses into it, just like an activity: the tool arguments, `deps`, and
the [run context](#agent-run-context-and-dependencies), including its `usage`. The tool's result comes
back, along with the usage the child added to `ctx.usage`, so changes the child makes to `deps` or other
run context fields are lost. A tool that runs in the workflow itself, with
[`'temporal': False`](#per-tool-activity-config), shares the parent run's live `deps` and `RunContext`
instead. So a per-run budget the tool keeps in `deps`, like a cap on how often it runs, stops working
when the tool moves from the workflow into a child workflow. Enforce it from the parent, in a tool hook
like `before_tool_execute`, which runs in the parent's workflow code with its live `deps`, as in the
example below. What nested runs inherit from their parent is discussed in
[pydantic-ai#13135](https://github.com/pydantic/pydantic-ai/issues/13135).

#### Usage and usage limits

Usage the child adds to `ctx.usage`, for example through a nested run given `usage=ctx.usage`, is added
to the parent run's usage when the child's result arrives, including a `ModelRetry` or another
control-flow exception. The parent's [token and cost limits](../agent.md#usage-limits) are checked right
then, its request limit before its next request, and its tool call limit before the next batch of tool
calls the model requests.

- Inside the child, usage starts from the parent's usage when the child started. Parallel children don't
  see each other's usage, so together they can exceed a limit before the parent raises
  [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded].
- A child workflow that fails returns no usage, and neither does a failed attempt that Temporal retries.
- A workflow history recorded by an earlier version replays without adding the usage: a
  `workflow.patched()` marker tells the two apart.

Control-flow exceptions the tool body raises, like [`ModelRetry`][pydantic_ai.exceptions.ModelRetry],
[`ToolFailed`][pydantic_ai.exceptions.ToolFailed] and [`CallDeferred`][pydantic_ai.exceptions.CallDeferred],
cross back to the parent as the tool's result. Any other exception fails the child workflow. The child is retried according to its
`retry_policy`, except on errors a retry can't fix, such as a
[`UserError`][pydantic_ai.exceptions.UserError], which an activity doesn't retry either. The parent's
tool call then raises Temporal's `ChildWorkflowError`, not the `ActivityError` a failed activity raises,
with the original exception's class name in `cause.type`. A Temporal error the body doesn't catch, like
the `ActivityError` of a failed activity the body started itself, fails the child as it is, so it
arrives as the `ChildWorkflowError`'s `cause`.

Like any exception a tool raises, a `ChildWorkflowError` the parent doesn't handle ends the run. To
let the model see the failure and carry on instead, catch what you can in the tool body, which runs in
the child, and turn the rest into a tool result in an `on_tool_execute_error` hook, which runs in the
parent:

```python {title="temporal_child_workflow_errors.py"}
from dataclasses import dataclass
from typing import Any

from temporalio import workflow
from temporalio.exceptions import ApplicationError, ChildWorkflowError
from temporalio.workflow import ChildWorkflowConfig

from pydantic_ai import Agent, RunContext, ToolCallPart, ToolDefinition
from pydantic_ai.capabilities import Hooks, ValidatedToolArgs
from pydantic_ai.exceptions import ToolFailed, UsageLimitExceeded
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.temporal import PydanticAIWorkflow, TemporalDurability


@dataclass
class Budget:
    research_calls_left: int


researcher = Agent(
    '{{ openai:medium }}',
    name='researcher',
    capabilities=[TemporalDurability()],
)

delegation = FunctionToolset[Budget](id='delegation')


@delegation.tool_plain(metadata={'temporal': {'child_workflow': ChildWorkflowConfig()}})
async def research(topic: str) -> str:
    """Research a topic in depth."""
    try:
        result = await researcher.run(
            f'Research: {topic}',
            usage_limits=UsageLimits(request_limit=10),  # (1)!
        )
    except UsageLimitExceeded as e:
        raise ToolFailed(f'Research ran out of budget: {e}') from e  # (2)!
    return result.output


hooks = Hooks[Budget]()


@hooks.on.before_tool_execute(tools=['research'])
async def spend_research_budget(
    ctx: RunContext[Budget],
    *,
    call: ToolCallPart,
    tool_def: ToolDefinition,
    args: ValidatedToolArgs,
) -> ValidatedToolArgs:
    if ctx.deps.research_calls_left == 0:
        raise ToolFailed('No research budget left.')
    ctx.deps.research_calls_left -= 1  # (3)!
    return args


@hooks.on.tool_execute_error(tools=['research'])
async def report_child_failure(
    ctx: RunContext[Budget],
    *,
    call: ToolCallPart,
    tool_def: ToolDefinition,
    args: ValidatedToolArgs,
    error: Exception,
) -> Any:
    if isinstance(error, ChildWorkflowError):
        cause = error.cause  # (4)!
        reason = cause.type if isinstance(cause, ApplicationError) else cause
        raise ToolFailed(f'Research failed: {reason}')
    raise error


lead = Agent(
    '{{ openai:medium }}',
    name='lead',
    deps_type=Budget,
    toolsets=[delegation],
    capabilities=[hooks, TemporalDurability()],
)


@workflow.defn
class LeadWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [lead, researcher]

    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await lead.run(prompt, deps=Budget(research_calls_left=3))
        return result.output
```

1. The usage limit bounds the nested run inside the child, where its model requests happen.
2. The tool body runs in the child, so a failure it catches never fails the child workflow. [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] crosses back to the parent as a failed tool result the model sees.
3. This hook runs in the parent's workflow code, so the change to `deps` lasts for the whole run. The same change made in the tool body would be lost with the child's copy of `deps`.
4. For an exception the tool body raised, `cause.type` is its class name. A Temporal error, like the `ActivityError` of one of the nested agent's tools, is the `cause` itself. Either way, the failure becomes a failed tool result the model sees, rather than ending the run.

A worker registers a toolset's child workflow when the plugin configures it, if a tool in the
toolset has `child_workflow` metadata by then (tools added with `@agent.tool` included) or a
[`SetToolMetadata`][pydantic_ai.capabilities.SetToolMetadata] capability sets it. Workers for agents
without such tools register only their activities, as before. Metadata that first appears later,
for example from a capability that rewrites tool definitions during a run, fails the tool call
with a `UserError`.

[`AgentPlugin`][pydantic_ai.durable_exec.temporal.AgentPlugin] registers an agent's child
workflows on every worker it's passed to, including a worker that only runs activities, created
without `workflows`, which then also polls the task queue for workflow tasks. For such a worker,
use `AgentPlugin(agent, register_workflows=False)` to register only the agent's activities, and
register the child workflows on the worker that runs your workflows, through
[`PydanticAIPlugin`][pydantic_ai.durable_exec.temporal.PydanticAIPlugin] or `AgentPlugin(agent)`.

## Activity Retries

On top of the automatic retries for request failures that Temporal will perform, Pydantic AI and various provider API clients also have their own request retry logic. Enabling these at the same time may cause the request to be retried more often than expected, and a retry inside the activity waits out the provider's `Retry-After` there, holding the worker, rather than as Temporal's retry delay described below.

When using Temporal, it's recommended to not use [transport retries](../retries.md#transport-retries) and to turn off your provider API client's own retry logic, by setting [`ModelSettings['max_retries']`](../retries.md#setting-the-sdk-retry-count-per-request) to `0`, so the engine is the [one retry owner](../retries.md#choosing-one-retry-owner).

You can customize Temporal's retry policy using [activity configuration](#activity-configuration).

An exception a tool raises, other than a control-flow exception like `ModelRetry` or `ToolFailed`, reaches workflow code as Temporal's `ActivityError`, or as a `ChildWorkflowError` for a tool that runs as a [child workflow](#child-workflows), with the original exception's class name in `cause.type`.

A model error is different: with [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability], a [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError] a model request raises, such as a [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError], reaches workflow code as itself, with its fields, rather than as an `ActivityError`. A field value that isn't JSON-serializable, like an unusual response body, crosses as its string form. This applies to Pydantic AI's own error classes: a subclass you define still arrives as an `ActivityError`. That's what lets `on_model_request_error` hooks and other workflow-side code that handles model errors work the same with and without Temporal. Temporal still retries the failed activity according to its retry policy before the error reaches the workflow, and the original `ActivityError` is the rebuilt error's `__cause__`.

A retry policy and workflow code see a model error differently. Workflow code and capabilities get the [error category](../models/overview.md#handling-model-api-errors) class, so `except ModelTimeoutError` or `except ModelRateLimitError` works in a workflow. A retry policy's `non_retryable_error_types` only sees the error's `ApplicationError` type, which is `ModelHTTPError` for an error that has an HTTP status and `ModelAPIError` for any other category, the class it's raised as apart from its category. So a policy that names a category, like `'ModelRateLimitError'`, matches nothing. A policy that names `'ModelHTTPError'` or `'ModelAPIError'` matches what it did before the categories existed, except for errors that now get the HTTP status the provider uses for the same error, and so are now also raised as a `ModelHTTPError`: Bedrock stream exception events, from `ConverseStream` or from `AnthropicModel` on `AsyncAnthropicBedrock` (e.g. a throttling event as a 429), error objects inside an OpenAI-compatible or OpenAI Responses stream, Hugging Face Text Generation Inference's in-stream `OverloadedError`, and xAI's `INVALID_ARGUMENT` (as a 400). These now report `ModelHTTPError` instead of `ModelAPIError`. A [`ModelEmptyResponseError`][pydantic_ai.exceptions.ModelEmptyResponseError] or [`ModelInvalidResponseError`][pydantic_ai.exceptions.ModelInvalidResponseError] reports `UnexpectedModelBehavior`, which every retry policy treats as non-retryable, so Temporal fails the activity on its first attempt and leaves the response the model couldn't use to workflow code, like a [`ModelFallback`](../capabilities/model-fallback.md) capability. Likewise, a [`ModelFeatureUnsupportedError`][pydantic_ai.exceptions.ModelFeatureUnsupportedError], raised before sending a request the model's profile says it can't serve, reports `UserError`, so it's never retried, even when `non_retryable_model_errors` doesn't list it, and `ModelFallback` moves on to the next model.

Upgrading to this version changes what a workflow does when its model can't serve the output mode an `output_type` resolves to, such as Tool Output on a model without tools: the request now schedules a model activity that fails with this error, where before the workflow raised a `UserError` without scheduling one. A workflow in flight across the upgrade whose own code caught that `UserError` around `agent.run` and kept issuing commands needs [Temporal worker versioning](https://docs.temporal.io/production-deployment/worker-deployments/worker-versioning) or a [patch](https://python.temporal.io/temporalio.workflow.html#patched). Other workflows are unaffected.

Temporal doesn't retry a model error that another attempt at the same request can't fix. By default, `non_retryable_model_errors` on [`TemporalDurability`][pydantic_ai.durable_exec.temporal.TemporalDurability] lists:

- [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError], including [`ModelContextWindowExceededError`][pydantic_ai.exceptions.ModelContextWindowExceededError], [`ModelAuthenticationError`][pydantic_ai.exceptions.ModelAuthenticationError], [`ModelNotFoundError`][pydantic_ai.exceptions.ModelNotFoundError] and [`ModelSchemaTooComplexError`][pydantic_ai.exceptions.ModelSchemaTooComplexError]: the provider rejects the same request again. ([`ModelFeatureUnsupportedError`][pydantic_ai.exceptions.ModelFeatureUnsupportedError] is one too, but reports `UserError`, so it's never retried whatever this lists.)
- [`ModelQuotaExceededError`][pydantic_ai.exceptions.ModelQuotaExceededError]: the quota stays exhausted until it resets, often hours later.
- [`ModelRequestTimeout`][pydantic_ai.exceptions.ModelRequestTimeout]: the request's [deadline](../timeouts.md#model-request-deadlines) ran out, so there's no time left for another attempt.

A model error that's an instance of a listed class fails the model activity on its first attempt, whatever the retry policy says, and still reaches workflow code as its own class, where an `on_model_request_error` hook or the [`ModelFallback`](../capabilities/model-fallback.md) capability can act on it. Like other workflow code, such a hook and `ModelFallback`'s `fallback_on` handlers re-run on replay, so they must be [deterministic and free of I/O](../capabilities/model-fallback.md#durable-execution). Classes match with `isinstance`, so listing [`ModelUnavailableError`][pydantic_ai.exceptions.ModelUnavailableError] also covers [`ModelOverloadedError`][pydantic_ai.exceptions.ModelOverloadedError]. The `ApplicationError` type the retry policy sees doesn't change. Other model errors, like a rate limit, an overloaded model or a dropped connection, are retried according to the retry policy.

When the provider rejects the Native Output schema the model inferred as [too complex](../models/anthropic.md#schema-complexity-limits), workflow code attempts the request again in Tool Output, in a new activity. The switch lasts for the agent run: a new run, including one after continue-as-new, infers Native Output again and waits for the rejection once more. To skip that wait, wrap the output type in [`ToolOutput`][pydantic_ai.output.ToolOutput].

A list you pass replaces the default, so include the default classes you still want, or pass `()` to have the retry policy retry every model error:

```python {title="temporal_non_retryable_model_errors.py"}
from pydantic_ai import Agent
from pydantic_ai.exceptions import (
    ModelQuotaExceededError,
    ModelRequestRejectedError,
    ModelRequestTimeout,
    ModelUnavailableError,
)
from pydantic_ai_harness.temporal import TemporalDurability

agent = Agent(
    '{{ openai:medium }}',
    name='assistant',
    capabilities=[
        TemporalDurability(
            non_retryable_model_errors=[
                ModelRequestRejectedError,
                ModelQuotaExceededError,
                ModelRequestTimeout,
                ModelUnavailableError,  # (1)!
            ],
        ),
    ],
)
```

1. On top of the defaults, don't retry a model that's unavailable, for example to let `ModelFallback` move on to the next model straight away.

When a model error says how long to wait before trying again, in its [`retry_after`][pydantic_ai.exceptions.ModelAPIError.retry_after] (read from a `Retry-After` or `retry-after-ms` header, for example), Temporal waits that long before the next attempt of the model request activity, instead of the retry policy's backoff. The wait is capped at the retry policy's `maximum_interval`, which defaults to 100 times its `initial_interval` (100 seconds by default), so a provider asking for hours doesn't park the activity for hours. The retry policy's `maximum_attempts` and the activity's `schedule_to_close_timeout` still apply. To fail or [fall back](../capabilities/model-fallback.md) instead of waiting, list [`ModelRateLimitError`][pydantic_ai.exceptions.ModelRateLimitError] in `non_retryable_model_errors`.

A [`FallbackExceptionGroup`][pydantic_ai.exceptions.FallbackExceptionGroup], which a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] raises when all its models failed, is retried unless every error in it is non-retryable, counting the model activity's `non_retryable_model_errors`, the error types its retry policy's `non_retryable_error_types` names, and an [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning] raised for a `fallback_on` that names it: a chain whose models were all rate-limited or unavailable is retried, and one whose models all rejected the request isn't. When every retryable error in the group came with a provider's `Retry-After`, the next attempt waits the shortest of those waits, capped at the retry policy's `maximum_interval`, instead of the retry policy's backoff, as it would for a single model. A response a `fallback_on` response handler rejected, counted by [`ResponseRejected`][pydantic_ai.models.fallback.ResponseRejected], is retryable, as another attempt can get a different response; a handler that rejects every response is retried until the retry policy's `maximum_attempts` or the activity's timeout stops it. To fail such a chain on its first attempt instead, add `'FallbackExceptionGroup'` to the retry policy's `non_retryable_error_types`, or bound the retries with `maximum_attempts`.

!!! note "With `RetryOnModelErrors`"
    When the agent has the [`RetryOnModelErrors`](../capabilities/retry-on-model-errors.md) capability, it's the one that retries model errors, so the model request activity treats every model error as non-retryable: the error fails the activity on its first attempt and reaches the capability as its own class. A `non_retryable_model_errors` you pass has no effect then (one other than the default emits a `UserWarning` saying so), and a model error that `retry_on` doesn't name, like a `ModelServerError` with `retry_on=(ModelRateLimitError,)`, isn't retried by the activity's retry policy either. The policy still covers what never reaches the capability, like a worker crash or an activity timeout. The activity's retry policy is set when `TemporalDurability` binds to the agent, so `RetryOnModelErrors` has to be one of the capabilities the agent is built with: one that only a [`DynamicCapability`][pydantic_ai.capabilities.DynamicCapability] returns for the run raises a [`UserError`][pydantic_ai.exceptions.UserError] inside a workflow, as any capability passed to a run there does. See [Durable execution](../capabilities/retry-on-model-errors.md#durable-execution) on the capability's page.

    Adding `RetryOnModelErrors` to an agent changes the commands its workflows issue, with a timer and an activity for each retry, so treat it like any other change to workflow code: workflows already in flight need [Temporal worker versioning](https://docs.temporal.io/production-deployment/worker-deployments/worker-versioning) or a [patch](https://python.temporal.io/temporalio.workflow.html#patched).

## Telemetry

`TemporalDurability` emits no spans of its own: Pydantic AI's agent run, model request, and tool spans come from core, and Temporal records the workflow and activity history. Passing core's [`LogfirePlugin`](#observability-with-logfire) to `Client.connect()` also traces Temporal's workflows and activities and exports Temporal metrics, and makes tracing replay-safe, so replaying workflow history doesn't emit duplicate spans. The integration is the one in [`pydantic_ai.durable_exec.temporal`](https://github.com/pydantic/pydantic-ai/tree/main/pydantic_ai_slim/pydantic_ai/durable_exec/temporal/), re-exported here.

## Observability with Logfire

Temporal generates telemetry events and metrics for each workflow and activity execution, and Pydantic AI generates events for each agent run, model request and tool call. These can be sent to [Pydantic Logfire](../logfire.md) to get a complete picture of what's happening in your application.

To use Logfire with Temporal, you need to pass a [`LogfirePlugin`][pydantic_ai.durable_exec.temporal.LogfirePlugin] object to Temporal's `Client.connect()`:

```py {title="logfire_plugin.py" test="skip - connects to a Temporal server" noqa="F841"}
from temporalio.client import Client

from pydantic_ai_harness.temporal import LogfirePlugin, PydanticAIPlugin


async def main():
    client = await Client.connect(
        'localhost:7233',
        plugins=[PydanticAIPlugin(), LogfirePlugin()],
    )
```

By default, the `LogfirePlugin` will instrument Temporal (including metrics) and Pydantic AI and send all data to Logfire. Its tracing is replay-safe, so replaying workflow history does not emit duplicate spans; span and trace IDs come from Temporal's deterministic ID generator. The plugin makes Logfire's tracer provider replay-safe when you create a Temporal client, worker, or replayer, so configure Logfire before creating them: calling `logfire.configure()` afterwards turns replay-safety off again until you create another client, worker, or replayer. Temporal metrics are exported every 60 seconds. You can change the interval by passing a `datetime.timedelta` as `metric_periodicity` to the `LogfirePlugin` constructor.

If your application already called `logfire.configure()` itself, the plugin keeps that configuration instead of replacing it, so your scrubbing options, exporters, sampling, and console settings are left alone. To customize Logfire configuration and instrumentation, you can pass a `setup_logfire` function to the `LogfirePlugin` constructor and return a custom `Logfire` instance (i.e. the result of `logfire.configure()`). The plugin still makes the instance it returns replay-safe, and calls your function only once so that a `logfire.configure()` inside it doesn't reset Logfire on every client and worker. Your function controls Pydantic AI instrumentation, so the plugin doesn't instrument Pydantic AI for you.

Replay-safe tracing relies on Temporal's replay-safe tracer provider, which Temporal still marks experimental. If it causes problems in your setup, pass `replay_safe=False` to the `LogfirePlugin` constructor to trace through Logfire's regular tracer provider instead; replays then emit duplicate agent run and Temporal spans again, and a `setup_logfire` function is called on every client connect.

Independently of the plugin, Pydantic AI records a model request's or tool call's span, and a model request's token and cost metrics, only when the activity runs: replaying workflow history doesn't record them again, with Logfire or any other OpenTelemetry backend.

A [decision model](../models/decision.md)'s [`decide` spans](../logfire.md#decision-model-spans) are recorded inside the model activity only when the worker can see the agent's own instrumentation: `Agent.instrument_all()` (which the `LogfirePlugin` sets up), `agent.instrument`, or an `Instrumentation` capability on the agent. A run instrumented only through `agent.run(..., capabilities=[Instrumentation(...)])` gets no `decide` spans.

To disable sending Temporal metrics to Logfire, pass `metrics=False` to the `LogfirePlugin` constructor. This also lets you supply your own [`Runtime`](https://python.temporal.io/temporalio.runtime.Runtime.html) to `Client.connect()` when you need to configure other Temporal telemetry options; the plugin will still configure tracing.

## Known Issues

### Pandas

When `logfire.info` is used inside an activity and the `pandas` package is among your project's dependencies, you may encounter the following error which seems to be the result of an import race condition:

```
AttributeError: partially initialized module 'pandas' has no attribute '_pandas_parser_CAPI' (most likely due to a circular import)
```

To fix this, you can use the [`temporalio.workflow.unsafe.imports_passed_through()`](https://python.temporal.io/temporalio.workflow._sandbox.unsafe.html#imports_passed_through) context manager to proactively import the package and not have it be reloaded in the workflow sandbox:

```python {title="temporal_activity.py" noqa="F401"}
from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    import pandas
```
