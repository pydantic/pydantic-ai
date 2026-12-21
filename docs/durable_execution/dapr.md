---
description: "Make Pydantic AI agents durable with Dapr Workflow: model requests and tool calls run as workflow activities, so a workflow resumes from its last completed activity after a crash, via Diagrid's DaprWorkflowDurability."
---

# Durable Execution with Dapr

[Dapr Workflow](https://docs.dapr.io/developing-applications/building-blocks/workflow/) is the durable workflow engine of [Dapr](https://dapr.io), the CNCF distributed application runtime. The Pydantic AI integration is provided by [Diagrid](https://www.diagrid.io) in the [`diagrid` package](https://github.com/diagridio/python-ai/tree/main/diagrid/agent/pydantic_ai), rather than by `pydantic_ai.durable_exec`, and is built on the [durable execution backend builder](./backends.md).

## Durable Execution

You write a Dapr workflow and call the agent from it. With the `DaprWorkflowDurability` capability, each model request and tool call, and each tool listing of an MCP server, runs as an **activity** of that workflow, and Dapr records its result in the workflow's history. When the app process crashes or restarts, Dapr runs the workflow again from its history: completed activities return their recorded results instead of running again, and the activity that was running when the process stopped runs again.

Your app runs next to a Dapr sidecar, which schedules the workflow and its activities, stores their history in a state store, and retries activities. The workflow and its activities run in your app's process. Run the Dapr runtime yourself, as the [Dapr docs](https://docs.dapr.io/getting-started/install-dapr-selfhost/) describe, or use [Diagrid Catalyst](https://www.diagrid.io/catalyst), which runs it as a managed service.

An activity that was interrupted before Dapr recorded its result runs again, even if its side effect already happened. Make tools with side effects idempotent: `ctx.run_id` and `ctx.tool_call_id` make good idempotency keys.

## Durable Agent

Install the `diagrid` package, version 0.8.0 or later, with its Pydantic AI extra:

```bash
pip/uv-add pydantic-ai "diagrid[pydantic_ai]>=0.8.0"
```

Here is a complete example of a durable Pydantic AI agent on Dapr:

```python {title="dapr_agent.py" test="skip" lint="skip"}
from dapr.ext.workflow import DaprWorkflowClient, DaprWorkflowContext, WorkflowRuntime
from diagrid.agent.pydantic_ai import DaprWorkflowDurability, run_durable

from pydantic_ai import Agent, RunContext

agent = Agent(
    '{{ openai:medium }}',
    name='weather',  # (1)!
    instructions='Answer questions about the weather.',
    capabilities=[DaprWorkflowDurability()],  # (2)!
)


@agent.tool
async def get_weather(ctx: RunContext, city: str) -> str:
    """Get the current weather for a city."""
    return f'Sunny and 22°C in {city}.'  # (3)!


def weather_workflow(ctx: DaprWorkflowContext, prompt: str):
    result = yield from run_durable(ctx, lambda: agent.run(prompt))  # (4)!
    return result.output


runtime = WorkflowRuntime()
runtime.register_workflow(weather_workflow)
DaprWorkflowDurability.register_agent(agent, runtime)  # (5)!
runtime.start()

client = DaprWorkflowClient()
instance_id = client.schedule_new_workflow(weather_workflow, input='What is the weather in Tokyo?')
state = client.wait_for_workflow_completion(instance_id, timeout_in_seconds=60)
print(state.serialized_output)
runtime.shutdown()
```

1. Activity names start with the agent's `name`, which every durable agent needs.
2. Outside a Dapr workflow, the agent runs as it would without the capability.
3. Tools run as activities, so they can do I/O.
4. `run_durable` runs the agent from the workflow's generator function: each model request and tool call yields the activity Dapr records, and parallel tool calls run as concurrent activities.
5. Register the agent's activities on the runtime before starting it. An agent without a `DaprWorkflowDurability` capability raises a [`UserError`][pydantic_ai.exceptions.UserError].

Run it next to a Dapr sidecar whose state store [supports workflows](https://docs.dapr.io/developing-applications/building-blocks/workflow/workflow-overview/):

```bash
dapr run --app-id weather-agent --resources-path ./resources -- python dapr_agent.py
```

When the app starts again after a crash, its runtime picks up the workflows it had in flight. See Diagrid's [examples](https://github.com/diagridio/python-ai/tree/main/examples/pydantic_ai) for a crash-recovery demo and activity retries, and for `DaprWorkflowAgentRunner`, which wraps the capability to run the agent on Diagrid Catalyst, with its agent registry and HTTP serving.

## Dapr Integration Considerations

### Workflow Code and Replay

When Dapr runs a workflow again from its history, it also runs again the agent code that runs in the workflow: hooks, instruction functions, output validators and tools with `durable=False`. Keep that code deterministic and free of I/O, and put I/O in tools or in a capability's [durable operations](../capabilities/custom.md#durable-capability-operations).

`asyncio.sleep` and other asyncio timers in workflow code wait on durable timers on the workflow's clock. A thread started in workflow code, or an await on anything other than an activity or a timer, raises a [`UserError`][pydantic_ai.exceptions.UserError].

Dapr records activity names in each workflow's history, and they come from the agent's `name`, toolset IDs and tool names. Don't rename them while workflows that use them are running, and let running workflows finish before upgrading Pydantic AI or `diagrid`, as a release can change which operations run as activities.

### Dependencies and Run Context

Dependencies must be JSON serializable: activities rebuild them from the agent's `deps_type`. They cross into every activity as part of its input, so Dapr stores them in the workflow's history, in plaintext: give tools credentials from the worker's environment or a [Dapr secret store](https://docs.dapr.io/developing-applications/building-blocks/secrets/) instead. Inside an activity, run context fields that don't cross into it, such as `ctx.messages`, raise a [`UserError`][pydantic_ai.exceptions.UserError].

The activities on one app share the Dapr worker's event loop, so a blocking call in an async tool stalls the other activities on that app.

### Activity Retries {#activity-retries}

Pass Dapr retry policies to `DaprWorkflowDurability` to retry activities when they fail:

```python {title="dapr_retries.py" test="skip" lint="skip"}
from datetime import timedelta

from dapr.ext.workflow import RetryPolicy
from diagrid.agent.pydantic_ai import DaprWorkflowDurability

durability = DaprWorkflowDurability(
    model_retry_policy=RetryPolicy(first_retry_interval=timedelta(seconds=1), max_number_of_attempts=3),
    tool_retry_policy=RetryPolicy(first_retry_interval=timedelta(seconds=1), max_number_of_attempts=2),
)
```

`event_retry_policy` and `capability_retry_policy` cover event handler activities and other capabilities' durable operations. `resolve_tool_retry_policy(operation_id, tool, tool_name)` resolves a policy per tool: return a `RetryPolicy`, `None` to keep `tool_retry_policy`, or `False` to run a function tool in the workflow.

Without a retry policy, a failed activity isn't retried. Once an activity's attempts are used up, its error reaches the workflow as Dapr's `TaskFailedError`. A [`UserError`][pydantic_ai.exceptions.UserError], such as a serialization failure, isn't retried, whatever the policy: the workflow raises it again as a `UserError`. [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] and deferred tool calls are agent control flow, not activity failures.

A model error's [`retry_after`][pydantic_ai.exceptions.ModelAPIError.retry_after] isn't waited: the retry policy's backoff applies. With a `model_retry_policy`, set `model_settings={'max_retries': 0}` on the agent so the provider SDK doesn't also retry inside the activity.

### Running a Tool in the Workflow

A function tool with [`durable=False`][pydantic_ai.tools.ToolDefinition.durable], or with `metadata={'dapr_workflow': False}`, runs in the workflow itself instead of in an activity, so it has to be deterministic and do no I/O. See [Running a tool outside the durable unit](./overview.md#running-a-tool-outside-the-durable-unit). MCP and dynamic tools always run as activities.

### Toolsets

Toolsets on the agent work as they do outside Dapr, MCP servers included: their tools are called in activities, and an MCP server's tools are listed in an activity too. A toolset that lists and calls its own tools, such as a [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset] or an MCP server, needs a unique `id`, which its activity names include. A toolset passed to a single run raises a [`UserError`][pydantic_ai.exceptions.UserError], because its activities have to be registered before the runtime starts.

### Streaming

Pass an `event_stream_handler` to `DaprWorkflowDurability` to handle the agent's events: model events are delivered live inside each model request's activity, and every other event, such as a tool call or its result, in an activity of its own. An activity can run more than once, so keep the handler's side effects idempotent.

### Secrets in Tool Arguments

A `SecretStr`, `SecretBytes` or `Secret[T]` tool argument crosses into its activity with its value, and Dapr stores activity inputs in the workflow's history, in its state store, in plaintext. Keep credentials out of tool arguments as well as dependencies. See [Secrets in tool arguments](./overview.md#secrets-in-tool-arguments).

### Batched Model Requests

With [`BatchModelRequests`](../batch.md#durable-execution), submitting a request and each check on its batch run as activities, and the waits between checks are durable timers, so a workflow that's recovered continues with the same batch.

### Approvals and Deferred Tool Calls

A tool that needs approval, or raises [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] or [`CallDeferred`][pydantic_ai.exceptions.CallDeferred], ends the run with [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] as its output, without failing its activity. To wait for a person, have the workflow wait for a Dapr external event, then run the agent again with their decision as [`DeferredToolResults`][pydantic_ai.tools.DeferredToolResults]:

```python {title="dapr_approval.py" test="skip" lint="skip"}
def approval_workflow(ctx: DaprWorkflowContext, prompt: str):
    result = yield from run_durable(ctx, lambda: agent.run(prompt))
    if not isinstance(result.output, DeferredToolRequests):
        return result.output
    decision = yield ctx.wait_for_external_event('approval')  # (1)!
    approvals = {call.tool_call_id: decision['approved'] for call in result.output.approvals}
    resumed = yield from run_durable(
        ctx,
        lambda: agent.run(
            message_history=result.all_messages(),
            deferred_tool_results=DeferredToolResults(approvals=approvals),
        ),
    )
    return resumed.output
```

1. Send the decision with `DaprWorkflowClient().raise_workflow_event(instance_id, 'approval', data={'approved': True})`. The agent needs `DeferredToolRequests` in its `output_type`.

Pydantic AI's own [external event waits](./backends.md#waiting-for-external-events) aren't supported yet: a `HandleDeferredToolCalls` handler that takes a resume token, or `AskUser`, raises a [`UserError`][pydantic_ai.exceptions.UserError] in a Dapr workflow.
