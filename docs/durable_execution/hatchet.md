---
description: "Make Pydantic AI agents durable with Hatchet, running model requests and tool calls as child tasks of a durable task whose event log replays them after a crash."
---

# Durable Execution with Hatchet

[Hatchet](https://hatchet.run) is a platform for running background tasks and durable workflows on your own workers, natively integrated with Pydantic AI.

## Durable Execution

A Hatchet [durable task](https://docs.hatchet.run/home/durable-execution) records what it does in an event log: each child task it spawns and the result it got back, each durable sleep, each recorded value. When a durable task is retried, evicted or reset, Hatchet runs its code again from the start and hands it the recorded results instead of spawning the child tasks again, checking each against the one it recorded, input included.

[`HatchetDurability`][pydantic_ai.durable_exec.hatchet.HatchetDurability] runs an agent's model requests, MCP communication and tool calls as child tasks, so a durable task that runs the agent picks up where it left off. The agent's own loop runs in the durable task and is deterministic, so it replays to the same point.

```text
+------------------+       spawn child task        +----------------------+
|  Durable task    | ----------------------------> |  Child task          |
|  (agent.run)     |                               |  (model request,     |
|                  | <---------------------------- |   tool call, MCP)    |
+------------------+        recorded result        +----------------------+
         |                                                   |
         v                                                   v
+----------------------------------------+     [External APIs, services, databases]
|  Hatchet engine: event log, queues,    |
|  retries, dashboard                    |
+----------------------------------------+
```

A child task runs on whichever worker serves it, so the worker that runs the durable task doesn't have to be the one that runs its model requests and tools.

See the [Hatchet documentation](https://docs.hatchet.run/) for more information.

## Durable Agent

Install Pydantic AI with the Hatchet extra:

```bash
pip/uv-add 'pydantic-ai-slim[hatchet]'
```

The extra installs `hatchet-sdk` 2.0, which needs a Hatchet engine of v0.80.0 or later.

Attach `HatchetDurability` to the agent, call the agent from a durable task, and pass the capability's [`workflows`][pydantic_ai.durable_exec.hatchet.HatchetDurability.workflows] to the worker alongside that task:

```python {title="hatchet_agent.py" test="skip - needs a Hatchet server and API token"}
from hatchet_sdk import DurableContext, Hatchet
from pydantic import BaseModel

from pydantic_ai import Agent
from pydantic_ai.durable_exec.hatchet import HatchetDurability

hatchet = Hatchet()
durability = HatchetDurability(hatchet)  # (1)!
agent = Agent('{{ openai:medium }}', name='geography', capabilities=[durability])  # (2)!


class Question(BaseModel):
    question: str


class Answer(BaseModel):
    answer: str


@hatchet.durable_task(name='answer_question', input_validator=Question)
async def answer_question(input: Question, ctx: DurableContext) -> Answer:
    result = await agent.run(input.question)  # (3)!
    return Answer(answer=result.output)


worker = hatchet.worker('agent-worker', workflows=[answer_question, *durability.workflows])  # (4)!

if __name__ == '__main__':
    worker.start()
```

1. The capability registers the agent's child tasks on `hatchet` when it's attached to an agent.
2. The agent's `name` goes into every task name, so it has to be unique among the agents on a Hatchet tenant and stay the same across deploys.
3. Inside a durable task, each model request and tool call is spawned as a child task. Outside one, the capability is transparent and the agent runs in-process as usual.
4. A worker needs the child tasks registered to serve them; any worker on the same tenant can.

Construct the agent at module level or in worker setup code, not inside the durable task: its tasks have to be registered with the worker before the task runs, so attaching `HatchetDurability` inside a durable task raises a [`UserError`][pydantic_ai.exceptions.UserError].

## Hatchet Integration Considerations

### Dependencies and Run Context

Task inputs and outputs are JSON, so the agent's `deps`, `model_settings`, the [`RunContext`][pydantic_ai.tools.RunContext] `metadata` and `tool_call_metadata`, and tool `metadata` must be serializable with Pydantic's `TypeAdapter`. Pass `deps_type` to `HatchetDurability` if it differs from the agent's own.

A tool's child task gets a [`HatchetRunContext`][pydantic_ai.durable_exec.hatchet.HatchetRunContext] with the fields that cross the task boundary. To carry another field, subclass it with your own `serialize_run_context` and pass it as `run_context_type`.

### Task Access and Retention

The model request, tool, MCP and capability tasks are registered on the Hatchet tenant like any other task, so anyone with an API token for the tenant can run one directly, choosing its input: the tool arguments, `deps` and the serialized run context. That skips the checks your durable task makes before `agent.run()` and the ones the agent loop makes before it calls a tool. Give tenant API tokens only to callers you trust with the worker's tools and credentials, and don't rely on checks in the durable task to authorize a tool call.

Hatchet keeps task inputs and outputs, including prompts, model responses, tool arguments and results, and `deps`, in its event log. Read credentials from the worker's environment rather than passing them in `deps`.

### Secrets in Tool Arguments

A function tool's arguments reach its durable task as JSON. A `SecretStr`, `SecretBytes` or `Secret[T]` argument is sent with its value, so the tool gets the secret and Hatchet keeps it in the task's input; see [Secrets in tool arguments](overview.md#secrets-in-tool-arguments).

### Model Selection at Runtime

A [`Model`][pydantic_ai.models.Model] instance can't be serialized into a task. Register the models a run may switch to with `models=` and refer to them by key; model name strings cross as written and are built on the worker. To use a test model with an agent built at module level, register it in your test setup with `register_model()` on the same `HatchetDurability` instance, which the worker must share, then select it by key with `agent.run(model=...)` or [`agent.override(model=...)`][pydantic_ai.agent.Agent.override].

### Capabilities at Runtime

Hatchet registers its tasks before the worker starts, so a per-run capability (`agent.run(capabilities=[...])`) inside a durable task follows the same rules as on [Temporal](../harness/temporal.md#capabilities-at-runtime): one that only adds hooks, instructions or settings is allowed, and one that needs registering (an executing toolset, `@durable_operation` methods, toolset or model wrapping, model choice or a workspace) raises a `UserError`.

### Dynamic Toolsets

A [`DynamicToolset`][pydantic_ai.toolsets.DynamicToolset]'s factory is re-resolved inside each child task that lists or calls its tools, with the run context of that task. If the tool it returns for a call has a different argument schema or [`kind`][pydantic_ai.tools.ToolDefinition.kind] than the one it listed, such as one that needs approval when the listed one didn't, the call raises a [`UserError`][pydantic_ai.exceptions.UserError] instead of running the tool. What a `prepare_tools` or other wrapper changes in the listed tool doesn't count.

### Running a Tool in the Durable Task

`durable=False` on an async function tool runs it in the durable task itself instead of a child task; see [Running a tool outside the durable unit](./overview.md#running-a-tool-outside-the-durable-unit). A tool's `'hatchet'` metadata can also be `False` for the same effect.

[`ctx.in_flight`][pydantic_ai.tools.RunContext.in_flight] raises a [`UserError`][pydantic_ai.exceptions.UserError] in the durable task, including in such a tool or a capability hook (see [#16537](https://github.com/pydantic/pydantic-ai/issues/16537)): Hatchet identifies each recorded child task by the order it starts in, so on a replay work running alongside the run could start its child tasks in a different order and read the recorded result of another one. See [Work that outlives a step](../capabilities/custom.md#in-flight-work).

### Waiting for approvals and answers

A [`HandleDeferredToolCalls`](../capabilities/handle-deferred-tool-calls.md#a-handler-that-takes-a-token) handler that takes a resume token, and Pydantic AI Harness's [`AskUser`](../harness/ask-user.md), get an answer on a deferred tool call without ending the run, through [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event]. Under `HatchetDurability`, in the durable task, the answer is a Hatchet event the durable task waits for with `DurableContext.aio_wait_for`, which Hatchet records in the task's event log.

- **The token names the durable task run**: it's `<task run ID>:<key>`, where `key` is random and drawn in a child task the event log records, so a replay hands out the same token, and no token can be worked out from the run's ID or from another wait's token.
- **`ask` runs in a child task**, as a capability's [durable operation](../capabilities/custom.md#durable-capability-operations) does: the answerer of `AskUser` (with its default `id`) and the handler of a `HandleDeferredToolCalls` given an `id` run inside the capability's own, so the child task's answer is recorded and a replay doesn't call it again. A plain function passed as `ask` to `wait_for_external_event` directly isn't a durable operation and raises a [`UserError`][pydantic_ai.exceptions.UserError]: it would be a closure over the live run, which a child task that can run on another worker can't call.
- **The answer is a Hatchet event**: [`resolve_external_event(hatchet, token, payload)`][pydantic_ai.durable_exec.hatchet.resolve_external_event] pushes it, scoped to the token, and [`fail_external_event(hatchet, token, reason)`][pydantic_ai.durable_exec.hatchet.fail_external_event] ends the wait without an answer. Both are `async`, and work from any process with a Hatchet client for the tenant, such as the endpoint your approval UI posts to. The durable task only sees events pushed after the time it took just before it called `ask`, so one pushed while `ask` ran still counts, and an event with the wait's key whose payload matches neither helper's format ends the wait with an [`ExternalEventError`][pydantic_ai.external_events.ExternalEventError].
- **A `timeout` is a Hatchet sleep the wait races the event against**: when it passes first, the wait raises `ExternalEventError`, and `HandleDeferredToolCalls` denies the pending calls.

Hatchet evicts a durable task that has waited past its eviction policy's idle time, 15 minutes by default, freeing its worker slot, and runs it again from its event log once the event arrives. So the wait doesn't keep the run's other work going: tasks the run has in flight don't survive an eviction, which is why [`keeps_tasks_across_waits`][pydantic_ai.tools.RunDurability.keeps_tasks_across_waits] is `False`. Set the durable task's `eviction_policy` for how long it holds its slot.

The token isn't a credential: its key is in the recorded result of the `draw_key` child task. Anyone allowed to push events on the Hatchet tenant can bypass your approval endpoint and resolve the wait by calling [`resolve_external_event`][pydantic_ai.durable_exec.hatchet.resolve_external_event] or by pushing the same event directly. Protect the tenant's API as you would the durable tasks themselves, and authorize the approver in your endpoint.

### Parallel Tool Calls

Tool calls still run in parallel in a durable task, but their events are emitted in call order once they've all finished, as a replay gets their results back in another order than they finished in. Run the agent in [`parallel_tool_call_execution_mode('sequential')`][pydantic_ai.agent.AbstractAgent.parallel_tool_call_execution_mode] to run them one at a time instead.

### Run Timeouts

A run's `timeout=` counts from the time the durable task first started the run, which its event log records, so a replayed run keeps the deadline it started with.

!!! warning "Values a replay doesn't reproduce yet"
    Two values made in the durable task come out different on a replay, and a child task whose input carries one fails the replay with Hatchet's `NonDeterminismError`:

    - the IDs that [`ctx.enqueue()`][pydantic_ai.tools.RunContext.enqueue] gives the content it enqueues, which an `event_stream_handler` task gets with the [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent], and later model requests with the enqueued parts, e.g. from Pydantic AI Harness's `ReportRemainingBudget`
    - the `request_timeout` that [`RetryOnModelErrors`][pydantic_ai.capabilities.RetryOnModelErrors] gives a retry, which is what's left of the first attempt's when a `request_timeout` is set

With [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] and a response handler in `fallback_on`, a streamed response the handlers reject now makes another attempt instead of being accepted, which spawns another model request task. A durable task in flight across the upgrade that streams with such a `ModelFallback` can then fail its replay with `NonDeterminismError`: let it finish on the previous version before upgrading.

A [`ModelResponse`][pydantic_ai.messages.ModelResponse] redacts user info and query values from its [`provider_url`][pydantic_ai.messages.ModelResponse.provider_url] when it's built, including when a recorded one is read back. A durable task started before that change, whose provider URL carried user info or a query string, can fail its replay with `NonDeterminismError`, as the model request task's input now holds the redacted URL while Hatchet compares it with the raw one it recorded: let it finish on the previous version before upgrading.

### Streaming

`event_stream_handler` sees the run's events: model events are handled live inside the model request task, and every other event in a task of its own that the durable task spawns.

To observe a run from outside the durable task, as it happens or afterwards, pass `event_stream=True` (or a [`HatchetEventStream`][pydantic_ai.durable_exec.hatchet.HatchetEventStream]) to publish its events to a Hatchet [durable stream](https://docs.hatchet.run/home/durable-streams) topic, one per durable task and agent by default. Durable streams must be enabled for the Hatchet tenant: publishing to one without them raises a [`UserError`][pydantic_ai.exceptions.UserError]. [`stream_agent_events()`][pydantic_ai.durable_exec.hatchet.HatchetDurability.stream_agent_events] subscribes to it with the durable task's workflow run ID and yields the events typed and in order, ending with the [`AgentRunResultEvent`][pydantic_ai.run.AgentRunResultEvent] that carries the result:

```python {title="hatchet_event_stream.py" test="skip - fragment: awaits at the top level; hatchet and answer_question come from the examples above" lint="skip"}
durability = HatchetDurability(hatchet, event_stream=True)
agent = Agent('{{ openai:medium }}', name='geography', capabilities=[durability])

ref = await answer_question.aio_run(Question(question='What is the capital of France?'), wait_for_result=False)
async for event in durability.stream_agent_events(ref.workflow_run_id):
    print(event)
```

Model events are published from the model request task that produces them, so tokens stream through while the model responds. A replayed durable task publishes its events again, and the iterator yields each one once. A model request task that Hatchet retries publishes its events again under new IDs, so the iterator yields the failed attempt's partial response before the retry's. When the server hangs up an idle subscription, as while the run waits on a long tool call, the iterator subscribes again after the last event it read. Subscriptions that keep ending at once without an event, as when the tenant's durable streams are turned off, are retried after a wait that doubles from 0.1 up to 5 seconds, and after 20 in a row the iterator raises a [`UserError`][pydantic_ai.exceptions.UserError] naming the topic. If the run fails, including by its `timeout=`, the iterator ends early and its `error` holds the name of the exception's class, but not its message, which can carry a provider's error body. A run that fails while the durable task has `retries` left publishes no error, as the retry's run publishes the outcome: if your durable task catches the run's error instead of failing, give it no `retries`, or the iterator waits for the outcome of the task's next agent run, if any, and reports that.

!!! note "A cancelled durable task publishes no terminal event"
    Hatchet stops a durable task it evicts the same way as one that's cancelled, and an evicted task's run continues once it's restored, so neither publishes a terminal event and the iterator keeps waiting. To notice a cancelled run, check the workflow run's status alongside the stream, e.g. with `hatchet.runs.aio_get_status(workflow_run_id)`.

## Task Configuration

`task_config` is the base [`HatchetTaskConfig`][pydantic_ai.durable_exec.hatchet.HatchetTaskConfig] for every task, by default a 60-second `execution_timeout` and no retries. `model_task_config`, `event_stream_handler_task_config` and `toolset_task_config` (keyed by toolset ID) are merged on top of it:

```python {title="hatchet_task_config.py" test="skip - fragment: hatchet is the client from the examples above" lint="skip"}
from datetime import timedelta

from hatchet_sdk import RateLimit

durability = HatchetDurability(
    hatchet,
    task_config={'execution_timeout': timedelta(minutes=2)},
    model_task_config={'retries': 3, 'backoff_factor': 2},
    toolset_task_config={'search': {'rate_limits': [RateLimit(static_key='search-api', units=1)]}},
)
```

Hatchet registers each task once, so registration options like `retries`, `execution_timeout` and `rate_limits` can only vary per toolset. A tool's `'hatchet'` metadata can override the run options, which apply each time its task is spawned: `priority`, `sticky`, `desired_worker_labels` and `additional_metadata`.

```python {title="hatchet_tool_metadata.py" test="skip - fragment: toolset is your own toolset" lint="skip"}
from hatchet_sdk import DesiredWorkerLabel


@toolset.tool(metadata={'hatchet': {'desired_worker_labels': [DesiredWorkerLabel(key='gpu', value='true')]}})
async def transcribe(audio_url: str) -> str: ...
```

### Retries

A model request task retries model errors as its `retries` allow, waiting as long as the provider's `Retry-After` asks, up to a minute, on Hatchet engine v0.111.0 or later. `non_retryable_model_errors` lists the errors another attempt of the same request can't fix, which fail the task without a retry; by default [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError], [`ModelQuotaExceededError`][pydantic_ai.exceptions.ModelQuotaExceededError] and [`ModelRequestTimeout`][pydantic_ai.exceptions.ModelRequestTimeout]. Either way, the durable task receives a [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError] as the Pydantic AI class the model raised, so [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] and `on_model_request_error` hooks handle it as they would outside durable execution.

When the agent is built with [`RetryOnModelErrors`][pydantic_ai.capabilities.RetryOnModelErrors], that capability retries model errors in the durable task, waiting on a durable sleep, and the model request task treats every model error as non-retryable, so the two don't multiply each other's attempts. Its `retries` still cover worker crashes and timeouts. A `non_retryable_model_errors` other than the default is then ignored, with a `UserWarning`. The model request task's retries are set when `HatchetDurability` binds to the agent, so add `RetryOnModelErrors` to the agent's capabilities: one that only a [`DynamicCapability`][pydantic_ai.capabilities.DynamicCapability] returns for the run raises a [`UserError`][pydantic_ai.exceptions.UserError] inside a durable task.

A [`UserError`][pydantic_ai.exceptions.UserError], or a result that can't be serialized, fails a task the same way on every attempt, so it's never retried.

A tool's or durable operation's task that fails after it enqueued messages with [`ctx.enqueue()`][pydantic_ai.tools.RunContext.enqueue] or emitted events with [`ctx.emit()`][pydantic_ai.tools.RunContext.emit] carries them in its failure, and the durable task delivers them before it raises the error, as outside durable execution: a run that recovers from the error, such as with an [`on_tool_execute_error`][pydantic_ai.capabilities.AbstractCapability.on_tool_execute_error] hook, sees them, on a replay too. Only the attempt Hatchet gives up on counts. The error the durable task raises is Hatchet's `TaskRunError`, with the original error's message and class name. A run asks for this the first time it starts in a durable task, which records one more entry in the task's event log. A durable task recorded on an earlier version has another entry there, so it replays without delivering them, as it ran. An error a retry can't fix, such as a [`UserError`][pydantic_ai.exceptions.UserError], a model error such as a [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError] from a model a tool calls, a [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest], or Hatchet's own `NonRetryableError` or `RetryAfterError`, still drops them, and so does a failure that would carry more than about 32 KiB of them, such as a file a tool enqueued.

!!! warning "A failed task's messages and events are plain text in its error"
    Hatchet keeps nothing of a failed task but its error message, so the messages and events a failed tool or durable operation carries are written into it as plain text, and shown wherever Hatchet shows the task's error: its dashboard, the worker's logs and any log sink they go to. Unlike Temporal, where they cross as a failure detail that a payload codec can encrypt and that isn't printed in worker logs, there is no way to keep them out of those places. A tool that enqueues content the people who can read those logs shouldn't see should not raise after enqueueing it.
