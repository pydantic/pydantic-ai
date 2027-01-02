---
title: pgtask Durability
description: Let a Pydantic AI agent run pick up where it left off after a crash, using pgtask, a task queue that keeps its state in Postgres.
---

# pgtask Durability

`PGTaskDurability` lets an agent run survive a crash. It works with [pgtask](https://github.com/Kludex/pgtask),
a task queue that keeps its state in Postgres.

Run the agent inside a pgtask task, and each model request and tool call is saved to Postgres when
it finishes. If the worker crashes, pgtask runs the task again, and the agent gets the saved results
back instead of calling the model or the tool a second time, so you don't pay twice for finished
work.

Outside a pgtask task nothing is saved and the agent runs as usual, except that tool calls still
follow `parallel_execution_mode`, which runs them one at a time by default (see
[Running tools at the same time](#running-tools-at-the-same-time)).

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/pgtask/)

```mermaid
flowchart TB
    accTitle: pgtask Durability: pick up a crashed run where it left off
    accDescr: In attempt 1, the worker finishes a model request and a tool call, and each is saved to Postgres as a pgtask step. The worker then crashes during the next model request, before that step is saved. pgtask runs the task again: the PGTaskDurability capability returns the stored results of the saved steps with no model or tool call, and then the next model request runs live.
    subgraph first["Worker, attempt 1"]
        done["model request, tool call<br/>each one finishes"]
        crash["next model request<br/>worker crashes before<br/>the step is saved"]:::blocked
    end
    steps[("Postgres<br/>pgtask steps")]:::external
    subgraph retry["Task run again"]
        replay["PGTaskDurability()<br/>returns stored results,<br/>no model or tool call"]:::capability
        live["next model request<br/>runs live"]
    end
    done -.-x crash
    done -->|"each saved as a step"| steps
    crash -.->|"pgtask runs<br/>the task again"| replay
    steps -->|"saved steps"| replay
    replay --> live
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Installation

```bash
pip/uv-add "pydantic-ai-harness[pgtask]" "pydantic-ai-slim[openai]"
```

pgtask keeps its state in tables in your database. Create them once per database:

```python {test="skip - fragment: awaits at the top level; needs a Postgres database for pgtask"}
from pgtask import Client

client = await Client.connect('postgresql://localhost/agents')
await client.migrate()
```

## Quick start

Give the agent a `name` and write a pgtask task that runs it. Then add tasks to the queue, and run a
worker to process them:

```python {test="skip - needs a Postgres database for pgtask"}
from pgtask import Client, Task, TaskRegistry, Worker
from pydantic_ai import Agent
from pydantic_ai_harness.pgtask import PGTaskDurability

tasks = TaskRegistry(queue_name='agents')
agent = Agent('{{ openai:medium }}', name='analyst', capabilities=[PGTaskDurability()])


@tasks.task('analyse')
async def analyse(task: Task, payload: dict[str, str]) -> dict[str, str]:
    result = await agent.run(payload['prompt'])
    return {'output': result.output}


# Add a task to the queue.
client = await Client.connect('postgresql://localhost/agents')
await client.enqueue(analyse.request({'prompt': 'Summarize the Q3 report.'}))

# Run tasks, usually in a separate process.
await Worker('postgresql://localhost/agents', tasks).run()
```

## What happens after a crash

pgtask saves each finished piece of work as a *step*: a name and a result. When a worker crashes,
pgtask runs your task function again from the start. Ordinary code in the function runs again, but
when the agent reaches a model request or tool call that already has a saved step, it uses the saved
result and skips the call.

- A tool that raises `ModelRetry` or `ToolFailed`, or a sub-agent run inside a tool that cancels
  itself or times out (`RunCancelled`), has that outcome saved too, so after a crash the model gets
  the same error and the tool doesn't run again.
- A tool that raises an error a retry can't fix, such as `UserError` or `UsageLimitExceeded` (any of
  [`NON_RETRYABLE_ERRORS`][pydantic_ai.durable_exec.NON_RETRYABLE_ERRORS]), has that failure saved: the
  task fails with the error, and each attempt of the retried task raises it again from the saved step
  instead of running the tool. pgtask can't be told not to retry a task for one error, so the task still
  uses its remaining attempts. A model request or any other step that raises one is saved the same way. Only
  an error of one of those classes itself, which can be rebuilt from its message, is saved, so workflow code that
  caught it the first time catches it again: a subclass such as `ContentFilterError`, and a
  `FallbackExceptionGroup`, `PydanticUserError` or `WorkspaceOutputLimitError`, are not, and the step runs again
  as before.
- A tool that raises any other exception has nothing saved, so it runs again when pgtask retries the
  task.
- A tool or durable operation that enqueued messages with `ctx.enqueue()` or emitted events with `ctx.emit()` before
  it raised leaves them, as outside durable execution, when the run recovers from the error, such as with an
  `on_tool_execute_error` hook: a saved failure keeps them, so a retried task delivers them again.
- An MCP server is only connected when a call needs it. If every call to it already has a saved
  result, the server isn't contacted.

### Step names

Each step is named after the agent's `name` and the toolset's `id`. These are the names you see in
Postgres, and the reason not to rename an agent or toolset while its tasks are still running.

| Step name | What it saves |
|---|---|
| `{name}__model.request` | a model request |
| `{name}__model.request_stream` | a streamed model request |
| `{name}__model.request.retry_after`, `{name}__model.request_stream.retry_after`, `{name}__model.compact_messages.retry_after`, `{name}__model.cancel_suspended_response.retry_after` | the wait a model error's `retry_after` asked for, before that model operation runs again |
| `{name}__model.compact_messages` | a request asking the model to shorten the message history |
| `{name}__model.count_tokens` | a token count ahead of a model request, with `count_tokens_before_request` |
| `{name}__model.cancel_suspended_response` | cancelling a response the model provider is still working on in the background |
| `{name}__sleep` | a wait before checking again on a response the model provider is still working on, such as a batch |
| `{name}__external_event.{wait}`, `{name}__external_event.{wait}.ask`, `{name}__external_event.{wait}.signal` | the key of a wait for an approval or answer, the handler's reply, and the signal that ended the wait |
| `{name}__capability__{capability_id}.{operation}` | work added by another capability |
| `{name}__function_toolset__{id}.validate_args` | checking a tool's arguments with its `args_validator` |
| `{name}__function_toolset__{id}.call_tool:{tool}` | a function tool call |
| `{name}__dynamic_toolset__{id}.get_tools` | building the tools of a `DynamicToolset` |
| `{name}__dynamic_toolset__{id}.call_tool:{tool}` | a `DynamicToolset` tool call |
| `{name}__mcp_server__{id}.get_tools` | fetching an MCP server's tool list |
| `{name}__mcp_server__{id}.get_instructions` | fetching an MCP server's instructions |
| `{name}__mcp_server__{id}.call_tool` | an MCP tool call |
| `{name}__event_stream_handler` | one event passed to `event_stream_handler` |

- A run that uses a model other than the agent's default adds the model's id to the end:
  `{name}__model.request.{model_id}`.
- Characters pgtask doesn't allow in step names become `_`. For example, tools added with
  `@agent.tool` are saved under the toolset id `_agent_`.
- When the same step name comes up more than once in a task, such as the same tool called twice or
  `agent.run()` called twice, pgtask numbers them 0, 1, 2, and so on, in the order they happen.
  Finish one `agent.run()` before starting the next in the same task, so the numbers come out the
  same after a crash.
- With [`ModelFallback`](../capabilities/model-fallback.md) and a response handler in `fallback_on`, a
  streamed response the handlers reject now makes another attempt instead of being accepted, which
  adds steps to the run. A task already in flight that streams with such a `ModelFallback` can
  therefore resume with extra steps; let it finish on the previous version before upgrading.
- A run started without `run_id=` gets a default built from the task ID, the agent's `name`, and
  how many runs that agent has started in the task so far, and its default `conversation_id` follows
  from it, so after a crash each run gets the IDs it had before. Runs are numbered in the order they
  start, like steps, so pass `run_id=` to runs of one agent that start at the same time. A run
  started inside a step, such as a sub-agent called from a tool, gets a random ID, because the saved
  step is used instead of running it again.
- An async function tool with [`durable=False`](../durable_execution/overview.md#running-a-tool-outside-the-durable-unit) gets no
  step: it runs in the task on every attempt, so keep it deterministic and free of I/O.
- A `DynamicToolset` built with `per_run_step=False` is resolved once per run and held for its
  steps. Its factory, and the `for_run` of the toolset it returns (for an `MCPToolset`, its `auth` or
  `headers` function), run in the task outside any step on every attempt, so keep them deterministic
  and leave their I/O to the steps.

## Rules

- The agent needs a `name`, or pass `name=` to `PGTaskDurability`. Every function, MCP, and dynamic
  toolset needs its own `id`. `Agent(...)` raises a `UserError` if either is missing.
- Don't rename an agent or toolset while tasks that use it are still running. Their steps are saved
  under the old names, so after a crash the renamed calls run again.
- A tool call that a replay reaches with different arguments than the call its saved step recorded, for
  example after a code change or when a Code Mode snippet takes another branch, fails the run with
  `ReplayDivergenceError` instead of returning the other call's saved result. Each saved step keeps a hash of
  the call's arguments as the model or the snippet sent them, before defaults are filled in, so adding an optional
  parameter or changing a default doesn't fail in-flight tasks.
- Tool results are saved as JSON, so tools must return values that can be converted to JSON. A
  result that can't be fails the task, and pgtask retries it until `max_attempts` runs out. If a
  saved result no longer matches the type the call returns, the run fails with
  `CheckpointDecodeError` instead of running the tool again.
- A result is saved only after the call finishes. If the worker crashes after a tool has done
  something but before its result is saved, the tool runs again. Write tools and
  `event_stream_handler` so that running them twice does no harm.
- Inside a task, passing function, MCP, or dynamic toolsets to a single run with
  `run(toolsets=...)` raises a `UserError`. Add them to the agent instead. `ExternalToolset` is
  fine, and so is a `FunctionToolset` whose tools are all async and set `durable=False`.
- Inside a task, a capability passed to `run(capabilities=[...])` or added by
  `override(capabilities=...)` whose
  [`@durable_operation`][pydantic_ai.capabilities.durable_operation] methods the agent didn't bind
  raises a `UserError`. Attach it to the agent instead; a replacement that keeps the `id` of one of
  the agent's own capabilities and its implementation of each operation dispatches through that
  capability's operations. See the [wrapper rules](../capabilities/custom.md#durable-capability-operations).
- Streaming inside a task isn't live: the whole model response is received and saved first, and
  then its events are sent to you.
- The waits between checks of a background response or a [`BatchModelRequests`](../batch.md#durable-execution) batch are
  pgtask sleeps: the task is suspended until a wait is over, so no worker holds it while a batch is
  processed. When pgtask wakes the task, its run passes the waits it already did straight away.
- With [`RetryOnModelErrors`](../capabilities/retry-on-model-errors.md), a model request that fails is saved
  with its error, and a resumed or retried task raises that error again without sending the request. So
  `max_attempts` counts a request's attempts across every run of the task: a task retry adds none, and still
  covers a crash. The capability does the waiting for a `retry_after` itself, so one longer than its
  `max_delay` isn't retried. The run has no replay-safe clock, so with a `request_timeout` or a run
  deadline, a resumed task can decide differently whether to retry than it did the first time. Only Pydantic
  AI's own model errors are saved: with any other exception `retry_on` names, such as your own
  `ModelAPIError` subclass, the step runs again as before, so the request is sent again when the task
  resumes or is retried. An agent with `RetryOnModelErrors` writes a kind of checkpoint earlier versions
  can't read, so when you upgrade, drain in-flight tasks and deploy all workers together.
- Without it, a model request that fails with a model error that has a `retry_after` (read from a provider's
  `Retry-After` header, for example) is saved as a failed attempt. The task then sleeps that long
  with pgtask's durable `sleep_for` (the `{name}__model.request.retry_after` step), which suspends
  it until then, and the request runs again as the next occurrence of its step. The task's
  `retry_delay` is set where its handler is registered and isn't available to the run, so the wait
  is capped at a minute. Each model request waits at most as many times as the task has attempts
  left after the current one; after that, the model error fails the attempt and pgtask's own retry
  applies. The suspension leaves `agent.run` as pgtask's own signal, so an `on_model_request_error`
  hook that handles every exception has to re-raise it.
- A model request that streams again after pgtask retries the task, or after a `retry_after` wait, reports a higher
  [`execution_attempt`][pydantic_ai.messages.ModelResponseOrigin.execution_attempt] on the
  [`origin`](../agent.md#replaced-responses) of its events, so an `event_stream_handler` can drop the earlier run's
  events. It adds the task's attempt to the waits the request already made, so it can skip numbers.

## Waiting for approvals and answers

A [`HandleDeferredToolCalls`](../capabilities/handle-deferred-tool-calls.md#a-handler-that-takes-a-token)
handler that takes a resume token, and [`AskUser`](ask-user.md), get an answer on a deferred tool call
without ending the run, through
[`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event]. Inside a task, the
wait is a pgtask signal: the task is suspended until the answer arrives, so a person can take days
and no worker holds the task meanwhile, and the woken task replays its steps without asking again.

- **The token names the task**: it's `<task id>:<event key>`, where the event key is a UUID a
  `{name}__external_event.{wait}` step draws for each wait (`{wait}` is the `name` of
  `HandleDeferredToolCalls`, `'deferred_tool_calls'` by default, or `'ask_user_question'` for
  `AskUser`), so a token for an earlier wait never resolves a later one.
- **The handler runs in a `{name}__external_event.{wait}.ask` step**, in the worker running the
  task, with the run's own `RunContext`. The step is saved, so a woken or retried task
  doesn't call it again, and an answer it returns in place is reused. A crash before the step is saved
  runs it again: keep it quick and idempotent, for example by keying the message it sends on the token.
- **The answer is a pgtask signal**:
  `resolve_external_event(client, token, payload)` from `pydantic_ai_harness.pgtask` sends it to the
  token's task with a `pgtask.Client` for the same database, and
  `fail_external_event(client, token, reason)` ends the wait without an answer. A signal sent before
  the task reaches the wait is still delivered when it does. pgtask keeps the first signal sent
  under a name, so the first resolution ends the wait and a later one has no effect. A signal that
  `resolve_external_event` didn't send, such as the `DeferredToolResults` JSON sent with a plain
  `emit_signal`, ends the wait with an
  [`ExternalEventError`][pydantic_ai.external_events.ExternalEventError] instead of an answer.
- **A `timeout` is the signal wait's timeout**. When it expires, pgtask wakes the task, the wait
  raises `ExternalEventError`, and `HandleDeferredToolCalls` denies the pending calls. Without a
  `timeout`, the task waits until the signal arrives.

The event key is in the task's steps and isn't a secret: anyone who can write to the pgtask
database can send the signal and resolve the wait without going through your approval endpoint, so
protect the database as you would the tasks themselves, and authorize the approver in your endpoint.

No work keeps running alongside the run across a wait, as the suspension ends the run:
[`ctx.in_flight`][pydantic_ai.tools.RunContext.in_flight] raises a `UserError` in a task
([#14500](https://github.com/pydantic/pydantic-ai/issues/14500)), so a wait can't be combined with
background work, and [`BackgroundTools`](background-tools.md) runs its tools in the foreground, or
refuses `parallel_execution_mode='parallel_ordered_events'`. See
[Waiting inside a run](../durable_execution/overview.md#waiting-inside-a-run).

The suspension leaves `agent.run` as pgtask's own signal, as a durable sleep does; let it
propagate to the worker. Changing a wait's `name`, or adding or removing a wait, changes the task's
step names, so let in-flight tasks finish on the previous version before deploying it.

Upgrading Pydantic AI to a version in which `run_stream()` hands a streamed call to a tool that
requires approval or is external to a capability that resolves deferred tool calls, such as
`HandleDeferredToolCalls`, adds that handler's tool call and model request steps to a run that ended
on the call before, so tasks already in flight that call `run_stream()` with such a capability resume
with a different step sequence: let them finish on the previous version before upgrading.

`run_stream()` doesn't commit a streamed text output while content is
[enqueued](../message-history.md#injecting-messages-mid-run)
for the model, and sends the content in another model request instead. It asks pgtask whether the
task takes that change mid-run, once such an output streams in, and pgtask takes a patch only when
the task's first attempt asks. So a task that suspended or was retried before then, including one
already in flight when you upgrade, keeps committing the text and ending the run there.

## Running tools at the same time

By default the agent runs tool calls one at a time, inside a task or not. To run the tool calls from
one model response at the same time, pass `parallel_execution_mode='parallel_ordered_events'`. Their
events are sent in the order the model asked for the calls, once all of them finish. Plain
`'parallel'` isn't supported, because the step numbers have to come out the same after a crash.

Each call then names its steps after its own unit (`<step>.unit-<hash>`), so
concurrent calls' steps are numbered apart and replay to their own checkpoints whatever order they
start in. Changing which tool calls run concurrently changes their step names, so let in-flight tasks
finish before deploying such a change. Output tools and `durable=False` tools aren't scoped that way,
so in a task they run one at a time, as do the calls a tool makes itself, such as `CodeMode`'s.
Only the steps Pydantic AI manages inside the tool call are scoped to it: a step made with the engine's
SDK directly needs a call-specific name. Stay sequential if another capability's
`wrap_tool_execute` awaits and records a durable step before it calls `handler`: that step is named
as usual, so concurrent calls can reach it in a different order on replay.

Inside a task, [`BackgroundTools`](background-tools.md) refuses this mode with a `UserError`: a
suspension ends the run, which would cancel background tasks and lose their results.

## Code Mode

With [Code Mode](code-mode.md), each tool call made from `run_code` is saved as its own step. After a
crash the code in `run_code` runs again, but its tool calls return their saved results.

## Telemetry

`PGTaskDurability` adds no spans of its own: the usual agent run, model request, and tool spans
cover the work. pgtask carries the OpenTelemetry trace from the code that added the task to the
worker, so the run's spans appear in the same trace as the `enqueue` call.

## Migrating from `pydantic-ai-pgtask`

Import `PGTaskDurability`, `PGTaskParallelExecutionMode`, and `CheckpointDecodeError` from
`pydantic_ai_harness.pgtask` instead of `pydantic_ai_pgtask`. Tasks that are running when you switch from
[`pydantic-ai-pgtask`](https://github.com/Kludex/pydantic-ai-pgtask) 0.0.3 continue without repeating work: steps are
saved under the same names, and its checkpoints replay as they are. New tool steps also store a hash of the call's
arguments, so downgrading while a task is running isn't supported. `DurableTaskContext` and
`current_context` were not carried over.

## Relation to Step Persistence

`PGTaskDurability` lets one run continue after a crash. [Step Persistence](step-persistence.md)
records runs so you can resume, fork, or replay them later. You can use both together.

## Further reading

- [Pydantic AI capabilities](https://pydantic.dev/docs/ai/capabilities/overview/)
- [pgtask](https://github.com/Kludex/pgtask)

## API reference

::: pydantic_ai_harness.pgtask.PGTaskDurability

::: pydantic_ai_harness.pgtask.resolve_external_event

::: pydantic_ai_harness.pgtask.fail_external_event
