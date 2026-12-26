---
title: Absurd Durability
description: Make a Pydantic AI agent run durable on Absurd, a Postgres-based durable-execution engine -- model requests, MCP calls, and function tool calls are checkpointed into steps so a crashed worker resumes mid-run.
---

# Absurd Durability

`AbsurdDurability` makes an agent run durable on [Absurd](https://github.com/earendil-works/absurd),
a Postgres-based durable-execution engine. Run the agent inside an Absurd task handler and every
model request, MCP call, and function or dynamic toolset tool call is checkpointed as a step, so a
worker that crashes mid-run resumes from the last completed step instead of re-spending tokens on
finished work. Outside a task the capability is transparent.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/absurd/)

```mermaid
flowchart TB
    accTitle: Absurd Durability: resume a crashed run from its last saved step
    accDescr: On a worker's first attempt, a model request and a tool call each finish, and each is saved to Postgres as an Absurd step. The worker crashes before the next model request's step is saved, so Absurd retries the task. On the retried task, AbsurdDurability returns stored results from the saved steps with no model or tool call, then the next model request runs live.
    subgraph first["Worker, attempt 1"]
        done["model request, tool call<br/>each one finishes"]
        crash["next model request<br/>worker crashes before<br/>the step is saved"]:::blocked
    end
    steps[("Postgres<br/>Absurd steps")]:::external
    subgraph retry["Task retried"]
        replay["AbsurdDurability()<br/>returns stored results,<br/>no model or tool call"]:::capability
        live["next model request<br/>runs live"]
    end
    done -.-x crash
    done -->|"each saved as a step"| steps
    crash -.->|"Absurd retries<br/>the task"| replay
    steps -->|"saved steps"| replay
    replay --> live
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Installation

```bash
pip/uv-add "pydantic-ai-harness[absurd]" "pydantic-ai-slim[openai]"
```

Absurd stores its state in Postgres. Install the Absurd schema once per database (see the
[Absurd repository](https://github.com/earendil-works/absurd)), then create a queue:

```python {test="skip - fragment: awaits at the top level; needs a Postgres database for Absurd"}
from absurd_sdk import AsyncAbsurd

absurd = AsyncAbsurd('postgresql://localhost/absurd', queue_name='agents')
await absurd.create_queue()
```

## Quick start

Give the agent a `name`, register a task handler that runs it, then spawn tasks from a producer and
execute them in a worker:

```python {test="skip - needs a Postgres database for Absurd"}
from absurd_sdk import AsyncAbsurd, AsyncTaskContext, JsonValue
from pydantic_ai import Agent
from pydantic_ai_harness.absurd import AbsurdDurability

absurd = AsyncAbsurd('postgresql://localhost/absurd', queue_name='agents')
agent = Agent('{{ openai:medium }}', name='analyst', capabilities=[AbsurdDurability()])


@absurd.register_task(name='analyse')
async def analyse(params: JsonValue, ctx: AsyncTaskContext) -> JsonValue:
    assert isinstance(params, dict)
    result = await agent.run(params['prompt'])
    return {'output': result.output}


# Producer: enqueue a task.
await absurd.spawn('analyse', {'prompt': 'Summarize the Q3 report.'})

# Worker: claim and run tasks (in its own process).
await absurd.start_worker()
```

The handler must be async: a synchronous `TaskContext` raises a `UserError`.

## What gets checkpointed

After a crash, Absurd re-runs the task handler from the top. Plain Python in the handler runs again,
but each completed step returns its stored result instead of re-issuing the model request or tool
call. Step names are built from the agent's `name` and each toolset's `id`:

| Step name | Operation |
|---|---|
| `{name}__model.request` | one model request segment |
| `{name}__model.request_stream` | one streamed model request segment |
| `{name}__model.request.retry_after`, `{name}__model.request_stream.retry_after`, `{name}__model.compact_messages.retry_after`, `{name}__model.cancel_suspended_response.retry_after` | the wait a model error's `retry_after` asked for, before that model operation runs again |
| `{name}__model.compact_messages` | one model message-compaction operation |
| `{name}__model.count_tokens` | one token count ahead of a model request, with `count_tokens_before_request` |
| `{name}__model.cancel_suspended_response` | tearing down a suspended response |
| `{name}__sleep` | a wait before checking again on a response the model provider is still working on, such as a batch |
| `{name}__capability__{capability_id}.{operation}` | an operation contributed by another capability |
| `{name}__function_toolset__{id}.validate_args` | running a function tool's `args_validator` |
| `{name}__function_toolset__{id}.call_tool:{tool}` | a function tool call |
| `{name}__dynamic_toolset__{id}.get_tools` | resolving a `DynamicToolset`, or the tools of a `DynamicCapability` |
| `{name}__dynamic_toolset__{id}.validate_args` | running a dynamic toolset tool's `args_validator` |
| `{name}__dynamic_toolset__{id}.call_tool:{tool}` | a dynamic toolset tool call |
| `{name}__mcp_server__{id}.get_tools` | listing an MCP server's tools |
| `{name}__mcp_server__{id}.get_instructions` | an MCP server's instructions |
| `{name}__mcp_server__{id}.call_tool` | an MCP tool call |
| `{name}__event_stream_handler` | one event delivered to an `event_stream_handler` |

A model other than the agent's default adds its id to the step name
(`{name}__model.request.{model_id}`). A step name that recurs, such as a second `agent.run()` in
the same task or the same tool called twice, gets an encounter-order suffix (`#2`, `#3`, ...). Await
one run before starting the next in the same task.

A run started without `run_id=` gets a default built from the task ID, the agent's `name`, and how
many runs that agent has started in the task so far, and its default `conversation_id` follows from
it. A retried task therefore gives each run the IDs it had before the crash. Runs are numbered in the
order they start, so pass `run_id=` to runs of one agent that start concurrently. A run started inside
a step, such as a sub-agent called from a tool, gets a random ID: the step's result is replayed
without running it again.

An async function tool with [`durable=False`](../durable_execution/overview.md#running-a-tool-outside-the-durable-unit) gets no step:
it runs in the task handler on every attempt, so keep it deterministic and free of I/O.

A `DynamicToolset` built with `per_run_step=False` is resolved once per run and held for its steps.
Its factory, and the `for_run` of the toolset it returns (for an `MCPToolset`, its `auth` or
`headers` function), run in the task handler outside any step on every attempt, so keep them
deterministic and leave their I/O to the steps.

A tool call, model request or other step that raises an error a retry can't fix, such as `UserError` or
`UsageLimitExceeded` (any of [`NON_RETRYABLE_ERRORS`][pydantic_ai.durable_exec.NON_RETRYABLE_ERRORS]), has
that failure checkpointed: the task fails with the error, and each attempt of the retried task raises it
again from the checkpoint instead of running the step. Absurd can't be told not to retry a task for one
error, so the task still uses its remaining attempts. Only an error of one of those classes itself, which can be
rebuilt from its message, is checkpointed, so workflow code that caught it the first time catches it again: a
subclass such as `ContentFilterError`, and a `FallbackExceptionGroup`, `PydanticUserError` or
`WorkspaceOutputLimitError`, are not, and the step runs again as before.

A tool or durable operation that enqueued messages with `ctx.enqueue()` or emitted events with `ctx.emit()` before it
raised leaves them, as outside durable execution, when the run recovers from the error, such as with an
`on_tool_execute_error` hook: the step raises the error in the task handler, and a checkpointed failure keeps them,
so a retried task delivers them again.

These are not checkpointed and run again on replay:

- a tool call whose `ToolReturn.content` holds items that aren't `UserContent`.

Upgrading Pydantic AI Harness to a version that checkpoints the tools of a `DynamicToolset`, and of a
`DynamicCapability`, which reaches the agent as one, adds `{name}__dynamic_toolset__{id}` steps to
a run that uses them. Before, they ran in the task handler and ran again on every attempt. A task
already in flight still finds its other steps by name, but has no checkpoint for a dynamic tool it
called before the upgrade, so its next attempt calls that tool again, as the previous version did,
and checkpoints it from then on. A dynamic tool that runs its own steps, such as a durable
sub-agent, now runs them inside its step, so the results they saved before the upgrade aren't used.
Let tasks in flight whose dynamic tools have side effects that
aren't idempotent finish on the previous version before upgrading. A dynamic tool's return value
is now stored as JSON, so it must be JSON-serializable, and a dynamic tool that sets `durable=False`
raises a `UserError`.

Upgrading Pydantic AI to a version in which stateless
[`OpenAICompaction`](../models/openai.md#message-compaction) emits
[compaction events](../capabilities/compaction.md#compaction-events) adds two
`{name}__event_stream_handler` steps, one per event, to a run in which it compacts, so tasks already
in flight that compact this way and have an `event_stream_handler` resume with a different step
sequence: let them finish on the previous version before upgrading. Runs without an
`event_stream_handler`, or that don't use `OpenAICompaction(stateless=True)`, are unaffected by
that.

With [`ModelFallback`](../capabilities/model-fallback.md), or a hook of your own that raises
[`RetryModelRequest`](../capabilities/custom.md#model-request-attempts), stateless
`OpenAICompaction` now compacts in each request attempt, for the model serving it. Every attempt
that reaches compaction emits a compaction start event, even when its candidate isn't an
`OpenAIResponsesModel` and declines to compact; only an `OpenAIResponsesModel` candidate makes the
compaction call. When an attempt fails, its compaction is discarded and a later
`OpenAIResponsesModel` candidate compacts again. Stateless `OpenAICompaction` also makes a run retry
a request that exceeds the model's context window, even without `ModelFallback`: the request is
compacted and sent again, which is one more compaction call and one more model request. A task
already in flight that used stateless `OpenAICompaction` and hits either case can therefore resume
with extra steps; let it finish on the previous version before upgrading. Without `ModelFallback`, a
hook that raises `RetryModelRequest`, or an overflow, a step makes one attempt and compacts once, as
before.

With [`ModelFallback`](../capabilities/model-fallback.md) and a response handler in `fallback_on`, a
streamed response the handlers reject makes another attempt instead of being accepted, which adds
steps to the run. A task already in flight across the upgrade keeps accepting such a response, with
the warning it gave then, once it has recorded a step after the response, so it resumes with the
steps it recorded; a task that starts after the upgrade, or that stopped right after the response,
makes the other attempt. Let a task that streams with such a `ModelFallback` reach its next step on
the previous version before upgrading.

Upgrading Pydantic AI to a version in which `run_stream()` hands a streamed call to a tool that
requires approval or is external to a capability that resolves deferred tool calls, such as
`HandleDeferredToolCalls`, adds that handler's tool call and model request steps to a run that ended
on the call before, so tasks already in flight that call `run_stream()` with such a capability resume
with a different step sequence: let them finish on the previous version before upgrading.

## Constraints

- The agent needs a `name` (or pass `name=` to `AbsurdDurability`), and every function, MCP, or
  dynamic toolset needs a unique `id`; `Agent(...)` raises a `UserError` otherwise. Don't rename
  either once deployed: in-flight tasks re-run the steps whose names changed.
- A tool call that a replay reaches with different arguments than the call its saved step recorded, for
  example after a code change or when a Code Mode snippet takes another branch, fails the run with
  `ReplayDivergenceError` instead of returning the other call's saved result. Each saved step keeps a hash of
  the call's arguments as the model or the snippet sent them, before defaults are filled in, so adding an optional
  parameter or changing a default doesn't fail in-flight tasks.
- A checkpointed tool's return value is stored as JSON, so it must be JSON-serializable.
- A step is checkpointed after it runs, so a crash between a tool's side effect and its checkpoint
  re-runs the tool. Keep side effects in tools and in an `event_stream_handler` idempotent.
- Function, MCP, or dynamic toolsets passed per run with `run(toolsets=...)` inside a task raise a
  `UserError`; register them on the agent instead. `ExternalToolset` is allowed, and so is a
  `FunctionToolset` whose tools are all async and set `durable=False`.
- Inside a task, a capability passed to `run(capabilities=[...])` or added by
  `override(capabilities=...)` whose
  [`@durable_operation`][pydantic_ai.capabilities.durable_operation] methods the agent didn't bind
  raises a `UserError`. Attach it to the agent instead; a replacement that keeps the `id` of one of
  the agent's own capabilities and its implementation of each operation dispatches through that
  capability's operations. See the [wrapper rules](../capabilities/custom.md#durable-capability-operations).
- Streaming inside a task is not live: the model stream is consumed inside the step, then its
  final response is replayed to the caller, one event per part.
- The waits between checks of a background response or a [`BatchModelRequests`](../batch.md#durable-execution) batch are
  Absurd sleeps: the task is suspended until a wait is over, so no worker holds it while a batch is
  processed. When Absurd wakes the task, its run passes the waits it already did straight away.
- With [`RetryOnModelErrors`](../capabilities/retry-on-model-errors.md), a model request that fails is
  checkpointed with its error, and a resumed or retried task raises that error again without sending the
  request. So `max_attempts` counts a request's attempts across every run of the task: a task retry adds
  none, and still covers a crash. The capability does the waiting for a `retry_after` itself, so one longer
  than its `max_delay` isn't retried. The run has no replay-safe clock, so with a `request_timeout` or a run
  deadline, a resumed task can decide differently whether to retry than it did the first time. Only Pydantic
  AI's own model errors are saved: with any other exception `retry_on` names, such as your own
  `ModelAPIError` subclass, the step runs again as before, so the request is sent again when the task
  resumes or is retried. An agent with `RetryOnModelErrors` writes a kind of checkpoint earlier versions
  can't read, so when you upgrade, drain in-flight tasks and deploy all workers together.
- Without it, a model request that fails with a model error that has a `retry_after` (read from a provider's
  `Retry-After` header, for example) is checkpointed as a failed attempt. The task then sleeps that
  long with Absurd's durable `sleep_for` (the `{name}__model.request.retry_after` step), which
  suspends it until then without using one of its attempts, and the request runs again as the next
  occurrence of its step. The wait is capped at the delay the task's `RetryStrategy` would wait
  before its next attempt, or at a minute, whichever is longer. Each model request waits at most as
  many times as the task has attempts left after the current one; after that, the model error fails
  the run and Absurd's own retry applies.
  The suspension leaves `agent.run` as Absurd's `SuspendTask`, so an `on_model_request_error` hook
  that handles every exception has to re-raise it.
- A model request that streams again after Absurd retries the task, or after a `retry_after` wait, reports a higher
  [`execution_attempt`][pydantic_ai.messages.ModelResponseOrigin.execution_attempt] on the
  [`origin`](../agent.md#replaced-responses) of its events, so an `event_stream_handler` can drop the earlier run's
  events. It adds the task's attempt to the waits the request already made, so it can skip numbers.

## Waiting for approvals and answers

A [`HandleDeferredToolCalls`](../capabilities/handle-deferred-tool-calls.md#a-handler-that-takes-a-token)
handler that takes a resume token, and [`AskUser`](ask-user.md), get an answer on a deferred tool call
without ending the run, through
[`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event]. Inside a task, the
wait is an Absurd event: the task is suspended until the answer arrives, so a person can take days
and no worker holds the task meanwhile, and the woken task replays its checkpoints without asking again.

- **The token names the task's queue**: it's `<queue name>:<event key>`, where the event key is a
  UUID a `{name}__external_event.{wait}` step draws for each wait (`{wait}` is the `name` of
  `HandleDeferredToolCalls`, `'deferred_tool_calls'` by default, or `'ask_user_question'` for
  `AskUser`), so a token for an earlier wait never resolves a later one.
- **The handler runs in a `{name}__external_event.{wait}.ask` step**, in the worker running the
  task, with the run's own `RunContext`. The step is checkpointed, so a woken or retried task
  doesn't call it again, and an answer it returns in place is reused. A crash before its checkpoint
  runs it again: keep it quick and idempotent, for example by keying the message it sends on the token.
- **The answer is an Absurd event**:
  `resolve_external_event(client, token, payload)` from `pydantic_ai_harness.absurd` emits it on
  the token's queue with an `AsyncAbsurd` client for the same database, and
  `fail_external_event(client, token, reason)` ends the wait without an answer. Absurd keeps the
  first event emitted under a name, so the first resolution ends the wait and a later one has no
  effect. An event that `resolve_external_event` didn't emit, such as the `DeferredToolResults`
  JSON emitted with a plain `emit_event`, ends the wait with an
  [`ExternalEventError`][pydantic_ai.external_events.ExternalEventError] instead of an answer.
- **A `timeout` is the event wait's timeout**, rounded up to whole seconds, as Absurd takes them.
  When it expires, Absurd wakes the task, the wait raises `ExternalEventError`, and
  `HandleDeferredToolCalls` denies the pending calls. A `{name}__external_event.{wait}.timed_out`
  step records that, so a later attempt of the task doesn't wait again, even if the token was
  resolved in the meantime. Without a `timeout`, the task waits until the event arrives.

The event key is in the task's checkpoints and isn't a secret: anyone who can write to the Absurd
database can emit the event and resolve the wait without going through your approval endpoint, so
protect the database as you would the tasks themselves, and authorize the approver in your endpoint.

No work keeps running alongside the run across a wait, as the suspension ends the run:
[`ctx.in_flight`][pydantic_ai.tools.RunContext.in_flight] raises a `UserError` in a task
([#14500](https://github.com/pydantic/pydantic-ai/issues/14500)), so a wait can't be combined with
background work, and [`BackgroundTools`](background-tools.md) runs its tools in the foreground, or
refuses `parallel_execution_mode='parallel_ordered_events'`. See
[Waiting inside a run](../durable_execution/overview.md#waiting-inside-a-run).

The suspension leaves `agent.run` as Absurd's `SuspendTask`, as a durable sleep does; let it
propagate to the worker. Changing a wait's `name`, or adding or removing a wait, changes the task's
step names, so let in-flight tasks finish on the previous version before deploying it.

## Parallel execution

Tool calls run sequentially by default. Pass `parallel_execution_mode='parallel_ordered_events'` to
run them concurrently; plain `'parallel'` is not supported. Each tool call then names its steps after
its own unit (`<step>.unit-<hash>`), so concurrent calls' steps are numbered apart and replay to their
own checkpoints whatever order they start in. Changing which tool calls run concurrently changes their
step names, so let in-flight tasks finish before deploying such a change. Output tools and
`durable=False` tools aren't scoped that way, so in a task they run one at a time, as do the calls a
tool makes itself, such as `CodeMode`'s.
Only the steps Pydantic AI manages inside the tool call are scoped to it: a step made with the engine's
SDK directly needs a call-specific name. Stay sequential if another capability's
`wrap_tool_execute` awaits and records a durable step before it calls `handler`: that step is named
as usual, so concurrent calls can reach it in a different order on replay.

Inside a task, [`BackgroundTools`](background-tools.md) refuses this mode with a `UserError`: a
suspension ends the run, which would cancel background tasks and lose their results.

## Code Mode

`AbsurdDurability` composes with [Code Mode](code-mode.md): each tool call made from `run_code` is
its own step, served from its checkpoint on replay, while the `run_code` body itself re-runs.

## Migrating from `pydantic-ai-absurd`

Import `AbsurdDurability` and `AbsurdParallelExecutionMode` from `pydantic_ai_harness.absurd`
instead of `pydantic_ai_absurd`. Tasks in flight during the switch from
[`pydantic-ai-absurd`](https://github.com/Kludex/pydantic-ai-absurd) 0.8 resume without repeating work: step
names match, and its checkpoints replay as they are. New tool steps also store a hash of the call's arguments, so
downgrading while a task is in flight isn't supported. A toolset without an `id` now needs one, and adding it
re-runs that toolset's steps in tasks in flight. `AbsurdAgent`, `AbsurdModel`,
`AbsurdFunctionToolset`, and `AbsurdMCPToolset` are not ported; move to the capability first.

## Relation to Step Persistence

`AbsurdDurability` resumes a single run after a crash. [Step Persistence](step-persistence.md)
records runs so they can be resumed, forked, or replayed later as separate invocations. The two
compose.

## Telemetry

`AbsurdDurability` emits no spans of its own. Pydantic AI's agent run, model request, and tool spans cover the work, and Absurd records the durable steps it runs (see [What gets checkpointed](#what-gets-checkpointed)).

## Further reading

- [Pydantic AI capabilities](https://pydantic.dev/docs/ai/capabilities/overview/)
- [Absurd](https://github.com/earendil-works/absurd)

## API reference

::: pydantic_ai_harness.absurd.AbsurdDurability

::: pydantic_ai_harness.absurd.resolve_external_event

::: pydantic_ai_harness.absurd.fail_external_event
