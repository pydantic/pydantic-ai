---
title: Background Tools
description: "Run slow Pydantic AI tools in the background so the agent keeps working, then deliver each tool's result to the model as a follow-up message when it finishes."
---

# Background Tools

Run slow tools in the background so the agent keeps working without waiting. Use `BackgroundTools`
when the model can handle other work until the result is ready.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/background_tools/)

Install the OpenAI provider before running this example:

```bash
pip/uv-add "pydantic-ai-slim[openai]" pydantic-ai-harness
```

```python
import asyncio

from pydantic_ai import Agent
from pydantic_ai_harness import BackgroundTools

agent = Agent('{{ openai:medium }}', capabilities=[BackgroundTools()])

@agent.tool_plain(metadata={'background': True})
async def slow_research(query: str) -> str:
    """Research a topic thoroughly. Runs in the background."""
    await asyncio.sleep(60)  # Replace with real work.
    return f'Research findings for {query!r}'
```

By default, any tool with `metadata={'background': True}`, or `long_running=True` in its [behavior annotations](../tools.md#behavior-annotations), runs in the background. `BackgroundTools` tells the model how to continue while the tool runs.

```mermaid
flowchart TB
    accTitle: Background Tools: slow tools run while the agent keeps working
    accDescr: The model calls slow_research(query) through BackgroundTools. BackgroundTools starts slow_research in the background and immediately returns a started message with a task ID, so the model continues with other calls or ends its turn. When slow_research finishes, BackgroundTools enqueues a BackgroundToolResultPart with the result and the same task ID for the next model request. If the run stops early, unfinished background tasks are cancelled.
    model(["model"])
    cap["BackgroundTools()"]:::capability
    tool["slow_research<br/>runs in background"]
    part["BackgroundToolResultPart<br/>result + same task ID"]:::capability
    cancelled["unfinished task cancelled<br/>on early stop"]:::blocked

    model -->|"slow_research(query)"| cap
    cap -->|"starts task"| tool
    cap -->|"started + task ID;<br/>model keeps working"| model
    tool -->|"finishes"| part
    part -->|"enqueued for next request"| model
    tool -.-x cancelled

    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Selecting which tools run in the background

`BackgroundTools(tools=...)` accepts the standard [`ToolSelector`][pydantic_ai.tools.ToolSelector]:

```python
from pydantic_ai_harness import BackgroundTools

# Default: metadata={'background': True}, or long_running=True
BackgroundTools()

# By metadata key
BackgroundTools(tools={'background': True})       # metadata only; ignores long_running
BackgroundTools(tools={'kind': 'research'})       # custom metadata key

# By name
BackgroundTools(tools=['slow_research', 'deep_dig'])

# By function
BackgroundTools(tools=lambda ctx, td: td.name.startswith('research_'))
```

### Long-running tools

The default selector also picks up a tool you annotate with `long_running=True`, so a tool that states it's slow
runs in the background without extra metadata:

```python
from pydantic_ai import Agent, ToolAnnotations
from pydantic_ai_harness import BackgroundTools

agent = Agent('{{ openai:medium }}', capabilities=[BackgroundTools()])

@agent.tool_plain(annotations=ToolAnnotations(long_running=True))
async def render_video(script: str) -> str:
    return f'Rendered {script!r}'
```

A tool's `background` metadata wins over the annotation: `metadata={'background': False}` keeps a long-running
tool in the foreground, and `metadata={'background': 'optional'}` lets the model decide. A tool with
`long_running=False`, or no annotation, isn't affected. When you pass your own `tools=...` selector, it replaces
the default, and the annotation only counts if your selector checks it.

### Letting the model decide

Use `metadata={'background': 'optional'}` to let the model decide for each call. The model sees a
`run_in_background` argument, but your function does not receive it.

A tool selected by `BackgroundTools(tools=...)` always runs in the background. Sequential tools,
sequential runs (see [Durable execution](#durable-execution)), realtime sessions, and calls that
code mode's `run_code` makes from its sandbox run normally, even with `run_in_background`. Do not
use `run_in_background` as one of your function's own parameters.

```python
from pydantic_ai import Agent
from pydantic_ai_harness import BackgroundTools

agent = Agent('{{ openai:medium }}', capabilities=[BackgroundTools()])

@agent.tool_plain(metadata={'background': 'optional'})
async def slow_research(query: str) -> str:
    return f'Research findings for {query!r}'
```

### Marking tools in bulk

Combine with [`SetToolMetadata`](../capabilities/set-tool-metadata.md) or `FunctionToolset.with_metadata(...)` to mark several tools as background without touching individual definitions:

```python
from pydantic_ai import Agent, FunctionToolset
from pydantic_ai_harness import BackgroundTools

async def deep_research(query: str) -> str:
    return f'Research findings for {query!r}'

async def crawl_site(url: str) -> str:
    return f'Crawled {url}'

research_tools = FunctionToolset([deep_research, crawl_site]).with_metadata(background=True)
agent = Agent(
    '{{ openai:medium }}',
    toolsets=[research_tools],
    capabilities=[BackgroundTools()],
)
```

### Moving a foreground call to the background

Pass a [`RunningCalls`][pydantic_ai_harness.background_tools.RunningCalls] handle to `BackgroundTools(calls=...)`
to inspect eligible foreground calls from outside the agent loop (for example, a terminal shortcut) and move one
to the background without restarting it. Set `tools=[]` and `model_facing=False` alongside `calls=...` to keep
backgrounding strictly host- or user-driven, without adding background instructions, auto-backgrounding marked
tools, or exposing `run_in_background` arguments:

```python {test="skip - needs a live model and waits on a running tool"}
import asyncio

from pydantic_ai import Agent
from pydantic_ai_harness import BackgroundTools, RunningCalls

calls = RunningCalls()
agent = Agent(
    '{{ openai:medium }}',
    capabilities=[BackgroundTools(tools=[], model_facing=False, calls=calls)],
)


async def background_running_calls() -> None:
    # Call from the event loop running the agent, e.g. a key handler or a timer.
    for call in calls.live():
        if not call.backgrounded:
            calls.background(call)


async def main() -> None:
    run = asyncio.create_task(agent.run('Run the slow build'))
    await asyncio.sleep(5)
    await background_running_calls()
    print((await run).output)
```

`calls.live()` returns a [`RunningCall`][pydantic_ai_harness.background_tools.RunningCall] snapshot
(`call_id`, `tool_name`, `backgrounded`, `run_id`) for each running eligible foreground call and
each call moved to the background that has not finished yet; pass `conversation_id=...` to filter by conversation.
A call is listed once its approval checks and `before_tool_execute` hooks have passed and the tool is about to run.
Each tracked call gets an opaque `invocation` identity on `RunningCall` and `BackgroundCallCompletion`, so concurrent
runs and repeated call IDs within one run stay isolated, and `calls.background(call)` and `calls.cancel(call)` reject
foreign handles and superseded invocations. `calls.background(call)` returns `True` only on the first accepted
request; unknown, foreign, completed, already-backgrounded, superseded, or ineligible calls (output tools,
sequential tools or sequential runs, realtime sessions, durable runs, and nested tool dispatches) return `False`.
`calls.cancel(call)` cancels a live backgrounded call tracked by the handle and returns `True` when cancellation was
requested (returning `False` for foreground, unknown, foreign, finished, or superseded calls); in both drain and detach
modes, the cancelled call delivers a failed cancellation `BackgroundToolResultPart` for the model.

By default, backgrounded calls stay attached to the originating run (`on_end='drain'`): the run stays open, the same
task transfers to `ctx.in_flight`, the model receives the started receipt immediately, and the final result arrives
once as a `BackgroundToolResultPart` before the run ends. Pass `RunningCalls(on_complete=...)` to detach backgrounded
calls from the originating run instead (`on_end='detach'`): the run can finish while the call keeps running,
`on_complete` receives a [`BackgroundCallCompletion`][pydantic_ai_harness.background_tools.BackgroundCallCompletion]
once it settles (including a failed `BackgroundToolResultPart` when cancelled), and
`await calls.aclose(conversation_id=..., reason=...)` cancels and drains any detached calls still running when the
owning session closes.

Detach mode is meant for tools that do not depend on run-scoped resources. Because a detached call's handler chain
still runs inside the originating run's scopes, a toolset the run entered (for example an MCP session such as
[`MCPToolset`][pydantic_ai.mcp.MCPToolset]), a toolset `for_run` copy's `__aexit__`, or a capability `wrap_run`
cleanup (such as [`Shell`](shell.md) with `persist_cwd=True` clearing the run cwd) can close resources or make the call fail
after the turn ends. When that happens, the call settles through `on_complete` with a failed `BackgroundToolResultPart`
-- `outcome='failed'` for tool-signalled failures (`ModelRetry`, `ToolFailed`), or `outcome='error'` with
`Tool failed with <ExceptionType>.` for unhandled exceptions -- and its `background_tools execute` span remains
parented to the originating run's span even after that span has ended. Use `RunningCalls()` without `on_complete`
(drain mode) when backgrounded calls need run-scoped resources to stay open.

### Moving a call to the background automatically

Set `auto_background_after=` to move a foreground call that's still running after that many seconds to the
background, and `background_on_queued_work=True` to move it as soon as content is queued for the run, such as a user
message sent while it runs or what `ctx.enqueue()` added, which the model can't address until the call returns. The
call keeps running: the model gets the started message right away and the result when the call finishes, as for a
call that ran in the background from the start.

```python
from pydantic_ai import Agent
from pydantic_ai_harness import BackgroundTools

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[BackgroundTools(auto_background_after=60, background_on_queued_work=True)],
)
```

Both are off by default, and apply to the same calls `calls.background()` can move, once their approval checks and
`before_tool_execute` hooks have passed. A tool with `metadata={'background': False}` is never moved. Content queued
with `priority='when_idle'` doesn't move a call, since it waits until the agent would otherwise stop, but content a
call enqueues itself does. Both work with `calls=...`: with `RunningCalls(on_complete=...)`, a call moved
automatically is detached like a call you moved.

## What happens during a run

When a background tool is called, the model immediately receives a started message with a task ID.
When the tool finishes, the run enqueues a `BackgroundToolResultPart` (from
`pydantic_ai_harness.background_tools`), a [`CapabilityPart`][pydantic_ai.messages.CapabilityPart],
for the next [`ModelRequest`][pydantic_ai.messages.ModelRequest].

Results of background calls the model made in the same response arrive in the order it made them: a call that
finishes first waits for the ones made before it, so the history is the same however the calls' timing goes.

- **History and UI adapters:** Find follow-ups in history by `BackgroundToolResultPart`; its
  `tool_name`, `tool_call_id`, and `outcome` fields identify the call. The Vercel AI and AG-UI
  message conversions omit capability parts, so follow-ups stay in server-side history.
- **Framing and return values:** Each follow-up wraps returned text, files, and
  [`ToolReturn.content`][pydantic_ai.messages.ToolReturn.content] (adjacent text joined on separate
  lines) in a `<pyai:data kind="background_tools.tool_result" tool_name="..." tool_call_id="...">` frame (adding `outcome="failed"` on handled
  failures and `outcome="denied"` when a hook refuses a call with `ToolDenied`), with a note that the
  tool wrote it, so the model can tell it apart from user or application text. Text imitating the frame's
  own tag or an application frame such as `<system>` is
  left in place with the same authorship note, so it cannot close the frame or spoof the
  application.
  [`ToolReturn.metadata`][pydantic_ai.messages.ToolReturn.metadata] is kept in the follow-up part's `metadata`, which isn't sent to the model.
- **Errors and retries:** `ModelRetry`, `ToolFailed`, `ApprovalRequired`, and `CallDeferred` (from
  the tool or a `before_tool_execute` or `after_tool_execute` hook), plus a `ValidationError` from
  those hooks, are delivered as failed follow-ups. `ModelRetry` and `ValidationError` count toward
  `retries` on delivery, and a result resets the count (the started message does neither, so
  `ctx.retry` and `ctx.last_attempt` match sequential tools). A `SkipToolExecution` raised by a hook is
  delivered as the call's result, counts as a successful call, and resets the retry count. Other tool
  exceptions end the run with the original exception, as for a sequential tool; raising `CancelledError`
  ends it as `RunCancelled`, like
  `ctx.cancel()`; exhausted retries end it with `UnexpectedModelBehavior`. Either way, the run ends at its next step after
  any in-flight model request finishes. A tool can call `ctx.cancel()` to stop the run and its
  other background tasks.

Each background call is tracked as work of kind `background_tool` in the run's [in-flight registry](../capabilities/custom.md#in-flight-work),
so the run emits an [`InFlightWorkEvent`][pydantic_ai.in_flight.InFlightWorkEvent] when it starts and settles, and a UI can show that the agent is
still working.

A run waits for its background tools to finish, also when it pauses for deferred tools. An output tool call
made while one runs doesn't end the run: it's [refused](../output.md#output-while-work-is-pending) with a free retry, and the run
keeps waiting, so a background tool that waits for the run itself to end deadlocks it. A pending call
counts toward `tool_calls_limit`. At a deferred-tool pause, the results are added to the message history
after the paused step, in the order the calls were made, so a resumed run sees them, even after a restart.
A failed tool still ends the run.

Results stay queued instead, and `BackgroundTools` doesn't queue them again, in two cases:

- other queued content includes a `ModelResponse` or an interrupted request;
- the run ends with a [`PendingModelResponse`](../batch.md#ending-a-run-while-it-waits),
  which ends it once its request is submitted: background tools still running are cancelled, and only
  results that already arrived stay queued.

Results left queued aren't delivered. When you drive the run with
[`agent.iter()`][pydantic_ai.agent.AbstractAgent.iter], you can read them from
[`AgentRun.pending_messages`][pydantic_ai.run.AgentRun.pending_messages]. With `run()`, `run_sync()`,
`run_stream()` or a UI adapter, they're dropped.

A tool's own `timeout` bounds how long the run waits for it, and a run's
[`timeout`](../timeouts.md#bounding-a-whole-run) bounds the whole wait.

Because the pause waits, `DeferredToolRequests` reaches the caller only after the slowest background
tool finishes. To answer approvals while background tools keep running, resolve them inside the run
with a [`HandleDeferredToolCalls`](../deferred-tools.md#resolving-deferred-calls-with-a-handler) handler.
If the run stops early, unfinished tools are cancelled and results that have not been delivered
are dropped. Async tools must allow cancellation; ignoring it can prevent the run from stopping.

!!! warning
    Python cannot stop a synchronous tool before it returns. Cancelling the run will still wait for
    that tool.

    A synchronous background tool may change shared data at the same time as the agent or another
    tool. Protect shared data from concurrent changes.

## Limitations

- `run_stream()` and `run_stream_sync()` wait for background tools but do not deliver their results.
  The streamed response may only say that the work has started. Use `run_stream_events()`, `run()`,
  `run_sync()`, or consume all of `agent.iter()` when the final response needs the result.
- A sequential tool can overlap background work that started earlier. Tools that must not overlap
  should protect their shared data or should not run in the background.
- Realtime sessions already run tools concurrently, so `BackgroundTools` leaves them unchanged.
- `after_tool_execute`, `on_tool_execute_error`, and the `wrap_tool_execute` hooks of capabilities
  listed after `BackgroundTools` run inside the background task and see the real result.
  `wrap_tool_execute` hooks of capabilities listed before it, and tool result events, see the
  started message.
- Follow-ups are delivered on the user channel inside `<pyai:data>` framing with an authorship
  note (including on text imitating a frame), but untrusted tool output (such as a fetched web page)
  can still contain prompt-injection text. Sanitize or constrain untrusted output inside the tool
  when needed.
- List `RepairToolArguments`, or `Coder`, which includes it, before `BackgroundTools`. Otherwise a
  malformed call that sets `run_in_background` is retried instead of repaired. A repaired call runs
  in the foreground.

## Telemetry

Pydantic AI's `execute_tool {tool_name}` span for a background call ends when the started message is
returned. `BackgroundTools` records the tool's actual work as a `background_tools execute {tool_name}`
span. It goes under the run's span, as the work outlives the call's span, and links to the call's
`execute_tool` span; `gen_ai.tool.call.id` also matches the two. Spans the tool opens are children
of the new span. For a call detached through `RunningCalls(on_complete=...)`, this span stays
parented to the originating run's span even after that run's span has ended.

| Attribute | Value |
| --- | --- |
| `gen_ai.tool.name` | The tool's name. |
| `gen_ai.tool.call.id` | The call's ID, the same as on the `execute_tool` span and the result's `tool_call_id`. |
| `pydantic_ai.background_tools.outcome` | How the call ended: `success`, `retried`, `failed`, `denied`, `interrupted` or `error`. |

`retried` is a `ModelRetry` or a validation error: the call asked for a retry, which reaches the model
as a failed result and counts toward the tool's `max_retries`, unless that budget is spent and the run
ends. `failed` is a `ToolFailed`, or an `ApprovalRequired` or `CallDeferred`, which can't defer a call
that is already running. `denied` is a hook skipping the call with `ToolDenied`, so the denial text is
delivered as the call's result. `interrupted` means the task was cancelled before the tool finished, usually
because the run stopped it. A tool that raises `CancelledError` itself is also recorded as
`interrupted`, though it ends the run. `error` is any other exception, which ends the run.

`retried`, `failed` and `error` set the span's status to error; `denied` and `interrupted` leave it unset.
For `interrupted` the run stopped the tool rather than the tool failing. A `BaseException` that isn't an `Exception` also
leaves it unset, and only `pydantic_ai.background_tools.outcome` says the call failed. An `Exception`'s
message is recorded only when the run includes content in traces, since it can quote the tool's
arguments or results. The span has no retry attempt attributes, which a foreground call's span
carries: a background retry is charged when its result is delivered, after this span ends, so the
attempt number isn't known yet. A call cancelled before it started has no `background_tools execute`
span.

The tool's result isn't on this span. When the run includes content in traces, it appears in the
input of the `chat` span of the model request that delivers it, which follows all of the run's
content settings. `BackgroundTools` makes no model or network calls of its own.

## Durable execution

`BackgroundTools` works with Temporal.

A run that executes tools sequentially runs background tools in the foreground. AWS Lambda does this
in every durable run, and Absurd and pgtask do it by default. The model is not told about background
calls, and a warning names the tools that run in the foreground.

Absurd and pgtask suspend a run by ending it, which would cancel any background task still running
and lose its result. So inside an Absurd or pgtask task with
`parallel_execution_mode='parallel_ordered_events'`, a run raises `UserError` when it prepares its
tools and one would run in the background: usually before its first model request, or later if a
background tool only becomes available mid-run, for example through `defer_loading` or a dynamic toolset.

With DBOS, `ctx.in_flight` is unavailable (see [#16537](https://github.com/pydantic/pydantic-ai/issues/16537)), so
background tools run in the foreground there, with one `UserWarning` per run and no background instructions for the
model. Put durable work in an explicit DBOS step and call that step from the tool. With a workspace attached, such a
call runs alongside the response's other tool calls, each in a [workflow of its own](dbos.md#parallel-tool-execution), so recovery
replays its steps. A DBOS workflow that started on
`pydantic-ai-harness` 0.80 or earlier, which ran such tools in the background, records its steps in a different
order, so let it finish on workers still running 0.80 or earlier, for example by deploying the newer version under a
new DBOS `application_version`. Recovered on the newer version, it could match its recorded steps to the wrong calls.

A background tool's `ctx.enqueue()` inside its durable activity, step or task is carried in that unit's
recorded result and queued when the tool finishes, on replay too, not while it runs. Other durable units,
such as an `event_stream_handler`'s, still refuse it.

## Agent spec (YAML/JSON)

Install Agent spec support before using this example:

```bash
pip/uv-add "pydantic-ai-slim[spec]" pydantic-ai-harness
```

```yaml
# agent.yaml
model: {{ openai:medium }}
capabilities:
  - BackgroundTools: {}
```

```python
from pydantic_ai import Agent
from pydantic_ai_harness import BackgroundTools

agent = Agent.from_file('agent.yaml', custom_capability_types=[BackgroundTools])
```

## Further reading

- [Injecting messages during a run](../message-history.md#injecting-messages-mid-run)
- [Pydantic AI capabilities](../capabilities/overview.md)

## API reference

::: pydantic_ai_harness.BackgroundTools

::: pydantic_ai_harness.background_tools.BackgroundCallCompletion

::: pydantic_ai_harness.background_tools.BackgroundToolResultPart

::: pydantic_ai_harness.background_tools.RunningCall

::: pydantic_ai_harness.background_tools.RunningCalls
