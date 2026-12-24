---
title: Render Workflows
description: Run agents in the background with separate retry, timeout, and compute settings for model requests and tools.
---

# Render Workflows

Run long-running Pydantic AI agents in the background with Render Workflows. When deployed, a workflow service groups your
registered Python task definitions, and Render executes each task run in its own instance. Your application starts a root-level task run that
calls `agent.run(...)`; the integration starts [chained task runs](https://render.com/docs/workflows-defining#chaining-task-runs) for supported model and tool operations. Each run
has its own status, logs, and result, and you can set different retries, timeouts, and compute plans. For example,
a document-processing tool can have a longer timeout than the model requests around it.

The integration does not checkpoint agent progress. If the task run that calls `agent.run(...)` retries, the agent
starts again and can repeat completed model requests and tool calls. Use it when your application can handle
repeated work.

If you only need background execution, a native Render task around `agent.run(...)` may be enough.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/render/) | [Detailed reference](#task-definitions-and-chained-task-runs)

```mermaid
flowchart TB
    accTitle: Render Workflows: each model request and tool call as its own task run
    accDescr: Your app gets run.id at once from start_task('support', [prompt]) and status and results later from get_task_run. The Render workflow service's support root task run from @workflows.task calls agent.run. RenderWorkflows chains one task run and instance per call, support__model.request or a call_tool run under support__function_toolset__, each with its own retries, timeout and plan.
    subgraph app["Your app"]
        start["start_task('support',<br/>[prompt])"]
        check["get_task_run(id)"]
    end
    subgraph render["Render workflow service"]
        root["support<br/>root task run, from<br/>@workflows.task"]
        workflows["RenderWorkflows(app)<br/>one chained task run<br/>and instance per call"]:::capability
        request["support__model.request<br/>own retries, timeout<br/>and plan"]:::capability
        tool["support__function_toolset__<br/>&lt;agent&gt;.call_tool<br/>own retries, timeout, plan"]:::capability
    end
    start <-->|"run.id back at once"| root
    check <-->|"status and results, later"| root
    root -->|"agent.run(prompt)"| workflows
    workflows <-->|"model request"| request
    workflows <-->|"tool call"| tool
    classDef capability stroke:#E520E9,stroke-width:2px
```

## Prerequisites

The example uses Pydantic AI's `TestModel` and a mock weather tool, so it needs no LLM API key or Render deployment.
The model generates sample tool arguments and returns fixed text rather than interpreting the prompt.

You need Python 3.11 or later. Install the [Render CLI](https://render.com/docs/cli) 2.28.0 or later separately. The integration requires Render SDK 1.6.0 or later.

## 1. Install dependencies

In a new directory, initialize a project with [uv](https://docs.astral.sh/uv/) using `uv init --bare`; for an existing uv project, run the installation command directly. If you use pip, first create and activate a virtual environment.

```bash
pip/uv-add "pydantic-ai-harness[render]"
```

The `render` extra supplies the Python SDK and its `render-workflows` executable.

## 2. Add the integration to an agent

Save the following as `app.py` in your project directory:

```python {title="app.py" names="defined"}
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from render import TaskContext, Workflows

from pydantic_ai_harness import RenderWorkflows


async def get_weather(city: str) -> str:
    return f'It is sunny in {city}.'


app = Workflows()
workflows = RenderWorkflows(app)
agent = Agent(
    TestModel(custom_output_text='The workflow completed.'),
    name='support',
    tools=[get_weather],
    capabilities=[workflows],
)


@workflows.task
async def support(ctx: TaskContext, prompt: str) -> str:
    del ctx
    return (await agent.run(prompt)).output
```

If you already have an agent, keep its model, instructions, and tools. Add `workflows` to its `capabilities` list,
and put the call to `agent.run(...)` inside a function decorated with `@workflows.task`, as shown above. Create the
agent and its tools at module load time so Render can register their tasks before starting the worker; attach
one `RenderWorkflows` instance per agent and use the same `app` object throughout.

`support` is a registered task definition. Each time the CLI, SDK, or API submits it, Render creates a new root-level task run.
Render supplies the `TaskContext`, so the caller passes only `prompt`. During that run, the integration uses
`TaskContext.run()` to start chained task runs for supported model and tool operations. Using a plain `@app.task`,
or calling the agent outside a `@workflows.task` function, leaves those operations in the same process as the agent.

## 3. Start the local task server

From the directory containing `app.py`, run:

```bash
py-cli render workflows dev -- render-workflows app:app
```

The server listens on port `8120` and lists the registered tasks, including `support` and `support__model.request`.
Keep it running for the following commands.

With pip, run `render workflows dev -- render-workflows app:app` from your activated environment. The [local development guide](https://render.com/docs/workflows-local-development) covers port options and the local server's limits.

## 4. Run the agent and check its result

In another terminal, start the `support` task with a prompt:

```bash
render workflows tasks runs start support --local --input '["Check the weather."]' --confirm --output json
```

Copy the returned `id` into the following command to check the task run's status and retrieve its result:

```bash
render workflows tasks runs show <RUN_ID> --local --output json
```

A successful run has `status: "completed"` and `results: ["The workflow completed."]`. If the job is still running, repeat the status command until it finishes.

To inspect the model and tool calls separately, list their task runs:

```bash
render workflows tasks runs list 'support__model.request' --local --output json
render workflows tasks runs list 'support__function_toolset__<agent>.call_tool' --local --output json
```

This example produces two model requests and one weather-tool call, each with a `parentTaskRunId` matching the root-level task run's ID. Keep the server running to try the Python client in step 7. Stop it with Ctrl+C when you are done; its in-memory run history is lost on shutdown.

## 5. Use your own model and tools

Install the provider dependency for the OpenAI example:

```bash
pip/uv-add "pydantic-ai-slim[openai]"
```

To make real model requests, set `OPENAI_API_KEY` in the terminal where you start the worker. In `app.py`, replace
`TestModel(custom_output_text='The workflow completed.')` with `'{{ openai:medium }}'` and remove the `TestModel` import.
Restart the server and repeat step 4; the response now comes from the model and will vary with the prompt.

Replace `get_weather` with your own tool functions and update the agent's `tools` list to use them. Their arguments
and results must be JSON serializable because the integration sends them between tasks. For a document-processing
tool, for example, pass a document ID or storage URL and load the document inside the tool.

You can keep `TestModel` and the mock weather tool while working through the remaining steps without an LLM API key.

## 6. Configure retries and timeouts

To give model requests and tool calls different retry limits, timeouts, or compute, replace the `app` and
`workflows` declarations in `app.py` with the following block. Keep it before the `Agent(...)` declaration:

```python {names="defined"}
from render import Options, Retry, Workflows

from pydantic_ai_harness import RenderWorkflows

app = Workflows()
workflows = RenderWorkflows(
    app,
    model_options=Options(
        retry=Retry(max_retries=3, wait_duration_ms=1_000),
        timeout_seconds=300,
        plan='flex',
    ),
    tool_options=Options(
        retry=Retry(max_retries=2, wait_duration_ms=1_000),
        timeout_seconds=120,
        plan='2c-4g',
    ),
)
```

To set the timeout for the entry task run that contains the agent loop, replace `@workflows.task` above `support` with
`@workflows.task(timeout_seconds=600, plan='flex')`. Restart the local server and repeat step 4 to check that the
updated task still runs. These settings are fixed when tasks register and cannot change between invocations.

For task configuration, see [Task options and tool opt-out](#task-options-and-tool-opt-out).

A chained task run whose operation raises an error a retry can't fix
([`NON_RETRYABLE_ERRORS`][pydantic_ai.durable_exec.NON_RETRYABLE_ERRORS], such as `UserError` or `UsageLimitExceeded`)
isn't retried: a task's `Retry` applies to every failure, so the task run finishes with the error as its result instead,
and the calling task run raises it again: its class, or the listed class it subclasses, with its message. A
`FallbackExceptionGroup` whose every error is one of these, an `UnsupportedSettingWarning` raised for a `fallback_on`
that names it, a `PydanticUserError` or a `WorkspaceOutputLimitError` comes back as a `UserError` that names it, and
other attributes of the error are dropped.

A model task's model error, such as a `ModelHTTPError`, reaches the calling task run as itself, with its fields, so
[`ModelFallback`](../capabilities/model-fallback.md) and `on_model_request_error` hooks see it. A request the provider
rejected ([`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError], such as a 400) isn't
retried. Any other model error fails the task run, which `model_options` retries, and the calling task run raises the
model error from Render's final `TaskRunError`.

A chained task run whose tool or durable operation fails after it enqueued messages with `ctx.enqueue()` or emitted
events with `ctx.emit()` carries them in its failure, and the calling task run delivers them before it raises the error,
as outside durable execution: a run that recovers from the error, such as with an `on_tool_execute_error` hook, sees
them. Only the attempt Render gives up on counts. The error the calling task run raises is Render's `TaskRunError`, with
the message `Subtask failed: ` and the original error's message. An error the run decides on by its class, such as a
model error, `RetryModelRequest`, or one a retry can't fix, still drops them, and so does a failure that would carry
more than 32 KiB of them, such as a file a tool enqueued. The usage a failed task run added is dropped, as before.

!!! warning "A failed task run's messages and events are plain text in its error"
    Render keeps nothing of a failed task run but its error message, so the messages and events a failed tool or
    durable operation carries are written into it as JSON after a marker, and shown wherever that message goes: the
    failing worker's log, where the SDK writes `Task execution failed: ...`, and the task run's error, which the
    Render Dashboard shows and the calling task run's SDK raises as `Subtask failed: ...` before this integration
    takes them back out, along with any log sink those go to. There is no way to keep them out of those places. A
    tool that enqueues content the people who can read those logs shouldn't see should not raise after enqueueing it.

During a rolling deploy, a worker on an earlier version fails its task runs with the original error's message alone,
which a newer calling task run handles as before, without the messages and events. A calling task run on an earlier
version, though, gets a newer worker's encoded failure as is, so its `TaskRunError` message holds the marker and the
JSON, and nothing is delivered. Deploy every worker of the workflow service together, or expect that text in errors
while both versions run.

Any other failed chained task run can retry while the entry task run waits. Retrying the entry task run restarts
`agent.run(...)`, so model and tool calls that already finished may run again. The Render SDK also does not let this
integration assign stable idempotency keys to chained calls.
Either kind of retry can repeat an external action performed before its result was recorded; use application-level
idempotency keys or deduplication for writes and API requests that must not happen twice.

Render doesn't wait the delay a model error asks for in its `retry_after` (read from a provider's `Retry-After`
header, for example). A task's `Retry` sets the wait between its attempts when the task is registered, with no way to
change it for one failure, and a task run can't sleep durably, so a chained model request task run is retried after
`wait_duration_ms` and `backoff_scaling` whatever the provider asked for. Size those for your provider's rate limits,
or give model requests no retries and let a [fallback model](../capabilities/model-fallback.md)
take over.

Render retries are separate from Pydantic AI's `ModelRetry`, which asks the model to correct or reconsider a call,
and from retries in the provider SDK. Account for all three when setting retry limits and timeouts; see the
[Pydantic AI retry guide](../retries.md).

A run started without `run_id=` gets a default built from the entry task run's ID, the agent's `name`, and how many
runs that agent has started in the attempt so far, and its default `conversation_id` follows from it. A retry of the
entry task run keeps its ID, so the restarted run gets the IDs the failed attempt had. Runs are numbered in the order
they start, so pass `run_id=` to runs of one agent that start concurrently. A run inside a chained task run, such as a
sub-agent called from a tool, takes its default from that task run's ID in the same way, so a retry of the chained task
run gives it the same IDs. A run in a task that Render gives no task run ID gets a random ID.

## 7. Call the agent from Python

Your application decides when to start a run of `support`. It can send every request or only selected background jobs,
and it can run on Render or another platform such as AWS. With the local task server still running, save this as
`submit.py` alongside `app.py`:

```python {title="submit.py" names="defined"}
import asyncio

from render import RenderAsync


async def main() -> None:
    client = RenderAsync()
    run = await client.workflows.start_task('support', ['Check the weather.'])
    print(run.id)


if __name__ == '__main__':
    asyncio.run(main())
```

Run it in a second terminal:

```bash
py-cli env RENDER_USE_LOCAL_DEV=1 python submit.py
```

`RENDER_USE_LOCAL_DEV=1` directs the client to the local server without requiring a Render API key. The script
prints the root-level task run ID as soon as Render accepts the request, without waiting for the agent's answer.

To retrieve that run's status and result, save this as `check_run.py`:

```python {title="check_run.py" names="defined"}
import asyncio
import json
import sys

from render import RenderAsync


async def main() -> None:
    client = RenderAsync()
    run = await client.workflows.get_task_run(sys.argv[1])
    print(json.dumps(run.to_dict(), indent=2))


if __name__ == '__main__':
    asyncio.run(main())
```

Pass the ID printed by `submit.py`:

```bash
py-cli env RENDER_USE_LOCAL_DEV=1 python check_run.py <RUN_ID>
```

Repeat the check while the run is pending or running. On success, the response has `status: "completed"` and the
agent's output in `results`; a failed run includes an `error`. With the unchanged test model, expect
`results: ["The workflow completed."]`.

For a FastAPI endpoint or another web application, use the `start_task` call in your request handler and return
`run.id` with HTTP `202 Accepted`. This avoids HTTP timeouts while a long-running LLM task finishes. Add a separate
status endpoint that calls `get_task_run` with that ID, so the browser or API client can check for the result.
Verify that the run belongs to the requesting user before returning its details, and keep Render credentials on
the server.

## 8. Deploy the agent to Render

Once the local example works, deploy the project as a [workflow service](https://render.com/docs/workflows-tutorial#4-create-a-workflow-service).
Review the [execution limits](#execution-limits) below, then:

1. Push the project and its dependency files to your Git provider. Include the lockfile so the build installs
   the versions you tested locally.
2. Create a workflow service linked to that repository. Set its root directory to the folder containing `app.py`
   and its build command to install the project's dependencies. For a uv project whose dependencies are available
   in the build, use `uv sync --locked`.
3. Set the start command to `uv run render-workflows app:app` (`render-workflows app:app` for pip), and add the
   provider credentials, such as `OPENAI_API_KEY`, to the workflow service's environment. Deploy and check that `support`
   appears in its task list.
4. In the application that submits tasks, set `RENDER_API_KEY` to a [Render API key](https://render.com/docs/api#1-create-an-api-key).
   Remove `RENDER_USE_LOCAL_DEV` and `RENDER_LOCAL_DEV_URL` if set, then replace `'support'` in `submit.py` with the
   deployed task's slug, such as `'my-workflow/support'`. Copy the actual slug from the task's Dashboard page.
5. Run `uv run python submit.py`, then `uv run python check_run.py <RUN_ID>` with its returned ID. With pip, use
   `python` in the activated environment. The same client calls now submit and inspect a hosted root-level task run.

Render's [task submission guide](https://render.com/docs/workflows-running) covers authentication and other ways
to trigger the deployed task.

## Task definitions and chained task runs

The capability registers definitions for these operations:

- model requests, buffered stream requests, compaction, token counts, and suspended-response cleanup;
- per named function toolset, shared by its tools, argument validation and tool calls;
- per MCP and dynamic toolset, discovery, instructions, validation, and calls;
- `event_stream_handler` delivery;
- each method another capability declares with `@durable_operation`.

Render's limit of 500 task definitions per workflow service counts the entry task definition and these generated definitions.
Each definition can produce many chained task runs, which Render schedules and bills individually.

A [`DynamicToolset`][pydantic_ai.toolsets.DynamicToolset]'s factory is re-resolved in each child task that lists or
calls its tools, with that task's run context. If the tool it returns for a call has a different argument schema or
[`kind`][pydantic_ai.tools.ToolDefinition.kind] than the one it listed, such as one that needs approval when the
listed one didn't, the call raises a [`UserError`][pydantic_ai.exceptions.UserError] instead of running the tool. What
a `prepare_tools` or other wrapper changes in the listed tool doesn't count.

## Task names for capability toolsets

Every registered leaf toolset needs a stable `id` because Render uses it in persisted task names. Pydantic AI rejects
missing or duplicate IDs before Render registers the tasks. This requirement also applies to toolsets contributed
by capabilities and to tools you keep in the parent task run with `resolve_tool_options`. When writing a custom
capability, give the toolset returned by `get_toolset()` an ID, such as `FunctionToolset(id='search')`.

## Sub-agent delegation

Configure the parent's `resolve_tool_options` callback to return `False` for `delegate_task`, as shown in
[Task options and tool opt-out](#task-options-and-tool-opt-out). This keeps delegation in the parent task run, where
`SubAgents` can track its call limits and access the active run state.

To run a delegate's model requests and supported tools as chained Render task runs, construct its `Agent` at
module load time with its own `RenderWorkflows` instance, using the same `Workflows` app as the parent agent. Without
that configuration, the delegated agent runs inside the parent task run.

Successful chained operations contribute usage and buffered events to the calling Pydantic agent run. A failed
operation forwards its events in its failure, as described under step 6, but not its usage, and `ModelRetry`
attempts forward neither. The delegation limit applies within one active
parent task run; it does not impose a shared budget across retries of that run or separate root-level runs.

Immediate capability events require a synchronous decision before their emitter continues, which cannot be
buffered across a chained task run. The integration rejects those events across the task boundary, so keep tools
that emit them inline.

## Large tool outputs

`ToolOutputLimits` measures and reduces a tool return after the tool task run returns to its parent run.
Configure `resolve_tool_options` to return `False` for its `read_tool_result` and `grep_tool_result` helpers so they
read from the same task that stored the result.

In `Spill` mode, the capability stores the full payload and gives the model a handle for a later `read_tool_result`
call. A store backed by the parent run's local filesystem works within that run, but a retried entry task run or another
worker cannot rely on those files being present. Use a shared workspace or overflow store when results need to
survive beyond the parent task run.

For large artifacts, return bounded JSON containing a key into object storage, a database, or another durable service that both tasks can reach. A later tool can then fetch the artifact from that shared store.

## Memory

`Memory` can read and write through Render task runs when its store is accessible to every worker. Use a shared
external backend, such as `PostgresMemoryStore`, for hosted runs. `InMemoryMemoryStore` and files on an individual worker
do not persist across task instances.

## Task options and tool opt-out

Use Render `Options` for the model, tool, event, and capability task definitions:

```python {names="defined"}
from render import Options, Retry, Workflows

from pydantic_ai.durable_exec import ToolsetCallToolId, ToolsetValidateToolArgumentsId
from pydantic_ai_harness import RenderWorkflows


def resolve_tool_options(operation_id, _tool, tool_name):
    if tool_name in {'delegate_task', 'read_tool_result', 'grep_tool_result', 'read_local_cache'}:
        return False
    if isinstance(operation_id, (ToolsetCallToolId, ToolsetValidateToolArgumentsId)):
        if operation_id.toolset_id == 'research_tools':
            return Options(timeout_seconds=300, plan='2c-4g')
    return None


app = Workflows()
workflows = RenderWorkflows(
    app,
    model_options=Options(
        retry=Retry(max_retries=3, wait_duration_ms=1_000),
        timeout_seconds=300,
        plan='flex',
    ),
    tool_options=Options(timeout_seconds=120, plan='2c-4g'),
    event_options=Options(timeout_seconds=60),
    capability_options=Options(timeout_seconds=120),
    resolve_tool_options=resolve_tool_options,
)
```

Each named toolset shares its call and validation task definitions. For the example above, create `research_tools = FunctionToolset(id='research_tools')`, add your research functions to it, and pass `toolsets=[research_tools]` when constructing the agent with `capabilities=[workflows]`. Import `FunctionToolset` from `pydantic_ai.toolsets`. The resolver selects that toolset's ID to give its tools different settings. Adding or reordering tools within the toolset does not change its task names.

At registration, the resolver receives `tool=None` and `tool_name=''` for the toolset default. It also receives each statically known function tool and its name. Return the same settings for the toolset and its tools; `None` uses `tool_options`. Different per-tool settings are rejected because Render fixes task options when registering each definition.

Returning `False` for a function tool runs it inside the calling task run instead of starting a chained task run, as
`metadata={'render_workflows': False}` on the tool does. The shared toolset definitions remain registered. `False` is
rejected for MCP and dynamic tools. The harness `FileSystem` write tools opt out this way, so their file-change
requests reach listeners in the parent task.

An async function tool with the engine-neutral [`durable=False`](../durable_execution/overview.md#running-a-tool-outside-the-durable-unit) also
runs inside the calling task run, whatever the resolver returns for it. Registration only sees `durable` set on
the tool itself, so for a tool opted out by a `prepare` function or `PrepareTools` instead, have the resolver
return `False` or the toolset's options.

## Tool arguments

Function tool arguments cross into the chained task run as JSON, and the task run validates them again with the tool's schema,
which reads each field's alias. Pydantic models and Pydantic dataclasses, and the values nested in them, cross
by alias. A `TypedDict` or standard-library dataclass outside one crosses by Python name, so the second
validation reads none of its aliased fields: a required one fails, and an optional one is left out or takes its
default. Let such a type validate by name as well; the same decorator works on a standard-library dataclass:

```python
from typing import Annotated

from pydantic import ConfigDict, Field, with_config
from typing_extensions import TypedDict


@with_config(ConfigDict(validate_by_name=True))
class Venue(TypedDict):
    room: Annotated[str, Field(alias='roomName')]
```

A field whose serialization alias is not a name it validates by crosses under a name the second validation
doesn't read, with the same result. That covers a `serialization_alias` alone, a `validation_alias` that differs
from it, an `alias_generator` that sets only serialization aliases, and any alias under `validate_by_alias=False`.
Keep `validate_by_alias` on, and add the serialization alias to the names the field validates by, next to the
ones it already has:

```python
from pydantic import AliasChoices, BaseModel, Field


class Room(BaseModel):
    room: str = Field(serialization_alias='roomOut', validation_alias=AliasChoices('room', 'roomOut'))
    floor: int = Field(validation_alias=AliasChoices('floorIn', 'floorOut'), serialization_alias='floorOut')
```

A `SecretStr`, `SecretBytes` or `Secret[T]` argument crosses with its value, at the top level or nested in a model, so
the tool gets the secret rather than the `'**********'` Pydantic writes for it in JSON mode. Render stores the value in
the task run's state in plaintext, as it already stores the model response that requested the call, for the [retention
period](#execution-limits). A secret that isn't in the model response, because a hook added it to the arguments or a
validator built it, say from a reference the model passed, is stored there too. Give the tool secrets your application
owns, such as API keys, from the worker's environment rather than as tool arguments or dependencies, which Render stores
as well, so the model never sees or chooses them. To keep a secret the model must pass out of task state, pass a value
that your tool decrypts. A call that an earlier Pydantic AI version scheduled recorded the mask as its input, so its
retries still get `'**********'`. Where a secret's place in the argument's JSON form can't be matched to its place in
the Python form, as for one inside a `Json` value, a set, or a list that a serializer of your own may reorder, the tool
gets the mask, and a warning says so: see [Secrets in tool
arguments](../durable_execution/overview.md#secrets-in-tool-arguments).

## Execution limits

- **JSON inputs and results:** Dependencies, messages, model settings, metadata, tool arguments, events, and
  results must be JSON serializable. `deps_type` defaults to the agent's dependency type. Pass resource IDs
  across the boundary and construct live clients inside workers.
- **Task size:** Render limits the total arguments of a task run to [4 MB](https://render.com/docs/workflows-limits#additional-limits),
  including the integration's metadata. An oversized call fails before submission. Store large documents
  externally and pass their IDs or URLs.
- **Task access:** Callers with Workflow API access can submit generated model and tool tasks directly,
  bypassing checks in the entry function. Treat those callers as trusted to use the worker's tools and credentials.
  Keep Render credentials on the server, authenticate application users, and submit validated inputs on their
  behalf. Caller-supplied dependencies and approval fields do not establish authorization.
- **Retention:** Render stores task state, including prompts, responses, tool arguments and results, and
  dependencies, for [30 days](https://render.com/docs/workflows-limits#task-state-retention). Read credentials
  from worker environment variables rather than passing them through task inputs or results.
- **Streaming and cancellation:** Model responses and events are buffered until the chained task run finishes;
  provider tokens do not stream live to the caller. Pydantic AI cancellation tokens are unsupported inside a
  workflow, so use Render's native task cancellation. Cancellation does not undo external tool side effects.
- **Execution attempts:** The Render SDK doesn't tell a running task which attempt it is, so the
  [`execution_attempt`][pydantic_ai.messages.ModelResponseOrigin.execution_attempt] on the
  [`origin`](../agent.md#replaced-responses) of a retried model request's events stays `1`.
- **Approvals and answers mid-run:** Waiting inside a run for an approval or an answer, through a
  [`HandleDeferredToolCalls`](../capabilities/handle-deferred-tool-calls.md#a-handler-that-takes-a-token) handler
  that takes a token or [`AskUser`](ask-user.md), isn't supported, and the run raises a
  [`UserError`][pydantic_ai.exceptions.UserError]. Render Workflows has no wait, signal or checkpoint a task could
  resume from, so a wait would hold the task in process, and a retried task would ask the question again. End the run
  with [`DeferredToolRequests`](../deferred-tools.md) output instead, and start a new run with the results.
- **Waits between checks:** Render Workflows has no durable timer, so the waits between checks of a background
  response or a [`BatchModelRequests`](../batch.md#durable-execution) batch are plain sleeps in the entry task: it has to stay up for as
  long as the batch takes, within its timeout, and a retried entry task submits a waiting request again in a new
  batch.

Retry behavior is described in [Configure retries and timeouts](#6-configure-retries-and-timeouts).

If a tool needs `ctx.model`, supply a model instance as the agent's default or register it through
`models={...}`. A chained task run resolves that instance in its own process, and calls through `ctx.model` run
inside that task. A model specified only by a string has no registered instance available through `ctx.model`.

## Starting runs

Render's synchronous and asynchronous clients create root-level task runs through its API. To start a run of the entry task on a
schedule, use a Render cron job.

## Telemetry

The capability emits no additional OpenTelemetry spans. Pydantic AI traces model and tool operations, while
Render records task runs, retries, logs, and metrics. Configure Pydantic AI instrumentation when each worker
loads the app to use `ctx.tracer` inside chained task runs. It is a no-op when tracing is disabled. The caller's
`trace_include_content` setting crosses into the task, and spans there record content only if the worker's
instrumentation allows it too. Parent span context is not propagated across Render task calls, so spans from
chained task runs can appear in separate traces.

## API reference

::: pydantic_ai_harness.render.RenderWorkflows
