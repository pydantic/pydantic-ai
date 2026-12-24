---
title: Azure Durable Task
description: "Make a Pydantic AI agent durable with Azure Durable Task Scheduler: model requests and tool calls run as activities, so an orchestration resumes after a worker restart."
---

# Azure Durable Task

`AzureDurableTaskDurability` lets agents survive worker restarts with
[Durable Task](https://github.com/microsoft/durabletask-python) and Azure Durable Task Scheduler.
You write the orchestrator; model requests, tool calls and durable capability operations run as
activities, and completed results come from orchestration history when the orchestrator replays.
Outside an orchestration, the agent runs normally. Streamed model responses are buffered inside
the activity, not streamed to the client. Azure Durable Functions also uses Durable Task, but this
capability does not register orchestrators or activities with Azure Functions.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/azure_durable_task/)

```mermaid
flowchart TB
    accTitle: Azure Durable Task: replay completed activities after a worker restart
    accDescr: In the initial orchestration run, a model request and tool call run as activities whose results are stored in Azure Durable Task Scheduler orchestration history, and the worker restarts during the next model request before its result is recorded. The scheduler replays the orchestrator: AzureDurableTaskDurability returns completed activity results from history without re-running them, then schedules the next model request as an activity.
    subgraph run1["Orchestration, initial run"]
        done["model request, tool call<br/>run as activities"]
        restart["next model request<br/>worker restarts before<br/>result is recorded"]:::blocked
    end
    history[("Azure Durable Task Scheduler<br/>orchestration history")]:::external
    subgraph replay["Orchestrator replay"]
        dur["AzureDurableTaskDurability()<br/>replays completed activities<br/>and schedules new ones"]:::capability
        live["next model request<br/>runs as an activity"]
    end
    done -.-x restart
    done -->|"activity results"| history
    restart -.->|"scheduler replays<br/>orchestrator"| dur
    history -->|"completed results,<br/>not re-run"| dur
    dur --> live
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Installation

```bash
pip/uv-add "pydantic-ai-harness[azure-durable-task]" "pydantic-ai-slim[openai]"
```

## Run locally

Start the [Durable Task Scheduler emulator](https://learn.microsoft.com/en-us/azure/durable-task/sdks/quickstart-portable-durable-task-sdks):

```bash
docker run --rm --name dts-emulator -p 127.0.0.1:8080:8080 -p 127.0.0.1:8082:8082 mcr.microsoft.com/dts/dts-emulator:v0.0.9
```

The emulator uses task hub `default`; its dashboard is at `http://localhost:8082`.
With the emulator running and `OPENAI_API_KEY` set:

```python {test="skip - requires a running Durable Task Scheduler emulator"}
from collections.abc import Generator

from durabletask import task
from durabletask.client import TaskHubGrpcClient
from durabletask.worker import TaskHubGrpcWorker

from pydantic_ai import Agent
from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability, run_durable

agent = Agent('{{ openai:medium }}', name='support', capabilities=[AzureDurableTaskDurability()])


def support(ctx: task.OrchestrationContext, prompt: str) -> Generator[task.Task[object], object, str]:
    result = yield from run_durable(ctx, lambda: agent.run(prompt))
    return result.output


worker = TaskHubGrpcWorker(
    host_address='localhost:8080', metadata=[('taskhub', 'default')], secure_channel=False
)
worker.add_orchestrator(support)
durability = AzureDurableTaskDurability.from_agent(agent)
assert durability is not None
with durability.register(worker), worker, TaskHubGrpcClient(
    host_address='localhost:8080', metadata=[('taskhub', 'default')], secure_channel=False
) as client:
    worker.start()
    instance_id = client.schedule_new_orchestration(support, input='Explain durable execution.')
    state = client.wait_for_orchestration_completion(instance_id, timeout=60)
    assert state is not None
    state.raise_if_failed()
    print(state.get_output())
```

Call `yield from run_durable(ctx, lambda: agent.run(...))` wherever the agent belongs in your orchestrator.
`Agent` binds a copy of its capabilities, so get the bound one with `from_agent`. Enter its
`register(worker)` before starting the worker and leave it after the worker stops; it registers
the agent's activities and runs them. Register orchestrators and use clients with the SDK as usual.
Clients can run in other processes and don't need the agent.

The orchestrator returns JSON-compatible output. For a Pydantic output model, return
`result.output.model_dump(mode='json')`.

## Deploy to Azure Durable Task Scheduler

Swap the emulator worker and client for the Azure-managed ones; the orchestrator and `register(worker)` stay the same.
The `azure-durable-task` extra installs them and `azure-identity`:

```python {test="skip - requires Azure credentials and a deployed scheduler"}
from azure.identity import DefaultAzureCredential
from durabletask.azuremanaged.client import DurableTaskSchedulerClient
from durabletask.azuremanaged.worker import DurableTaskSchedulerWorker

credential = DefaultAzureCredential()
endpoint = '<scheduler>.<region>.durabletask.io'
worker = DurableTaskSchedulerWorker(host_address=endpoint, taskhub='<hub>', token_credential=credential)
client = DurableTaskSchedulerClient(host_address=endpoint, taskhub='<hub>', token_credential=credential)
```

Grant the worker's identity the
[Durable Task Data Contributor](https://learn.microsoft.com/en-us/azure/durable-task/scheduler/durable-task-scheduler-dashboard#assign-dashboard-access-roles-azure)
role on the scheduler or task hub. Use the same `taskhub` on workers and clients, and a separate hub per environment.

## Replay and side effects

Every time an activity finishes, the SDK runs your orchestrator again from the start and replays
completed results from history. This shapes how you write agents for it:

- **Activities run at least once.** A worker can fail after a tool's side effect but before its
  result is recorded. Make tools and event handlers idempotent. For a tool, build the
  idempotency key from `ctx.run_id`, `ctx.run_step` and `ctx.tool_call_id`: some providers reuse
  tool call IDs across responses, so the tool call ID isn't unique on its own.
- **Orchestrator-side code runs on every replay.** Hooks, instruction functions, output validators and
  inline tools must be deterministic and do no network, file or thread I/O. Put I/O in tools or a
  capability's `@durable_operation` method.
- **Code Mode runs each turn as an activity.** Nothing would stop a snippet that computes forever in
  orchestrator code, so `CodeMode` needs a remote `monty_sandbox` and refuses configurations whose
  turns can't run as activities; see [Code Mode's Azure Durable Task
  section](code-mode.md#azure-durable-task-durability). `DynamicWorkflow` isn't supported
  ([#14974](https://github.com/pydantic/pydantic-ai/issues/14974)).
- **Names are persisted.** Activity names come from the agent's `name`, toolset IDs and tool names.
  Don't rename them while orchestrations that use them are still running.
- **Token counts are activities.** With `count_tokens_before_request=True`, the token count before
  each model request runs as an activity.
- **Rejected responses reach the handler in an activity.** With an `event_stream_handler`, each
  `ModelResponseRejectedEvent` is delivered to it in an activity.
- **A retried model activity doesn't report its attempt.** The SDK doesn't tell a running activity which attempt it is,
  so the [`execution_attempt`][pydantic_ai.messages.ModelResponseOrigin.execution_attempt] on the
  [`origin`](../agent.md#replaced-responses) of its events stays `1`.
- **Drain running orchestrations before upgrading.** A release can change which operations run as
  activities, which breaks replay for orchestrations already in flight.
  For example, with [`ModelFallback`](../capabilities/model-fallback.md) and a response handler in `fallback_on`, a
  streamed response the handlers reject now makes another attempt instead of being accepted, which adds
  activities to the run.
- **Replay cost grows with run length.** Each replay re-runs the agent up to its latest step, so
  orchestrator CPU grows with the square of the number of model and tool steps. Keep very long
  conversations in separate orchestrations.
- **Instrumented runs repeat spans.** Pydantic AI spans created in orchestrator code are emitted again
  on every replay, so one run shows its agent run and model request spans several times.
- **Activity errors change type.** An exception raised in a model request or tool reaches the
  orchestrator as `durabletask.task.TaskFailedError`. [`UserError`][pydantic_ai.exceptions.UserError] and a model
  request's model errors keep their type.
- **A failed activity delivers what its tool enqueued and emitted.** A tool or durable operation that
  called `ctx.enqueue()` or `ctx.emit()` before it raised delivers them, as outside durable execution,
  when the run recovers from the error, such as with an `on_tool_execute_error` hook: the activity's
  failure details keep them in an exception property, so a replay delivers them again. For this,
  `register(worker)` installs its own `exception_properties_provider` on the worker, which keeps the
  properties of the one you configured. The `TaskFailedError` keeps its type, and the property is taken
  off it, so an orchestration that fails with it doesn't pass it on. An error the run decides on by its
  type, such as a model error or one a retry can't fix, fails its activity without them, and so do side
  effects that encode to more than 32 KiB of JSON, and so does a worker with its own `data_converter`,
  which exception properties don't go through. History export and the Durable Task Scheduler
  dashboard show exception properties, so anyone who can read an orchestration's history there can read
  what its failed activities enqueued and emitted.
- **Activities on a worker share one event loop.** A blocking call in an async tool or event handler
  stalls every other activity on that worker.
- **In-flight work restarts each dispatch.** Work started with `ctx.in_flight` in orchestrator code
  is started again by each replay and stopped at the end of each dispatch, so a `finally` in it runs
  once per dispatch. See [Work that outlives a step](../capabilities/custom.md#in-flight-work).

## Dependencies

Dependencies must be JSON-serializable: dataclasses, Pydantic models and JSON values. Activities rebuild
them from the agent's `deps_type`. Create clients and connections inside the tool or `@durable_operation`
that uses them.

```python
from collections.abc import Generator
from dataclasses import dataclass

from durabletask import task

from pydantic_ai import Agent, RunContext
from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability, run_durable


@dataclass
class Dependencies:
    tenant: str


agent = Agent(
    '{{ openai:medium }}',
    name='tenant_support',
    deps_type=Dependencies,
    capabilities=[AzureDurableTaskDurability()],
)


@agent.tool
def tenant(ctx: RunContext[Dependencies]) -> str:
    return ctx.deps.tenant


def support(
    ctx: task.OrchestrationContext, payload: dict[str, str]
) -> Generator[task.Task[object], object, str]:
    result = yield from run_durable(
        ctx, lambda: agent.run(payload['prompt'], deps=Dependencies(tenant=payload['tenant']))
    )
    return result.output
```

Inside activities, live run fields such as `ctx.messages` and `ctx.prompt` are unavailable and raise
`UserError`. An event a tool emits reaches the run's event stream when its activity completes, except one
dispatched immediately, which raises `UserError`.

## Tool arguments

Function tool arguments are serialized to JSON when crossing into an activity, then validated again
against the tool's schema (which validates by alias). If a field serializes under a key that
validation does not accept, a required field fails validation and an optional field is dropped or
takes its default.

Two cases need explicit configuration:

**Aliased `TypedDict` or standard-library dataclass** (outside a Pydantic model or dataclass):
these serialize by Python attribute name, while the activity validates by alias. Enable
`validate_by_name=True` on the type (the same decorator works on standard-library dataclasses):

```python
from typing import Annotated

from pydantic import ConfigDict, Field, with_config
from typing_extensions import TypedDict


@with_config(ConfigDict(validate_by_name=True))
class Venue(TypedDict):
    room: Annotated[str, Field(alias='roomName')]
```

**Asymmetric serialization aliases**: a field with `serialization_alias`, a differing
`validation_alias`, a serialization-only `alias_generator`, or `validate_by_alias=False`
serializes under a key validation ignores. Keep `validate_by_alias` enabled and add the
serialization alias to `validation_alias` with `AliasChoices`, alongside the names the field
already validates by:

```python
from pydantic import AliasChoices, BaseModel, Field


class Room(BaseModel):
    room: str = Field(serialization_alias='roomOut', validation_alias=AliasChoices('room', 'roomOut'))
    floor: int = Field(validation_alias=AliasChoices('floorIn', 'floorOut'), serialization_alias='floorOut')
```

A `SecretStr`, `SecretBytes` or `Secret[T]` argument crosses with its value, at the top level or nested in a model, so
the tool gets the secret rather than the `'**********'` Pydantic writes for it in JSON mode. The value is stored in the
orchestration history in plaintext, as the model response that requested the call already is. A secret that isn't in the
model response, because a hook added it to the arguments or a validator built it, say from a reference the model passed,
is stored there too. Give the tool secrets your application owns, such as API keys, from the worker's environment rather
than as tool arguments or [dependencies](#dependencies), which are stored in history as well, so the model never sees or
chooses them. To keep a secret the model must pass out of history, pass a value that your tool decrypts. A call that an
earlier Pydantic AI version scheduled recorded the mask as its input, so its retries still get `'**********'`. Where a
secret's place in the argument's JSON form can't be matched to its place in the Python form, as for one inside a `Json`
value, a set, or a list that a serializer of your own may reorder, the tool gets the mask, and a warning says so: see
[Secrets in tool arguments](../durable_execution/overview.md#secrets-in-tool-arguments).

## Approvals and deferred calls

Approvals can belong to your orchestrator, as here, or to a wait inside the run (see [Waiting for approvals and answers](#waiting-for-approvals-and-answers)). Include [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests]
in the output type, wait for an external event, then resume with the message history, usage and
[`DeferredToolResults`][pydantic_ai.tools.DeferredToolResults]. No activity runs while the orchestration waits.

```python {title="azure_durable_task_approval.py"}
from collections.abc import Generator

from durabletask.client import TaskHubGrpcClient
from durabletask.task import OrchestrationContext, Task
from pydantic import TypeAdapter

from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, UserError
from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability, run_durable

agent = Agent(
    '{{ openai:medium }}',
    name='review',
    output_type=[str, DeferredToolRequests],
    capabilities=[AzureDurableTaskDurability()],
)


@agent.tool_plain(requires_approval=True)
def approve_payment(amount: int) -> str:
    return f'Paid {amount}'


def review(ctx: OrchestrationContext, prompt: str) -> Generator[Task[object], object, str]:
    result = yield from run_durable(ctx, lambda: agent.run(prompt))
    while isinstance(result.output, DeferredToolRequests):
        requests = result.output
        event_name = f'review:{ctx.new_uuid()}'
        ctx.set_custom_status({
            'event': event_name,
            'requests': TypeAdapter(DeferredToolRequests).dump_python(requests, mode='json'),
        })
        payload = yield ctx.wait_for_external_event(event_name)
        approvals = TypeAdapter(dict[str, bool]).validate_python(payload, strict=True)
        if set(approvals) != {call.tool_call_id for call in requests.approvals}:
            raise UserError('Decisions must match the reviewed tool-call IDs exactly.')
        result = yield from run_durable(
            ctx,
            lambda: agent.run(
                message_history=result.all_messages(),
                deferred_tool_results=DeferredToolResults(approvals=dict(approvals)),
                usage=result.usage,
                conversation_id=result.conversation_id,
            ),
        )
    ctx.set_custom_status(None)
    return result.output


def submit_review(client: TaskHubGrpcClient, instance_id: str, event: str, decisions: dict[str, bool]) -> None:
    """Send the decisions for the review the reviewer saw, if it is still pending."""
    state = client.get_orchestration_state(instance_id)
    pending = state.get_custom_status() if state is not None else None
    if not isinstance(pending, dict) or pending.get('event') != event:
        raise UserError('This review is no longer pending.')
    client.raise_orchestration_event(instance_id, event, data=decisions)
```

The orchestrator publishes the pending `requests` and a fresh `event` name in its custom status.
Show the requests to the reviewer, then call `submit_review` with the `event` they saw and a decision
for every approval: `True` to approve, `False` to deny. A new event name per pause means a late
decision can't answer a later review. Durable Task matches event names case-insensitively, so keep
tool-call IDs in the payload, as the example does, not in event names.

For argument overrides, denial messages and externally executed calls, see
[Deferred Tools](../deferred-tools.md#human-in-the-loop-tool-approval) and
[external tool execution](../deferred-tools.md#external-tool-execution).

## Waiting for approvals and answers

A [`HandleDeferredToolCalls`](../capabilities/handle-deferred-tool-calls.md#a-handler-that-takes-a-token)
handler that takes a resume token, and [`AskUser`](ask-user.md), can get an answer on a deferred tool call
without ending the run, through
[`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event]. Inside an orchestration, the wait
is an SDK external event, so the history records it and a person can take days to answer.

- **The token names the orchestration**: it's `<instance ID>:<event key>`, where the event key is a UUID the
  orchestration draws for each wait, so a token for an earlier wait never resolves a later one.
- **The handler runs as the capability's own activity**, which the history records, so a replay doesn't call it
  again, and an answer it returns in place is used without waiting. It has to be a durable operation: `AskUser`
  with its default `id`, or a `HandleDeferredToolCalls` given an `id`. Without one the wait raises a `UserError`,
  because orchestrator code can't do I/O. A crash before the activity completes runs it again: keep it quick and
  idempotent, for example by keying the message it sends on the token.
- **The answer is an external event**: `resolve_external_event(client, token, payload)` from
  `pydantic_ai_harness.azure_durable_task` raises it on the orchestration with an `AsyncTaskHubGrpcClient`, and
  `fail_external_event(client, token, reason)` ends the wait without an answer. Durable Task buffers an event
  raised before the orchestration waits for it, so it doesn't matter whether the handler or the person answers
  first. An event that `resolve_external_event` didn't raise ends the wait with an
  [`ExternalEventError`][pydantic_ai.external_events.ExternalEventError] instead of an answer.
- **A `timeout` is a durable timer**: when it fires, the wait raises `ExternalEventError`, and
  `HandleDeferredToolCalls` denies the pending calls. Without a `timeout`, the orchestration waits until the event
  arrives.

```python {test="skip - needs a running Durable Task Scheduler and a client for its task hub" title="azure_durable_task_wait.py"}
from durabletask.client import AsyncTaskHubGrpcClient

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults
from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability, resolve_external_event


async def ask_reviewer(ctx: RunContext, requests: DeferredToolRequests, token: str) -> None:
    ...  # Send `token` to the reviewer, for example in a message. Return `None` to wait for it.


agent = Agent(
    '{{ openai:medium }}',
    name='review',
    capabilities=[AzureDurableTaskDurability(), HandleDeferredToolCalls(ask_reviewer, id='review')],
)


async def approve(client: AsyncTaskHubGrpcClient, token: str, tool_call_id: str) -> None:
    await resolve_external_event(client, token, DeferredToolResults(approvals={tool_call_id: True}))
```

The event key is in the orchestration's history and isn't a secret: anyone who can raise events on the
orchestration can resolve the wait without going through your approval endpoint, so authorize the caller of
`resolve_external_event` yourself. Durable Task matches event names case-insensitively, and the waiter's events
share a prefix, so keep your own orchestrator's event names clear of it.

Waiting in your own orchestrator, as [Approvals and deferred calls](#approvals-and-deferred-calls) shows, works as
before.

## Retries and inline tools

Pass native `durabletask.task.RetryPolicy` values to set activity retries per role:

```python
from datetime import timedelta

from durabletask.task import RetryPolicy

from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability

durability = AzureDurableTaskDurability(
    model_options=RetryPolicy(first_retry_interval=timedelta(seconds=1), max_number_of_attempts=3),
    tool_options=RetryPolicy(first_retry_interval=timedelta(seconds=1), max_number_of_attempts=2),
)
```

`event_options` and `capability_options` cover event handler activities and other capabilities'
`@durable_operation` methods. [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] and deferred calls
are agent control flow, not activity failures. Serialization failures and errors a retry can't fix
([`NON_RETRYABLE_ERRORS`][pydantic_ai.durable_exec.NON_RETRYABLE_ERRORS], such as `UserError` or
`UsageLimitExceeded`) are not retried: a `RetryPolicy` retries every activity failure, so the
activity completes with the error instead, and the orchestration raises it again: its class, or the
listed class it subclasses, with its message. A `FallbackExceptionGroup` whose every error is one of
these, an `UnsupportedSettingWarning` raised for a `fallback_on` that names it, a
`PydanticUserError` or a `WorkspaceOutputLimitError` comes back as a `UserError` that names it, and
other attributes of the error are dropped.

A model activity's model error, such as a `ModelHTTPError`, reaches the orchestration as itself, with its fields, so
[`ModelFallback`](../capabilities/model-fallback.md) and `on_model_request_error` hooks see it. A request the provider
rejected ([`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError], such as a 400) isn't
retried. Any other model error fails the activity, which `model_options` retries, and the orchestration raises the
model error from the final `TaskFailedError`.

When `model_options` allows retries (`max_number_of_attempts > 1`) and a model error includes a
`retry_after` delay (such as from a provider's `Retry-After` header), the orchestration waits on a
durable timer for that duration instead of using the policy's backoff. The wait is capped at
`max_retry_interval` (or, if unset, the greater of the policy's backoff for that attempt and one
minute). Once the policy allows no more attempts (by count or `retry_timeout`), the orchestration
raises the model error. Because the activity completes with the wait, orchestration history shows a
completed activity (and a timer for waited retries) rather than a failed attempt. Set `model_settings={'max_retries': 0}` on the
agent so the provider SDK does not also retry inside the activity.

`resolve_tool_options(operation_id, tool, tool_name)` sets a policy per tool: return a `RetryPolicy`,
`None` to keep `tool_options`, or `False` to run a function tool inline in the orchestrator. A function
tool can also opt out with `metadata={'azure_durable_task': False}`. Inline tools must be deterministic
and do no I/O outside `ctx.workspace`, whose calls still run as activities. The harness `FileSystem`
write tools opt out this way, so their file-change requests reach listeners in the orchestrator. MCP
and dynamic tools always run as activities.
Async function tools can also opt out with the engine-neutral [`durable=False`](../durable_execution/overview.md#running-a-tool-outside-the-durable-unit),
which works on every engine and wins over `resolve_tool_options`; an `'azure_durable_task'` key on
the same tool wins over it.

A [`DynamicToolset`][pydantic_ai.toolsets.DynamicToolset]'s factory is re-resolved in each activity
that lists or calls its tools, with that activity's run context. If the tool it returns for a call
has a different argument schema or [`kind`][pydantic_ai.tools.ToolDefinition.kind] than the one it
listed, such as one that needs approval when the listed one didn't, the call raises a
[`UserError`][pydantic_ai.exceptions.UserError] instead of running the tool. What a `prepare_tools`
or other wrapper changes in the listed tool doesn't count.

## Configuration

In addition to the retry and inline-tool options in [Retries and inline tools](#retries-and-inline-tools),
`AzureDurableTaskDurability` accepts:

| Parameter | Description |
|---|---|
| `name` | Stable prefix for generated activity names. Defaults to the agent's `name`. |
| `models` | Extra models keyed by model ID for `agent.run(model=...)`. |
| `event_stream_handler` | Handler for agent stream events, run as activities. |

## Telemetry

`AzureDurableTaskDurability` emits no spans of its own. Pydantic AI spans created in orchestrator code are emitted again on every replay, so one instrumented run shows its agent run and model request spans several times (see [Replay and side effects](#replay-and-side-effects)); the spans of work done in activities are not repeated.

## API reference

::: pydantic_ai_harness.azure_durable_task.AzureDurableTaskDurability

::: pydantic_ai_harness.azure_durable_task.run_durable

::: pydantic_ai_harness.azure_durable_task.resolve_external_event

::: pydantic_ai_harness.azure_durable_task.fail_external_event
