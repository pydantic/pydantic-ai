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

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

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
  result is recorded. Make tools and event handlers idempotent; `ctx.run_id` and `ctx.tool_call_id`
  make good idempotency keys.
- **Orchestrator-side code runs on every replay.** Hooks, instruction functions, output validators and
  inline tools must be deterministic and do no network, file or thread I/O. Put I/O in tools or a
  capability's `@durable_operation` method.
- **Names are persisted.** Activity names come from the agent's `name`, toolset IDs and tool names.
  Don't rename them while orchestrations that use them are still running.
- **Token counts are activities.** With `count_tokens_before_request=True`, the token count before
  each model request runs as an activity.
- **Rejected responses reach the handler in an activity.** With an `event_stream_handler`, each
  `ModelResponseRejectedEvent` is delivered to it in an activity.
- **Drain running orchestrations before upgrading.** A release can change which operations run as
  activities, which breaks replay for orchestrations already in flight.
- **Replay cost grows with run length.** Each replay re-runs the agent up to its latest step, so
  orchestrator CPU grows with the square of the number of model and tool steps. Keep very long
  conversations in separate orchestrations.
- **Instrumented runs repeat spans.** Pydantic AI spans created in orchestrator code are emitted again
  on every replay, so one run shows its agent run and model request spans several times.
- **Activity errors change type.** An exception raised in a model request or tool reaches the
  orchestrator as `durabletask.task.TaskFailedError`. [`UserError`][pydantic_ai.exceptions.UserError] keeps its type.
- **Activities on a worker share one event loop.** A blocking call in an async tool or event handler
  stalls every other activity on that worker.

## Long-running agents

Like [Temporal's continuation callback](../durable_execution/temporal.md#continuing-as-new-for-long-running-agents),
`AzureDurableTaskDurability(continue_as_new=...)` accepts a sync or async function receiving
the run's [`RunContext`][pydantic_ai.tools.RunContext] just before each model request.
The preceding tool batch has settled. Returning normally defers continuation; the default,
`None`, disables the callback. Outside an orchestration, it is not called.

Unlike Temporal, this SDK exposes no server history-size/count suggestion. The callback
chooses a deterministic threshold using the run context, not wall time or external I/O.
It can first call a `@durable_operation`, for example to offload history.
Raise [`ContinueAsNew`][pydantic_ai_harness.azure_durable_task.ContinueAsNew] with
application-owned JSON input to unwind the async run. The **user orchestrator** catches it,
calls native `ctx.continue_as_new`, then returns. The SDK method itself records an action
and returns normally, so do not call it directly inside the async callback.

```python {test="skip"}
# generations.py
from collections.abc import Generator

from durabletask import task
from durabletask.client import TaskHubGrpcClient
from durabletask.worker import TaskHubGrpcWorker
from pydantic import BaseModel, Field, JsonValue

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelMessage
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_harness.azure_durable_task import (
    AzureDurableTaskDurability,
    ContinueAsNew,
    run_durable,
)


class GenerationInput(BaseModel):
    prompt: str | None = None
    messages: list[ModelMessage] | None = None
    usage: RunUsage = Field(default_factory=RunUsage)
    usage_limits: UsageLimits | None = Field(default_factory=UsageLimits)
    conversation_id: str | None = None
    run_id: str | None = None
    generation: int = Field(default=0, ge=0)


def continue_as_new(ctx: RunContext[None]) -> None:
    if ctx.run_step <= 2:
        return
    assert ctx.metadata is not None
    generation = ctx.metadata['generation']
    assert isinstance(generation, int)
    raise ContinueAsNew(
        GenerationInput(
            messages=ctx.messages,
            usage=ctx.usage,
            usage_limits=ctx.usage_limits,
            conversation_id=ctx.conversation_id,
            run_id=f'{ctx.run_id}:next',
            generation=generation + 1,
        ).model_dump(mode='json')
    )


agent = Agent(
    '{{ openai:medium }}',
    name='investigator',
    capabilities=[AzureDurableTaskDurability(continue_as_new=continue_as_new)],
)


def investigation(
    ctx: task.OrchestrationContext, payload: object
) -> Generator[task.Task[object], object, JsonValue]:
    wire = GenerationInput.model_validate(payload)
    try:
        result = yield from run_durable(
            ctx,
            lambda: agent.run(
                wire.prompt,
                message_history=wire.messages,
                usage=wire.usage,
                usage_limits=wire.usage_limits,
                conversation_id=wire.conversation_id,
                run_id=wire.run_id or f'{ctx.instance_id}:generation:0',
                metadata={'generation': wire.generation},
            ),
        )
    except ContinueAsNew as continuation:
        ctx.continue_as_new(continuation.input, save_events=False)
        return None
    return {
        'output': result.output,
        'requests': result.usage.requests,
        'generation': wire.generation,
    }


def main() -> None:
    worker = TaskHubGrpcWorker(
        host_address='localhost:8080', metadata=[('taskhub', 'default')], secure_channel=False
    )
    worker.add_orchestrator(investigation)
    durability = AzureDurableTaskDurability.from_agent(agent)
    assert durability is not None
    with durability.register(worker):
        worker.start()
        try:
            with TaskHubGrpcClient(
                host_address='localhost:8080', metadata=[('taskhub', 'default')], secure_channel=False
            ) as client:
                instance_id = client.schedule_new_orchestration(
                    investigation, input=GenerationInput(prompt='Investigate the incident.').model_dump(mode='json')
                )
                completed = client.wait_for_orchestration_completion(instance_id)
                assert completed is not None
                completed.raise_if_failed()
                print(completed.get_output())
        finally:
            worker.stop()


if __name__ == '__main__':
    main()
```

The example continues after two responses per generation, an application threshold.
Carry messages, cumulative usage and `UsageLimits` in application input so the default
`request_limit=50`, or your chosen budget, bounds the logical run. Resume without a new prompt,
with a fresh deterministic `run_id` and the same `conversation_id`.

Continuation is **not compaction or storage**: messages must still fit SDK payload limits.
Dependencies, schema evolution and pending review state are application-owned; timeouts and
hook/toolset-local state are not checkpointed. `save_events=True` retains buffered, undelivered
events. Scope approval events to their reviewed pause so old events cannot authorize a later one.

## SDK-native versioning

Use SDK `worker.use_versioning(VersioningOptions(...))`, client `version=...` and `ctx.version`.
Scheduler versions are numeric `Major[.Minor[.Patch]]`, such as `'1.0'` or `'2.0.1'`, not `'v1'`.
The capability does not stamp an instance version or configure worker admission.

For drain-in-place, use `CURRENT_OR_OLDER` and route your orchestrator's `ctx.version` to the
matching old or new agent. With those agents and your SDK worker already configured, stack
their registration contexts:

```python {test="skip"}
from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability

old_durability = AzureDurableTaskDurability.from_agent(old_agent)
new_durability = AzureDurableTaskDurability.from_agent(new_agent)
assert old_durability is not None and new_durability is not None
with old_durability.register(worker), new_durability.register(worker):
    worker.start()
    try:
        input('Press Enter after stopping traffic and draining the worker.\n')
    finally:
        worker.stop()
```

Keep old agent/model/toolset identities and activity names unchanged, and give new implementations
distinct names; the SDK rejects duplicates. Schedule new runs with `version='2.0'` and remove old
code only after draining. For blue/green, use separate fleets with `STRICT` matching and `REJECT`.
`REJECT` leaves mismatched work for an eligible worker; `FAIL` fails it.

Replay depends on activity names and order, including orchestrator-side branches, hooks and inline
tools. Changing a model/prompt inside an activity does not rerun recorded work, but can change future
control flow. Retain old implementations when those changes would break replay.

### Explicit migration of a paused run

After an authenticated migration event bound to the paused run, validate the target version,
migrate application state, call `ctx.continue_as_new(new_input, new_version='2.0', save_events=False)`
and return. Carry pending `DeferredToolRequests` with messages, usage and conversation identity;
advance the pause identity and require fresh decisions before resuming with `deferred_tool_results`.
Migration is not approval; preserve case-sensitive call IDs and discard decisions from old pauses.

Verify service support and check `ctx.version` after restart: emulator `v0.0.9` accepts `new_version`
but keeps the old version. The newer digest
`sha256:361323065a608d605f9d3ae56b854eb11f1c47fcc16845a37f948f03ca9c5fac` applied it.
The release-pinned live tier proves draining, not migration. Do not replace native version routing
with an input field.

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

Approvals belong to your orchestrator. Include [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests]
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

When `model_options` allows retries (`max_number_of_attempts > 1`) and a model error includes a
`retry_after` delay (such as from a provider's `Retry-After` header), the orchestration waits on a
durable timer for that duration instead of using the policy's backoff. The wait is capped at
`max_retry_interval` (or, if unset, the greater of the policy's backoff for that attempt and one
minute). Once the policy allows no more attempts (by count or `retry_timeout`), the orchestration
raises `TaskFailedError` with the model error's type, message, and cause. Because the activity
completes with the wait, orchestration history shows a completed activity (and a timer for waited
retries) rather than a failed attempt, and the final `TaskFailedError` does not include properties
from a worker's `exception_properties_provider`. Set `model_settings={'max_retries': 0}` on the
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

## Configuration

In addition to the retry and inline-tool options in [Retries and inline tools](#retries-and-inline-tools),
`AzureDurableTaskDurability` accepts:

| Parameter | Description |
|---|---|
| `name` | Stable prefix for generated activity names. Defaults to the agent's `name`. |
| `models` | Extra models keyed by model ID for `agent.run(model=...)`. |
| `event_stream_handler` | Handler for agent stream events, run as activities. |

## API reference

::: pydantic_ai_harness.azure_durable_task.AzureDurableTaskDurability

::: pydantic_ai_harness.azure_durable_task.run_durable
