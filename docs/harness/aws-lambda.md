---
title: AWS Lambda Durability
description: "Make a Pydantic AI agent durable on AWS Lambda durable functions: checkpoint model requests and tool calls so retried or timed-out invocations resume."
---

# AWS Lambda Durability

`AWSLambdaDurability` makes an agent resumable on [AWS Lambda durable
functions](https://docs.aws.amazon.com/lambda/latest/dg/durable-functions.html). Every model
request, function tool call, MCP call, and dynamic-toolset resolution is checkpointed as a durable
step, so an invocation that times out, fails, or is retried continues from the last completed step
instead of repeating the work already paid for.

Lambda keeps a log of durable operations. When an execution resumes, the handler runs again from
the top and completed steps return their stored results rather than executing. Without
checkpointing, a resumed run would repeat every model request and tool call.

```mermaid
flowchart TB
    accTitle: AWS Lambda Durability: resume an agent run from its last completed step
    accDescr: In Invocation 1, a model request and a get_weather call each complete and are recorded as durable steps in the Lambda checkpoint log. The next model request times out before its step is recorded, and Lambda resumes the execution in Invocation 2. AWSLambdaDurability returns the replayed steps from the checkpoint log with no model or tool call, then the next model request runs live and is recorded.
    subgraph inv1["Invocation 1"]
        done["model request, get_weather<br/>each completes"]
        timeout["next model request<br/>invocation times out before<br/>the step is recorded"]:::blocked
    end
    log[("Lambda<br/>checkpoint log")]:::external
    subgraph inv2["Invocation 2"]
        replay["AWSLambdaDurability()<br/>returns stored results,<br/>no model or tool call"]:::capability
        live["next model request<br/>runs live and is recorded"]
    end
    done -.-x timeout
    done -->|"recorded as durable steps"| log
    timeout -.->|"Lambda resumes<br/>the execution"| replay
    log -->|"replayed steps"| replay
    replay --> live
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Installation

```bash
pip/uv-add "pydantic-ai-harness[aws-lambda]"
```

The quick start below uses a Bedrock provider model, which needs the Bedrock SDK from
`pydantic-ai-slim[bedrock]`:

```bash
pip/uv-add "pydantic-ai-harness[aws-lambda]" "pydantic-ai-slim[bedrock]"
```

## Quick start

Attach the capability when you build the agent, then adapt an async handler body with
`durable_agent_handler`:

```python {title="handler.py" lint="skip"}
from typing import Any

from aws_durable_execution_sdk_python import DurableContext, durable_execution
from pydantic_ai import Agent

from pydantic_ai_harness.aws_lambda import AWSLambdaDurability, durable_agent_handler

agent = Agent(
    '{{ bedrock:medium }}',
    name='support',
    capabilities=[AWSLambdaDurability()],
)


@agent.tool_plain
def get_weather(city: str) -> str:
    return f'It is sunny in {city}.'


@durable_execution
@durable_agent_handler
async def handler(event: dict[str, Any], context: DurableContext) -> str:
    result = await agent.run(str(event['prompt']))
    return result.output
```

Attach the capability at construction rather than per run, so the toolset wrapping and the
deployed step shape stay the same across invocations.

Deploy with a durable configuration and invoke a published version, since in-flight executions are
pinned to the version that started them:

```bash
aws lambda create-function \
  --function-name support-agent \
  --runtime python3.13 \
  --handler handler.handler \
  --role <ROLE_ARN> \
  --zip-file fileb://support-agent.zip \
  --timeout 300 --memory-size 1024 \
  --durable-config '{"ExecutionTimeout":3600,"RetentionPeriodInDays":7}'

aws lambda publish-version --function-name support-agent
```

!!! warning "A run is durable only inside the durable handler bridge"
    Attaching `AWSLambdaDurability` does not by itself make a run durable. Only a run entered through
    `durable_agent_handler` or `run_durable` is checkpointed. Calling `agent.run_sync(...)`, or
    awaiting the agent from your own `asyncio.run(...)`, produces a fully working but
    **non-durable** run, with no warning.

## Requirements

The agent needs a `name` (or `AWSLambdaDurability(name=...)`), and every leaf toolset needs a unique
`id`. Both are part of every step name, so both are checked when the agent is constructed: an agent
without a name raises a `UserError` from `Agent(...)`, as does a toolset that has no `id` or shares
one with another toolset. Tools registered directly on the agent live in a toolset whose id renders
as `<agent>`, so `@agent.tool_plain def get_weather` is checkpointed as
`{name}__function_toolset__<agent>.call_tool:get_weather`.

## How the sync handler and the async agent connect

Lambda's durable API is synchronous: `context.step(...)` blocks, and every step has to be created
on the thread Lambda invoked. An agent run is async. `durable_agent_handler` uses `run_durable` to
bridge the two: it hosts the async handler body on a background event loop and services its steps
on the Lambda handler thread, so all steps are created in one continuous sequence. A step body
hands its work back to the agent loop and blocks until it finishes, which keeps the loop free while
the handler thread waits.

The async body can await several agent runs and do async work between them, and all of those
sections share the same bridge and step sequence. Await the runs one after another, not
concurrently with `asyncio.gather` or tasks: a resumed execution matches checkpoints by the order
steps are reached, so concurrent runs that reach their steps in a different order on replay are
served each other's recorded results. A synchronous handler must call `run_durable` separately for
each async section, and concurrent calls are rejected.

Rules for the handler:

- `@durable_execution` must be the outermost decorator because its wrapper is what Lambda invokes.
  Reversing the order raises a `UserError` when the handler is defined.
- `run_durable` blocks the calling thread, so it cannot be called from inside a running event loop.
  Call it directly from a synchronous handler. It remains available when the bridge needs to be
  entered somewhere other than the top of a handler.
- Durable steps cannot nest. A tool that starts another durable agent run is rejected with an
  explanatory error rather than deadlocking.

The loop is reused across invocations of a warm execution environment, so loop-bound resources such
as a provider's cached HTTP client stay valid between them. A run abandoned by a suspension or an
error is cancelled before the handler returns, and `run_durable` waits `cancel_timeout` seconds (5
by default) for it to unwind. Raise `cancel_timeout` if cleanup is slow.

If cleanup outlasts `cancel_timeout`, the next invocation gets a fresh loop so loop-bound resources
stay isolated, while the abandoned cleanup stays on a retired loop for its grace period. Any cleanup
still running when the grace period ends is cancelled and left unfinished. Retired-loop cleanup can
overlap the next warm invocation, so do not share mutable module-global state between the agent run
and the handler. An external side effect from cleanup (writing to a store, releasing a shared lock,
or emitting a metric) can also land during a later invocation.

Do not detach background work from a tool with `asyncio.create_task()` or unawaited executor work.
Detached work is not checkpointed and can outlive the invocation that started it.

## Approvals

To have a person approve a tool call, add a [`HandleDeferredToolCalls`](../capabilities/handle-deferred-tool-calls.md#a-handler-that-takes-a-token) whose handler takes a resume token next to `AWSLambdaDurability`.
When the model calls a tool that needs approval (`requires_approval=True` or `ApprovalRequired`),
external execution (`CallDeferred`) or an answer to a question, the run creates a Lambda callback and
calls your `ask` handler with the callback ID inside a step. `ask` can answer right away, and the
step records its answer, so the run continues without suspending and a replay reuses the answer. To
let a person answer, `ask` writes the callback ID where the approver will see it and returns `None`,
and the run suspends: the invocation returns, and no compute is billed while the execution waits.
The answer comes back through your approval endpoint, which sends the decision to the callback.
Lambda then invokes the function again, the handler replays from its checkpoints without calling the
model or `ask` again, and the run continues with the approved calls executed and the denied ones
reported to the model.

```python {title="approvals_handler.py"}
import json
from datetime import timedelta
from typing import Any

import boto3
from aws_durable_execution_sdk_python import DurableContext, durable_execution

from pydantic_ai import Agent, DeferredToolRequests, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai_harness.aws_lambda import AWSLambdaDurability, durable_agent_handler

lambda_client = boto3.client('lambda')


def ask(ctx: RunContext, requests: DeferredToolRequests, callback_id: str) -> None:
    ...  # Write the callback ID and `requests` where the approver will see them.


agent = Agent(
    '{{ bedrock:medium }}',
    name='support',
    capabilities=[AWSLambdaDurability(), HandleDeferredToolCalls(ask, timeout=timedelta(days=1))],
)


@agent.tool_plain(requires_approval=True)
def issue_refund(order_id: str, amount: int) -> str:
    return f'Refunded ${amount} for order {order_id}'


@durable_execution
@durable_agent_handler
async def handler(event: dict[str, Any], context: DurableContext) -> str:
    result = await agent.run(str(event['prompt']))
    return result.output


def decide(callback_id: str, tool_call_ids: list[str], approved: bool) -> None:
    # Runs in your approval endpoint, with permission to call `lambda:SendDurableExecutionCallbackSuccess`.
    decision = {'approvals': {tool_call_id: approved for tool_call_id in tool_call_ids}}
    lambda_client.send_durable_execution_callback_success(
        CallbackId=callback_id, Result=json.dumps(decision)
    )
```

From the command line, send the same decision with:

```bash
aws lambda send-durable-execution-callback-success \
  --callback-id <CALLBACK_ID> \
  --cli-binary-format raw-in-base64-out \
  --result '{"approvals": {"<TOOL_CALL_ID>": true}}'
```

The decision is the JSON form of `DeferredToolResults` keyed by tool call ID: an approval can also
deny the call with a message for the model, or approve it with different arguments, and
[The answer](../capabilities/handle-deferred-tool-calls.md#the-answer) lists every form. `send-durable-execution-callback-failure` ends
the wait without a decision, like a timeout: every pending approval is denied and every pending
external call fails, with a message saying why, and the run continues.

Callback and step rules:

- **Timeout:** `HandleDeferredToolCalls(timeout=...)` sets the callback timeout, rounded up to whole
  seconds. It counts from when the callback is created, just before `ask` runs. Without one, the
  execution waits until its `ExecutionTimeout`.
- **In-place answers:** When `ask` returns a decision immediately, nothing waits on the callback and
  resolving it later has no effect. Set `timeout` whenever `ask` may answer in place so the unused
  callback expires instead of staying open.
- **Retries and replay:** The `ask` step follows normal step rules: replay does not re-run it,
  `step_config` applies to it, and the default retry policy can re-run it on failure, so keep `ask`
  idempotent.
- **Naming:** Both the callback and the `ask` step use `HandleDeferredToolCalls(name=...)`
  (`deferred_tool_calls` by default).
- **Execution history:** An approved tool appears twice as `call_tool:<tool>` steps: once for the
  attempt that requested approval, and once for the approved run.
- **Completeness and nesting:** A decision must cover every pending call unless
  `DeferredToolRequests` is in the agent's `output_type`. A checkpointed tool cannot wait for a
  decision itself because it runs inside a step; doing so raises a `UserError`.

Questions from Pydantic AI Harness's [`AskUser`](ask-user.md) wait the same way: its answerer runs in the `ask`
step, and an answerer that takes a resume token can hand the question on and let the answer arrive
through the callback.

Treat the callback ID as a bearer credential: anyone allowed to call `SendDurableExecutionCallbackSuccess` with it
can resolve the wait and decide the pending calls without going through your approval endpoint. Keep it out of client
responses and logs, restrict IAM permission for `lambda:SendDurableExecutionCallbackSuccess`, and authorize the
approver in your endpoint.

Outside a durable handler, as in local development, the same agent waits in process instead, and
`resolve_external_event` from `pydantic_ai.external_events` resolves its token: see
[A round trip in one process](../capabilities/handle-deferred-tool-calls.md#a-round-trip-in-one-process). A handler without a token
that waited for the approver itself would hold the invocation, and its 15-minute timeout, for the
whole wait, and would ask again on every replay; ending the run with `DeferredToolRequests` output and
starting a second run with the results also still works.

## What gets checkpointed

Step names are built from the agent's `name` and each toolset's `id`:

| Step name | Operation |
|---|---|
| `{name}__model.request` | one model request segment |
| `{name}__model.request_stream` | one streamed model request segment |
| `{name}__model.compact_messages` | one model message-compaction operation |
| `{name}__model.count_tokens` | one token count ahead of a model request, with `count_tokens_before_request` |
| `{name}__model.cancel_suspended_response` | tearing down a suspended response |
| `{name}__sleep` | a wait before checking again on a response the model provider is still working on, such as a batch |
| `{name}__capability__{capability_id}.{operation}` | an operation contributed by another capability |
| `{name}__function_toolset__{id}.validate_args` | validating a function tool call's arguments |
| `{name}__function_toolset__{id}.call_tool:{tool}` | a function tool call |
| `{name}__mcp_server__{id}.get_tools` | listing an MCP server's tools |
| `{name}__mcp_server__{id}.get_instructions` | an MCP server's instructions |
| `{name}__mcp_server__{id}.call_tool` | an MCP tool call |
| `{name}__dynamic_toolset__{id}.get_tools` | resolving a dynamic toolset |
| `{name}__dynamic_toolset__{id}.validate_args` | validating a dynamic toolset call's arguments |
| `{name}__dynamic_toolset__{id}.call_tool:{tool}` | a dynamic toolset's tool call |
| `{name}__event_stream_handler` | one event delivered to an `event_stream_handler` |
| `{name}__external_event.deferred_tool_calls` | the callback a [`HandleDeferredToolCalls`](#approvals) wait suspends on |
| `{name}__external_event.deferred_tool_calls.ask` | calling `ask` with that callback's ID, and its answer |
| `{name}__external_event.ask_user_question` | the callback an `AskUser` question waits on |
| `{name}__external_event.ask_user_question.ask` | calling the `AskUser` answerer, and its answer |

A model operation that does not use the agent's default model records its model id in the step name
(for example, `{name}__model.request.{model_id}`), so the execution history shows which model each
checkpoint came from. The default model keeps the plain, suffix-less name.

Upgrading Pydantic AI to a version in which stateless
[`OpenAICompaction`](../models/openai.md#message-compaction) emits
[compaction events](../capabilities/compaction.md#compaction-events) adds two
`{name}__event_stream_handler` steps, one per event, to a run in which it compacts, so executions
already in flight that compact this way and have an `event_stream_handler` resume with a different
step sequence: deploy under a new published version and let in-flight executions drain on the
previous one. Runs without an `event_stream_handler`, or that don't use
`OpenAICompaction(stateless=True)`, are unaffected by that.

With [`ModelFallback`](../capabilities/model-fallback.md), or a hook of your own that raises
[`RetryModelRequest`](../capabilities/custom.md#model-request-attempts), stateless
`OpenAICompaction` now compacts in each request attempt, for the model serving it. Every attempt
that reaches compaction emits a compaction start event, even when its candidate isn't an
`OpenAIResponsesModel` and declines to compact; only an `OpenAIResponsesModel` candidate makes the
compaction call. When an attempt fails, its compaction is discarded and a later
`OpenAIResponsesModel` candidate compacts again. Stateless `OpenAICompaction` also makes a run retry
a request that exceeds the model's context window, even without `ModelFallback`: the request is
compacted and sent again, which is one more compaction call and one more model request. An execution
already in flight that used stateless `OpenAICompaction` and hits either case can therefore resume
with extra steps; deploy under a new published version and let in-flight executions drain on the
previous one. Without `ModelFallback`, a hook that raises `RetryModelRequest`, or an overflow, a
step makes one attempt and compacts once, as before.

With [`ModelFallback`](../capabilities/model-fallback.md) and a response handler in `fallback_on`, a
streamed response the handlers reject makes another attempt instead of being accepted, which adds
steps to the run. An execution already in flight across the upgrade keeps accepting such a response,
with the warning it gave then, once it has recorded a step after the response, so it resumes with
the steps it recorded; an execution that starts after the upgrade, or that stopped right after the
response, makes the other attempt. Let an execution that streams with such a `ModelFallback` reach
its next step on the previous version before upgrading.

Upgrading Pydantic AI to a version in which `run_stream()` hands a streamed call to a tool that
requires approval or is external to a capability that resolves deferred tool calls, such as
`HandleDeferredToolCalls`, adds that handler's tool call and model request steps to a run that ended
on the call before, so executions already in flight that call `run_stream()` with such a capability
resume with a different step sequence: deploy under a new published version and let in-flight
executions drain on the previous one.

A run started without `run_id=` gets a default built from a hash of the durable execution ARN, the
agent's `name`, and how many runs that agent has started in the invocation so far, across all its
`run_durable` calls. Its default `conversation_id` follows from it, so a resumed execution gives each
run the IDs it had before. Runs are numbered in the order they start, so pass `run_id=` to runs of one
agent that start concurrently. A run started inside a parallel branch gets a random ID.

## Constraints

- **Steps are at least once, and retried by default.** A step is checkpointed after it runs, so an
  interruption between a tool's side effect and its checkpoint re-runs the tool when the execution
  resumes. On top of that, the SDK's default retry policy is six attempts with exponential backoff
  (5s to 60s), applied to every model request and every tool call. A step that fails with an error
  a retry can't fix ([`NON_RETRYABLE_ERRORS`][pydantic_ai.durable_exec.NON_RETRYABLE_ERRORS], such as
  `UserError` or `UsageLimitExceeded`) isn't retried, whatever its `retry_strategy`; nor is a model step whose
  request the provider rejected ([`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError],
  such as a 400). A failed model step reaches the agent as the model error it raised, not as the SDK's step error,
  so [`ModelFallback`](../capabilities/model-fallback.md) and `on_model_request_error` hooks see it, and the
  `retry_strategy` you configure is called with it too. Keep tool side effects
  idempotent. `AT_MOST_ONCE_PER_RETRY` alone is not enough to make a tool run once: it prevents
  re-execution after an interruption *within* an attempt, but the retry policy still starts further
  attempts that do execute the body. For a tool that must not repeat, set both:

    ```python {names="defined"}
    from aws_durable_execution_sdk_python.config import StepSemantics
    from aws_durable_execution_sdk_python.retries import RetryPresets

    metadata={'aws_lambda': {'step_semantics': StepSemantics.AT_MOST_ONCE_PER_RETRY,
                             'retry_strategy': RetryPresets.none()}}
    ```

- **Retries stack.** Pydantic AI and provider clients have their own retry logic. Leaving those
  enabled alongside the step retry policy multiplies the attempts, and a retry inside the step
  waits out the provider's `Retry-After` while the invocation runs. Disable one side, for example
  with `model_settings={'max_retries': 0}` on the agent.
- **A model step's retry waits the provider's `Retry-After`.** When a model request fails with a
  model error that has a `retry_after` (read from a `Retry-After` or `retry-after-ms` header, for
  example) and the step's retry strategy retries it, the execution suspends for that long, rounded
  up to whole seconds (at least one), instead of the strategy's delay. No compute is billed while it waits. The
  strategy still decides whether to retry, so its attempt limit and error filters apply. A strategy
  is a function with no maximum to read, so the wait is capped at the strategy's own delay for that
  attempt or a minute, whichever is longer.
- **Tool calls run one at a time.** A step's identity comes from the order steps are reached, so
  concurrently scheduled tool calls could claim each other's checkpoints when the execution
  resumes. Inside a durable handler the run is switched to sequential tool execution. Outside one
  the agent keeps its configured parallelism.
  [`DynamicWorkflow`](dynamic-workflow.md#running-under-other-durable-engines) sub-agents are the
  exception: they run concurrently, each in a branch of a Lambda `parallel` operation, which numbers
  its steps on its own.
- **Changing the shape of the run breaks in-flight executions.** A resumed execution matches
  checkpoints by the order operations are reached. Adding or removing a tool or MCP server, flipping
  `metadata={'aws_lambda': False}`, or adding an `event_stream_handler` (which switches the model
  step to `model.request_stream` and adds handler steps) changes the step sequence. Upgrading
  Pydantic AI to a version that passes `ModelResponseRejectedEvent` to an `event_stream_handler`
  also adds a handler step per rejected response. On SDK 2.0+, replay checks each step's type and
  name, so those changes fail with `NonDeterministicExecutionError`. Renaming the agent, a toolset
  `id`, or a tool, or changing the ID a non-default model runs under (a `models=` key or the
  `model=` passed to `agent.run`, which appears in [step names](#what-gets-checkpointed)) fails the
  same way. On SDK 1.x, mismatches go undetected and a step receives another step's recorded result,
  which usually fails to decode but can return the wrong data. Deploy changes under a new published
  version and let in-flight executions drain on the old one.
- **A held dynamic toolset is built outside any step.** A `DynamicToolset` built with
  `per_run_step=False` is resolved once per run and held for its steps. Its factory, and the
  `for_run` of the toolset it returns (for an `MCPToolset`, its `auth` or `headers` function), run in
  the handler on every invocation, so keep them deterministic given the run's `deps` and leave their
  I/O to the steps.
- **Per-run capabilities need bound operations.** Inside a durable execution, a capability passed to
  `run(capabilities=[...])` or added by `override(capabilities=...)` whose
  [`@durable_operation`][pydantic_ai.capabilities.durable_operation] methods the agent didn't bind
  raises a `UserError`. Attach it to the agent instead; a replacement that keeps the `id` of one of
  the agent's own capabilities and its implementation of each operation dispatches through that
  capability's operations. See the [wrapper rules](../capabilities/custom.md#durable-capability-operations).
- A `@durable_operation` model request hook, such as `before_model_request`, records the model settings, so pass [`model_settings['timeout']`][pydantic_ai.settings.ModelSettings.timeout] as a number of seconds rather than an `httpx.Timeout`, which makes the hook fail with `PydanticSerializationError: Unable to serialize unknown type: <class 'httpx.Timeout'>`. To set separate connect and read timeouts, set them on the [HTTP client you pass to the provider](../models/overview.md#configuring-the-http-client) instead.
- **Step results must survive the SDK serializer.** Results are checkpointed through the Lambda
  SDK's serializer. Tool results are encoded by Pydantic first, so structured returns such as
  `ToolReturn` and `BinaryContent` round-trip; a value Pydantic cannot serialize does not.
- **Events cannot leave a running durable execution.** `run_stream` and `iter` do work inside the
  handler and are checkpointed normally, but a durable execution returns a single value when it
  completes, so there is no channel to stream tokens to a caller while it runs. An
  `event_stream_handler` works: model events are handled live inside the model step and each
  agent-level event is checkpointed in its own step.
- **A retried model step reports its attempt.** A model step the SDK retries, including after a `retry_after` wait,
  streams its events again with a higher
  [`execution_attempt`][pydantic_ai.messages.ModelResponseOrigin.execution_attempt] on their
  [`origin`](../agent.md#replaced-responses), so an `event_stream_handler` can drop the earlier run's events. The
  attempt comes from the SDK's `StepContext.attempt`, which older versions of `aws-durable-execution-sdk-python`
  don't have; on those, it stays `1`.
- **A checkpointed tool's `ctx.enqueue()` is carried by its checkpoint**: the message is queued
  when the tool step returns, on the first invocation and on resume alike. Other durable steps,
  such as an `event_stream_handler` (which runs inside the model step for model events and its own
  step for agent events), don't carry it: a resumed execution serves the recorded step output and
  would drop the enqueued messages, so `ctx.enqueue()` raises there. Enqueue from handler-level
  code instead.
- **A failed step delivers what its tool enqueued and emitted.** A tool or durable operation that
  called `ctx.enqueue()` or `ctx.emit()` before it raised leaves them, as outside durable execution,
  when the run recovers from the error, such as with an `on_tool_execute_error` hook: the step
  checkpoints them in its error's data like a step result, and fails with a `StepError` that keeps
  the original error's type, on the first invocation and on resume alike. An error the run decides
  on by its type, such as a model error or one a retry can't fix, fails its step without them, and
  so do side effects that encode to more than 32 KiB of JSON, those of a step with its own `serdes`,
  which the SDK doesn't apply to an error's data, or any on SDK versions before 2.0.
- **`ctx.in_flight` raises throughout a durable execution**, in handler-level code and in steps alike.
  Lambda runs tool calls sequentially and records steps in the order they run, so work can't run
  alongside the run. See
  [Work that outlives a step](../capabilities/custom.md#in-flight-work).
- **Checkpoints hold run data.** Model responses, tool results, the error messages of failed
  steps (which can include a provider's error response body), and what a failed step enqueued and
  emitted are stored in the execution's durable state for the `RetentionPeriodInDays` of the durable
  configuration. Anyone who can read the execution history can read them, so keep the retention
  period short for sensitive workloads.
- **Budgets.** A durable execution allows 30,000 operations and 100 MB of cumulative checkpointed
  state. A turn costs one model step plus one step per tool call, so the operation budget is
  generous, but large tool results consume the state budget: return a reference (an S3 key, say)
  rather than a blob.
- **Waits between checks suspend the execution.** The waits between checks of a background
  response or a [`BatchModelRequests`](../batch.md#durable-execution) batch are durable Lambda waits: the invocation returns,
  no compute is billed until the wait is over, and the next invocation replays the checkpoints and
  continues with the same job, so a batch can take longer than the 15-minute invocation timeout.
  Lambda times waits in whole seconds, so a shorter wait takes one second, and each wait costs an
  invocation that replays the run's checkpoints.

## Per-tool configuration

Tool metadata under the `aws_lambda` key configures that tool's step. It accepts the `StepConfig`
fields `retry_strategy`, `step_semantics`, and `serdes`:

```python {lint="skip"}
from aws_durable_execution_sdk_python.config import StepSemantics
from pydantic_ai.toolsets import FunctionToolset

toolset = FunctionToolset(id='billing')


@toolset.tool_plain(metadata={'aws_lambda': {'step_semantics': StepSemantics.AT_MOST_ONCE_PER_RETRY}})
def charge_card(amount: int) -> str:
    return f'charged {amount}'
```

`metadata={'aws_lambda': False}` opts a tool out of checkpointing entirely, so it runs inline on
every attempt. Use it for cheap, side-effect-free tools whose result is not worth a checkpoint. MCP
tools cannot opt out, because they perform I/O that must not re-run when the execution resumes.
The engine-neutral [`durable=False`](../durable_execution/overview.md#running-a-tool-outside-the-durable-unit) opts an async
function tool out the same way on every engine; an `'aws_lambda'` key on the same tool wins.

`AWSLambdaDurability(step_config=...)` sets the base configuration for every step. Per-tool metadata
overrides it key by key, so a tool that sets only `step_semantics` keeps the base `retry_strategy`.

## Composition with other capabilities

`AWSLambdaDurability` orders itself innermost, so any other capability's contribution to a model
request is already applied inside the durable step. Attach it alongside other capabilities as usual.

## Telemetry

`AWSLambdaDurability` emits no spans of its own. A step served from its checkpoint emits no telemetry: [instrumentation](../capabilities/instrumentation.md) records a model request's or tool call's span, and a model request's token and cost metrics, in the invocation that ran it, and an agent run's span in each invocation that did work for it. A resumed execution's traces show only the work that invocation did, and costs are counted once.

## Further reading

- [Durable execution in Pydantic AI agents with AWS Lambda Durability](https://pydantic.dev/articles/harness-aws-lambda) (Pydantic)
- [AWS Lambda durable functions](https://docs.aws.amazon.com/lambda/latest/dg/durable-functions.html)
- [AWS Durable Execution SDK for Python](https://github.com/aws/aws-durable-execution-sdk-python)
- [Pydantic AI durable execution](../durable_execution/overview.md)
- [AWS Lambda Durability source code](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/aws_lambda/)

## API reference

::: pydantic_ai_harness.aws_lambda.AWSLambdaDurability

::: pydantic_ai_harness.aws_lambda.durable_agent_handler

::: pydantic_ai_harness.aws_lambda.run_durable

::: pydantic_ai_harness.aws_lambda.AgentLoopGone
