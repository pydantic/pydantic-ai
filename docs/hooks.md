---
description: "Add lifecycle hooks to a Pydantic AI agent to log, modify, retry or skip model requests, tool calls, output and stream events, without subclassing."
---


# Hooks

Hooks let you intercept and modify agent behavior at every stage of a run — model requests, tool calls, streaming events — using simple decorators or constructor arguments. No subclassing needed.

The [`Hooks`][pydantic_ai.capabilities.Hooks] capability is the recommended way to add [lifecycle hooks](capabilities/custom.md#hooking-into-the-lifecycle) for application-level concerns like logging, metrics, and lightweight validation. For reusable capabilities that combine hooks with tools, instructions, or model settings, subclass [`AbstractCapability`][pydantic_ai.capabilities.AbstractCapability] instead — see [Building custom capabilities](capabilities/custom.md).

## Hook lifecycle

Every stage of a run (the run itself, each node, model request, tool call, and output) has the same hook lifecycle:

```text
wrap_* enter → before_* → operation (on_*_error if it fails) → after_* → wrap_* exit
```

A `wrap_*` hook that returns without calling its handler skips everything inside it. [`run_stream()` handles node hooks differently](#node-hooks), and [Hook ordering](#hook-ordering) covers how several hooks and capabilities combine.

## Quick start

Create a [`Hooks`][pydantic_ai.capabilities.Hooks] instance, register hooks via `@hooks.on.*` decorators, and pass it to your agent:

```python {title="hooks_decorator.py"}
from pydantic_ai import Agent, ModelRequestContext, RunContext
from pydantic_ai.capabilities import Hooks

hooks = Hooks()


@hooks.on.before_model_request
async def log_request(ctx: RunContext, request_context: ModelRequestContext) -> ModelRequestContext:
    print(f'Sending {len(request_context.messages)} messages to the model')
    #> Sending 1 messages to the model
    return request_context


agent = Agent('test', capabilities=[hooks])
result = agent.run_sync('Hello!')
print(result.output)
#> success (no tool calls)
```

## Registering hooks

### Decorator registration

The `hooks.on` namespace provides decorator methods for every lifecycle hook. Use them as bare decorators or with parameters:

```python {test="skip - fragment: hooks is the Hooks instance above" lint="skip"}
# Bare decorator
@hooks.on.before_model_request
async def my_hook(ctx, request_context):
    return request_context

# With parameters (timeout, tool filter)
@hooks.on.before_model_request(timeout=5.0)
async def my_timed_hook(ctx, request_context):
    return request_context
```

Multiple hooks can be registered for the same event — they fire in registration order.

### Constructor kwargs

You can also pass hook functions directly to the [`Hooks`][pydantic_ai.capabilities.Hooks] constructor:

```python {title="hooks_constructor.py"}
from pydantic_ai import Agent, ModelRequestContext, RunContext
from pydantic_ai.capabilities import Hooks


async def log_request(ctx: RunContext, request_context: ModelRequestContext) -> ModelRequestContext:
    print(f'Sending {len(request_context.messages)} messages to the model')
    #> Sending 1 messages to the model
    return request_context


agent = Agent('test', capabilities=[Hooks(before_model_request=log_request)])
result = agent.run_sync('Hello!')
print(result.output)
#> success (no tool calls)
```

Both sync and async hook functions are accepted. Sync functions are run in a thread pool, so a slow one won't hold up the rest of the run.

!!! note "Sync hooks run on a separate thread"
    Pydantic AI assumes that a sync hook contains blocking code (if it didn't, it could be async), so it runs sync hooks on a worker thread to keep the rest of the run responsive. Two things follow: a value the hook sets on a [`contextvars.ContextVar`][contextvars.ContextVar] is not visible outside the hook, and asyncio APIs like `asyncio.get_running_loop()` raise an error, since the worker thread has no event loop. Reading context variables still works, but the write limitation also applies to libraries that use them internally, such as tracing and logging integrations. If your hook needs any of these, make it async.

### On-demand hooks

[`Hooks`][pydantic_ai.capabilities.Hooks] is a capability, so it can be loaded on demand just like any other capability. This is useful for optional, user-requested behavior such as verbose request logging:

```python {title="deferred_hooks_capability.py"}
from pydantic_ai import Agent, ModelRequestContext, RunContext
from pydantic_ai.capabilities import Hooks

request_logging_hooks = Hooks(
    id='request-logging',
    description='Use when the user asks for verbose request diagnostics.',
    defer_loading=True,
)


@request_logging_hooks.on.before_model_request
async def log_request(
    ctx: RunContext,
    request_context: ModelRequestContext,
) -> ModelRequestContext:
    print(f'Model request at step {ctx.run_step}: {len(request_context.messages)} messages')
    return request_context


agent = Agent('openai-responses:{{ openai:medium.name }}', capabilities=[request_logging_hooks])
```

Pydantic AI skips hooks owned by a deferred `Hooks` instance until its capability is loaded.

Use on-demand hooks for optional behavior that only applies after the capability is loaded. For human-in-the-loop tool approval, pass [`requires_approval=True`](deferred-tools.md#human-in-the-loop-tool-approval) when registering a tool, raise [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] for conditional approval, or wrap a toolset with [`ApprovalRequiredToolset`][pydantic_ai.toolsets.ApprovalRequiredToolset].

## Hook types

### Run hooks

| `hooks.on.` | Constructor kwarg | `AbstractCapability` method |
|---|---|---|
| `before_run` | `before_run=` | `before_run` |
| `after_run` | `after_run=` | `after_run` |
| `run` | `run=` | `wrap_run` |
| `run_error` | `run_error=` | `on_run_error` |
| `activate` | `activate=` | `on_activate` |
| `deactivate` | `deactivate=` | `on_deactivate` |

The run lifecycle is dispatched once per agent run. `wrap_run` (registered via `hooks.on.run`) runs once and encloses `before_run`, graph iteration with `on_run_error` recovery, and `after_run`; a wrapper that does not call its handler skips those inner hooks.

`activate` and `deactivate` fire each time a capability becomes active and stops being active, rather than once per run: unlike `before_run`, `activate` also fires for a [deferred capability](capabilities/on-demand.md) the model or your code loads mid-run, and `deactivate` runs for every active capability when the run ends, even when it fails or is cancelled. Use them for setup and teardown that must also work for a capability loaded mid-run; [Activation hooks](capabilities/custom.md#activation-hooks) has the table of when each fires. On a deferred `Hooks` instance, they fire when it's loaded. If one `activate` callback raises, that instance's `deactivate` callbacks don't run, not even for the `activate` callbacks before it that succeeded, since callbacks don't come in pairs: give each setup and teardown pair its own `Hooks` instance, which is rolled back on its own, or have each `activate` callback clean up after itself when it fails.

A [realtime session](realtime/capabilities.md) is a run: the same four hooks fire once around the session, with `wrap_run` recovery and `after_run` result transformation applied when the session closes.

So is [`compact_history()`][pydantic_ai.agent.AbstractAgent.compact_history], which ends after its compaction step without a model response: `wrap_run`, `after_run` and the final `AgentRunResultEvent` get a result whose `output` is `None`, whatever the agent's `output_type`. A hook that reads `result.output`, say to log, validate or store the answer, should allow for `None` there. Its one model request step compacts inside the `wrap_model_request` chain and then ends without sending the request, by raising a `BaseException` that isn't an `Exception` out of `handler()`: let it propagate, as `except Exception` does.

### Node hooks

| `hooks.on.` | Constructor kwarg | `AbstractCapability` method |
|---|---|---|
| `before_node_run` | `before_node_run=` | `before_node_run` |
| `after_node_run` | `after_node_run=` | `after_node_run` |
| `node_run` | `node_run=` | `wrap_node_run` |
| `node_run_error` | `node_run_error=` | `on_node_run_error` |

Node hooks fire for each graph step ([`UserPromptNode`][pydantic_ai.agent.UserPromptNode], [`ModelRequestNode`][pydantic_ai.agent.ModelRequestNode], [`CallToolsNode`][pydantic_ai.agent.CallToolsNode]).

Node hooks fire no matter how the run is driven: [`agent.run()`][pydantic_ai.agent.AbstractAgent.run], [`agent_run.next()`][pydantic_ai.run.AgentRun.next], and `async for node in agent_run:` over [`agent.iter()`][pydantic_ai.agent.Agent.iter] all advance the run the same way.

!!! note
    [`agent.run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] splits the node lifecycle around streaming: `before_node_run` fires before the stream opens. For non-final streamed nodes, `wrap_node_run` encloses only graph advancement; `on_node_run_error` and `after_node_run` run outside it. The final streamed `ModelRequestNode` skips `wrap_node_run` and `after_node_run` because `run_stream()` returns as soon as it finds final output mid-stream.

### Model request hooks

| `hooks.on.` | Constructor kwarg | `AbstractCapability` method |
|---|---|---|
| `process_history` | `process_history=` | `process_history` |
| `before_model_request` | `before_model_request=` | `before_model_request` |
| `prepare_model_request` | `prepare_model_request=` | `prepare_model_request` |
| `after_model_request` | `after_model_request=` | `after_model_request` |
| `model_request` | `model_request=` | `wrap_model_request` |
| `model_request_error` | `model_request_error=` | `on_model_request_error` |

Model request hooks fire around each model request step, which usually makes one LLM call, and more when a hook asks for another attempt. [`ModelRequestContext`][pydantic_ai.models.ModelRequestContext] bundles `model`, `messages`, `model_settings`, and `model_request_parameters`. To swap the model for a given request, set `request_context.model` to a different [`Model`][pydantic_ai.models.Model] instance.

`before_model_request` and `model_request` (wrap) use the same message-persistence rules. Each receives two top-level views of the messages:

- Mutating or assigning `request_context.messages` changes only the current model request (except for the deprecated appends below).
- Mutating the `ctx.messages` list changes persistent history returned by `all_messages()` and used by later requests, but not the current model request.
- To change both, update both explicitly.

!!! note "Deprecated: adding to `request_context.messages` in place in `before_model_request`"
    For backward compatibility, messages that `before_model_request` appends to `request_context.messages` with `append`, `extend` or `+=` are still also added to the end of `ctx.messages`, with a [`PydanticAIDeprecationWarning`][pydantic_ai.exceptions.PydanticAIDeprecationWarning]. To keep a message in both places without the warning, assign a new list to `request_context.messages` and add the message to `ctx.messages`.

[`ProcessHistory`][pydantic_ai.capabilities.ProcessHistory] and compaction deliberately update both, preserving their existing history-rewriting contract. Because a history processor transforms the current request view and makes its whole result persistent, its position relative to other history processors remains significant.

A history processor is a [`process_history`][pydantic_ai.capabilities.AbstractCapability.process_history] hook. [Which hook to use for the history](#which-hook-when) compares it with compaction and request-only changes.

Every capability's `process_history` runs before any capability's `before_model_request`, so a processor only ever sees persisted history plus the new request, never a message another capability's `before_model_request` added for this request only. It does see the changes a `wrap_model_request` hook makes to `request_context` before calling its handler, and a processor's whole result is written to persistent history, so any such message a processor retains becomes part of `all_messages()`. To add content for one request without writing it to history, assign a new `request_context.messages` list in `prepare_model_request`.

While `process_history` runs, `ctx.model`, `ctx.model_settings` and the read-only [`ctx.model_request_parameters`][pydantic_ai.tools.RunContext.model_request_parameters] describe the request as it enters the step. `ctx.model` is the model the run or [`get_model`][pydantic_ai.capabilities.AbstractCapability.get_model] selected, or the one a `wrap_model_request` hook set on `request_context`. It's not a model a later swap picks: one a `before_model_request` hook assigns hasn't been assigned yet, and the model that serves an attempt is chosen per attempt, after the step's hooks, so under a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] it's the `FallbackModel` itself, and a [`get_wrapper_model`][pydantic_ai.capabilities.AbstractCapability.get_wrapper_model] wrapper or a `RetryModelRequest` to another model hasn't applied. Work that depends on the serving model belongs in `prepare_model_request`. Under a `FallbackModel`, `prepare_model_request` also sees only the `FallbackModel` wrapper as `ctx.model`, not each candidate; for per-candidate checks, such as a provider allowlist, use the [`ModelFallback`](capabilities/model-fallback.md) capability instead. In a `process_history` decorated with [`durable_operation`][pydantic_ai.capabilities.durable_operation], `ctx` is the one the durable unit gets: an engine that serializes the run context into the unit, such as Temporal, carries neither `ctx.model_settings` nor `ctx.model_request_parameters`, and reading them raises a [`UserError`][pydantic_ai.exceptions.UserError]. To use them there, read them in an undecorated hook and pass what the work needs to a `durable_operation` it calls.

!!! warning "Compatibility: `process_history` now runs before every `before_model_request`"
    `process_history` used to run right before the same capability's `before_model_request`, capability by capability, so a later capability's processor saw (and persisted) a request-only message an earlier capability's `before_model_request` added. A capability that defines both hooks, or whose `process_history` depends on another capability's `before_model_request` output, behaves differently now.

    Content an earlier capability's `before_model_request` adds directly to `request_context.messages` is no longer seen by a later capability's `process_history`, so a processor that redacted it no longer does, and it reaches the provider. If you rely on redaction of what is sent, run it in a final `prepare_model_request` hook, which runs after every `before_model_request`.

    A processor now also runs before a `before_model_request` guard that raises [`SkipModelRequest`][pydantic_ai.exceptions.SkipModelRequest], so a processor that sends history elsewhere (such as to an external summarizer) runs even when the request is then skipped. Authorization checks that must gate everything belong in `wrap_model_request`.

    A `before_model_request` now sees the processed `ctx.messages` even when its capability is listed before the processor, as every `process_history` has run by then.

    To migrate: if a processor relied on what an earlier capability's `before_model_request` added, do that work in `before_model_request` instead, which runs after all processors and sees their result; if a message should persist, add it to `ctx.messages` there or enqueue it. If a `before_model_request` relied on running before a later capability's `process_history`, move the work into that capability's own `process_history`.

!!! warning "Message objects may still be shared"
    [`ModelRequestContext.messages`][pydantic_ai.models.ModelRequestContext.messages] is an independent shallow top-level list, not an independent object graph. Apart from the deprecated appends above, changing that outer list only affects the current request. Retained messages and their nested parts may be the same objects as those in `ctx.messages`, so mutating a contained message or part in place can also change persistent history and later requests. For an isolated change below the list level, construct replacement messages and parts down to the level being changed, for example with [`dataclasses.replace`](https://docs.python.org/3/library/dataclasses.html#dataclasses.replace).

To skip the model call entirely, raise [`SkipModelRequest(response)`][pydantic_ai.exceptions.SkipModelRequest] from `before_model_request` or `model_request` (wrap).

`before_model_request` runs once per request step. `prepare_model_request` runs before every *attempt* at the request, with `request_context.model` set to the model about to serve it, which differs from the step's model when a hook moves the request to another model by raising [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest]. Use it for preparation that depends on the model; see [Retrying and falling back](capabilities/custom.md#model-request-attempts).

!!! note
    `before_model_request` and `wrap_model_request` run **once per model turn**, even when a provider pauses mid-turn (Anthropic `pause_turn`) or returns a background response (OpenAI background mode), or waits for a [batch](batch.md) result, and the agent transparently continues it. `wrap_model_request` is the outermost layer: its handler runs `before_model_request` and then each attempt at the turn. `prepare_model_request`, `on_model_request_error` and `after_model_request` run once per *attempt*: a turn usually makes one, and `after_model_request` receives its completed [`ModelResponse`][pydantic_ai.messages.ModelResponse], including any continuations. When a hook raises [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest], as [`ModelFallback`](capabilities/model-fallback.md) does, they run again for the next attempt, so `after_model_request` can see a response that is then rejected. See [Retrying and falling back](capabilities/custom.md#model-request-attempts). When the run's output type includes [`PendingModelResponse`](batch.md#ending-a-run-while-it-waits) and the turn ends while the provider is still working on it, `after_model_request` receives that pending response, with `state='suspended'`, instead.

    When a run resumes a suspended turn from [`message_history`](message-history.md), `before_model_request` and `wrap_model_request` see that suspended [`ModelResponse`][pydantic_ai.messages.ModelResponse] as the last entry in `request_context.messages`: it's the continuation seed that will be echoed back to the provider, mirroring what actually goes over the wire.

!!! note "Context variables in streamed model requests"
    In [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream], context-variable values set by an async `before_model_request` hook are available to later tool, output, and run hooks, as in a non-streamed run. Values set later in that model request (for example, after a wrapper's handler returns) may not be. Use mutable [dependencies](dependencies.md) for state that must be shared throughout the run.

#### Which hook to use for the history {#which-hook-when}

In short:

- To replace older messages with a summary, or anything else that calls a model or does I/O, use compaction ([`compact_history`][pydantic_ai.capabilities.AbstractCapability.compact_history]).
- For a deterministic change that should stick in the run's history (filter, redact, trim, deduplicate), use [`process_history`][pydantic_ai.capabilities.AbstractCapability.process_history].
- To change only what one request sends, use `before_model_request`, or `prepare_model_request` when the change depends on the model serving the attempt.

Three kinds of hook change the messages a model is sent. They differ in when they run and in whether what they change stays in the run's history:

| | Compacting history (summaries) | Other history changes (filter, redact, trim) | Request-only changes |
| --- | --- | --- | --- |
| **Use** | [`compact_history`][pydantic_ai.capabilities.AbstractCapability.compact_history], or a compaction strategy built on it ([`NativeCompaction`][pydantic_ai.capabilities.NativeCompaction], [Pydantic AI Harness](capabilities/compaction.md#pydantic-ai-harness) `SummarizingCompaction`) | [`process_history`][pydantic_ai.capabilities.AbstractCapability.process_history] ([`ProcessHistory`][pydantic_ai.capabilities.ProcessHistory]) | `before_model_request`; `prepare_model_request` when the change depends on the model serving the attempt |
| **Runs** | Only when compaction is [asked for](capabilities/compaction.md#requesting-compaction) (`request_compaction()`, `compact=`) or after a context overflow, once per attempt | Once per request step, before compaction | `before_model_request` once per request step; `prepare_model_request` once per attempt |
| **Stored history or only what's sent** | Both: once the attempt's response is accepted, the compacted history replaces the run's history, with the persistent originals of the messages it kept | Both: its result is what's sent and is written back to the run's history (`all_messages()`, later requests) | Only what's sent: assigning `request_context.messages` changes the current request. Changing stored history means mutating `ctx.messages` explicitly |
| **`ModelFallback` and retries** | Per attempt, for the model serving it. A compaction for an attempt that then fails is discarded, and its usage counts like a failed attempt's. On a context overflow it compacts and sends to the same model once more. `NativeCompaction` doesn't compact for a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel], since which of its models answers isn't known in advance | Per step, so every fallback candidate, and every retry of the step (`RetryModelRequest`), sees the same processed history. A later step (a tool round, an output retry) processes the history again, as it now stands | `before_model_request`: per step, every candidate sees its change. `prepare_model_request`: again for each attempt, with that attempt's model |
| **Durable execution** | Runs in workflow code. A request through `request.conversation_request.model` is a durable model operation; other I/O belongs in a [`durable_operation`][pydantic_ai.capabilities.durable_operation]. `request_compaction()` raises inside a durable unit | Runs in workflow code, where `before_model_request` runs, so it's re-run on replay and has to be deterministic. For I/O (such as an LLM summarizer), decorate the hook itself with `durable_operation`, which makes it one durable unit per step, or call one from it; or do the summarizing in compaction instead | Runs in workflow code, with the same rule: deterministic, I/O in a `durable_operation` |
| **Realtime sessions** | Doesn't run: sessions don't compact | Runs once over the session's starting history at connect, and again on a [WebRTC sideband](realtime/deployment.md#browser-webrtc-server-sideband) attach with the same history, so it must be deterministic. Not per turn or on reconnect. See [processing seeded history](realtime/capabilities.md#processing-seeded-history) | Doesn't run: sessions make no model requests. Opening a session warns about these hooks |

Within one request step, the order is: every capability's `process_history`, in capability order; then every capability's `before_model_request`, in capability order; then, for each attempt, `prepare_model_request`, `compact_history` (if compaction was asked for), the model's own message preparation, and the request. So compaction always compacts the processed history, and a call to `request_compaction()` from a processor is served by the step's first attempt.

Compaction keeps the standing system prompt that the history it's given opens with ahead of its summary, and the run raises a [`UserError`][pydantic_ai.exceptions.UserError] for a compaction that doesn't. That history is the processed one, so a processor that drops or reorders the leading system prompt changes what every later compaction has to keep.

### Tool validation hooks

| `hooks.on.` | Constructor kwarg | `AbstractCapability` method |
|---|---|---|
| `before_tool_validate` | `before_tool_validate=` | `before_tool_validate` |
| `after_tool_validate` | `after_tool_validate=` | `after_tool_validate` |
| `tool_validate` | `tool_validate=` | `wrap_tool_validate` |
| `tool_validate_error` | `tool_validate_error=` | `on_tool_validate_error` |

Validation hooks fire when the model's JSON arguments are parsed and validated. All tool hooks receive `call` ([`ToolCallPart`][pydantic_ai.messages.ToolCallPart]) and `tool_def` ([`ToolDefinition`][pydantic_ai.tools.ToolDefinition]) parameters.

!!! note
    Tool validation and execution hooks only fire for function tools. Internal output tools (used to deliver structured output) are not user-facing and are skipped.

To skip validation, raise [`SkipToolValidation(args)`][pydantic_ai.exceptions.SkipToolValidation] from `before_tool_validate` or `tool_validate` (wrap).

The validation hooks get their own copy of the dicts, lists and tuples in the tool call's arguments, so an edit made in place reaches only validation and what comes after it. Values inside other objects, such as models and dataclasses, are not copied.

A tool call can only be [deferred](deferred-tools.md) once its arguments have been validated, so a call with invalid arguments is retried instead of reaching whoever resolves the deferral. So [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] and [`CallDeferred`][pydantic_ai.exceptions.CallDeferred] can be raised from `after_tool_validate` (and from `tool_validate` after its `handler()` has returned), but raising them from `before_tool_validate`, from `tool_validate` before it calls `handler()`, or from `tool_validate_error` is a [`UserError`][pydantic_ai.exceptions.UserError]. A deferral from a tool's [`args_validator`](tools-advanced.md#args-validator) is held until `after_tool_validate` has checked the validated arguments; a deferral raised by `tool_validate` after its handler returns happens after that gate has already run.

An [external tool](deferred-tools.md#external-tool-execution) is executed outside the run, which therefore can't approve its calls, so raising `ApprovalRequired` while validating one is a [`UserError`][pydantic_ai.exceptions.UserError]. Raise `CallDeferred` instead, with any `metadata` the code that executes the call needs to approve it.

Whoever resolves the deferral can see the arguments as these hooks rewrote them in [`validated_args`][pydantic_ai.tools.DeferredToolRequests.validated_args], while the deferred `ToolCallPart` keeps the model's. If they approve the call, the hooks run again on the model's arguments. [Human-in-the-Loop Tool Approval](deferred-tools.md#human-in-the-loop-tool-approval) covers a hook whose rewrite can differ the second time.

### Tool execution hooks

| `hooks.on.` | Constructor kwarg | `AbstractCapability` method |
|---|---|---|
| `before_tool_execute` | `before_tool_execute=` | `before_tool_execute` |
| `after_tool_execute` | `after_tool_execute=` | `after_tool_execute` |
| `tool_execute` | `tool_execute=` | `wrap_tool_execute` |
| `tool_execute_error` | `tool_execute_error=` | `on_tool_execute_error` |

Execution hooks fire when the tool function runs. `args` is always the validated `dict[str, Any]`.

Execution gets its own copy of the dicts, lists and tuples in the validated arguments, so an edit made in place there reaches only the execution hooks and tool function that run after it. Values inside other objects, such as models and dataclasses, are not copied.

To skip execution, raise [`SkipToolExecution(result)`][pydantic_ai.exceptions.SkipToolExecution] from `before_tool_execute` or `tool_execute` (wrap).

Every execution hook can [defer](deferred-tools.md) the call — the arguments are validated by this point — but raise `ApprovalRequired`/`CallDeferred` from `before_tool_execute` (or from `tool_execute` before it calls `handler()`). A deferral from `after_tool_execute`, or from `tool_execute` after `handler()` has returned, is accepted but happens too late to be useful: the tool function already ran, so its side effects happened and its result is discarded.

### Output validation hooks

| `hooks.on.` | Constructor kwarg | `AbstractCapability` method |
|---|---|---|
| `before_output_validate` | `before_output_validate=` | `before_output_validate` |
| `after_output_validate` | `after_output_validate=` | `after_output_validate` |
| `output_validate` | `output_validate=` | `wrap_output_validate` |
| `output_validate_error` | `output_validate_error=` | `on_output_validate_error` |

Output validation hooks fire when structured output is parsed against the output schema. They do **not** fire for plain text or image output. All output hooks receive an `output_context` ([`OutputContext`][pydantic_ai.capabilities.OutputContext]) parameter.

!!! note
    During streaming, output **validation** hooks fire on every partial validation attempt as well as the final result. Output **processing** hooks fire only when partial validation succeeds, and on the final result. Check `ctx.partial_output` in your hooks to distinguish partial from final results and avoid expensive work on partials.

The output validation hooks get their own copy of the dicts, lists and tuples in an output tool call's arguments, so an edit made in place affects only output validation and what comes after it. Values inside other objects, such as models and dataclasses, are not copied.

### Output processing hooks

| `hooks.on.` | Constructor kwarg | `AbstractCapability` method |
|---|---|---|
| `before_output_process` | `before_output_process=` | `before_output_process` |
| `after_output_process` | `after_output_process=` | `after_output_process` |
| `output_process` | `output_process=` | `wrap_output_process` |
| `output_process_error` | `output_process_error=` | `on_output_process_error` |

Output processing hooks fire when the output is processed — extracting values, calling output functions, and running output validators.

See [Output hooks](capabilities/custom.md#output-hooks) for the full lifecycle, signatures, and details on how output validators interact with processing hooks.

### Tool preparation

| `hooks.on.` | Constructor kwarg | `AbstractCapability` method |
|---|---|---|
| `prepare_tools` | `prepare_tools=` | `prepare_tools` |
| `prepare_output_tools` | `prepare_output_tools=` | `prepare_output_tools` |

Filters or modifies tool definitions the model sees on each step.

`prepare_tools` handles **function** tools; `prepare_output_tools` handles [output tools][pydantic_ai.output.ToolOutput] separately, with `ctx.max_retries` reflecting the **output** retry budget. Both run as `PreparedToolset` wrappers — the result flows into the model's request *and* `ToolManager.tools`, so filtering also blocks tool execution.

### Deferred tool call hook

| `hooks.on.` | Constructor kwarg | `AbstractCapability` method |
|---|---|---|
| `deferred_tool_calls` | `deferred_tool_calls=` | `handle_deferred_tool_calls` |

Resolves [deferred tool calls](deferred-tools.md) (approval-required or externally-executed) inline during a run. The hook receives a [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] and returns a [`DeferredToolResults`][pydantic_ai.tools.DeferredToolResults] (or `None` to decline). Multiple registered hooks accumulate: each receives the still-unresolved requests and can resolve some or all of them.

```python {title="hooks_deferred_tool_calls.py"}
from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, RunContext
from pydantic_ai.capabilities import Hooks

hooks = Hooks()


@hooks.on.deferred_tool_calls
async def auto_approve(
    ctx: RunContext, *, requests: DeferredToolRequests
) -> DeferredToolResults:
    return requests.build_results(approve_all=True)


agent = Agent('test', capabilities=[hooks])


@agent.tool_plain(requires_approval=True)
def delete_file(path: str) -> str:
    return f'File {path!r} deleted'
```

For pure application-level handler registration without other hooks, the dedicated [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] capability is more concise — see [Resolving deferred calls with a handler](deferred-tools.md#resolving-deferred-calls-with-a-handler).

### Event stream hooks

| `hooks.on.` | Constructor kwarg | `AbstractCapability` method |
|---|---|---|
| `run_event_stream` | `run_event_stream=` | `wrap_run_event_stream` |
| `event` | `event=` | _(per-event convenience)_ |

`run_event_stream` wraps the full event stream as an async generator. `event` observes individual events at the same dispatch point as capability [`on_event`][pydantic_ai.capabilities.on_event] listeners. Callbacks can be synchronous or asynchronous and return `None`.

Tool and model events flow through this stream, along with framework events such as [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent] when messages [injected mid-run](message-history.md#injecting-messages-mid-run) with [`ctx.enqueue()`][pydantic_ai.tools.RunContext.enqueue] enter run history, application [custom events](agent.md#custom-events), and the [capability events](capabilities/overview.md#capability-events) published by capabilities. Because an `event` callback belongs to the application rather than to a capability, it is also a place to [emit](agent.md#custom-events) a [`CustomEvent`][pydantic_ai.messages.CustomEvent] of your own, which is how you [republish a capability's internal event](capabilities/overview.md#capability-events) to a frontend. An `event` callback also participates in [immediately dispatched](capabilities/overview.md#reacting-to-events) capability decision events, so application code can set decision fields before the emitter continues. During a [realtime session](realtime/capabilities.md), both hooks fire, and realtime-only [`RealtimeSessionEvent`][pydantic_ai.messages.RealtimeSessionEvent] members flow through the same stream.

Pass event classes to filter the callback:

```python {title="hooks_event.py"}
from pydantic_ai import Agent, PartStartEvent, RunContext
from pydantic_ai.capabilities import Hooks

hooks = Hooks()
event_count = 0


@hooks.on.event(PartStartEvent)
async def count_events(ctx: RunContext, event: PartStartEvent) -> None:
    global event_count
    event_count += 1


agent = Agent('test', capabilities=[hooks])
```

Or use it bare to observe every event, with `event` typed as the full [`AgentStreamEvent`][pydantic_ai.messages.AgentStreamEvent] union:

```python {title="hooks_event_bare.py"}
from pydantic_ai import Agent, AgentStreamEvent, RunContext
from pydantic_ai.capabilities import Hooks

hooks = Hooks()
event_log: list[str] = []


@hooks.on.event
async def log_events(ctx: RunContext, event: AgentStreamEvent) -> None:
    event_log.append(event.event_kind)


agent = Agent('test', capabilities=[hooks])
```

Prefer naming the classes. Filtering by type isn't only about narrowing the `event` argument for the type checker: the classes are what let dispatch skip a capability entirely for events it doesn't listen to, so in a run with many capabilities a bare callback anywhere in the tree means every event is offered to everything.

Returning a replacement event from `hooks.on.event` is deprecated. Use `hooks.on.run_event_stream` to transform, replace, or filter events.

#### Listening without a `Hooks` capability

When events are all you want to observe, [`@agent.on_event`][pydantic_ai.agent.Agent.on_event] registers a listener straight on the agent, with the same filtering, typing and `timeout=`:

```python {title="agent_on_event.py"}
from pydantic_ai import Agent, FunctionToolCallEvent, RunContext

agent = Agent('test')
called_tools: list[str] = []


@agent.on_event(FunctionToolCallEvent)
async def track_tools(ctx: RunContext, event: FunctionToolCallEvent) -> None:
    called_tools.append(event.part.tool_name)
```

Bare works the same way: `@agent.on_event` on its own sees every event.

Listeners registered on the agent join after its own capabilities, so they see the events those emitted, and they survive an overridden root capability. Capability ordering still applies: one asking for `position='innermost'` keeps that position and its listeners run after these. An agent that never calls `on_event` is unaffected: with nothing registered, the listener capability is never added to the run at all.

Like `hooks.on.event`, they dispatch *upstream* of `run_event_stream`: a listener sees each event as emitted, not as finally delivered, so a capability that rewrites or drops events in its stream wrapper does so after every listener has run — and a listener can see an event no consumer ever receives. When you need the delivered stream, wrap it with `run_event_stream` or consume [`run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events].

Only events can be registered this way. The other hook families are interceptors — they sit in a wrap chain, take and return the value, and where they sit relative to the other capabilities is a choice you need to make — so they go on a `Hooks` capability whose position in `capabilities=` is yours to pick.

## Tool hook filtering

Tool hooks (validation and execution) support a `tools` parameter to target specific tools by name:

```python {title="hooks_tool_filter.py"}
from pydantic_ai import Agent, RunContext, ToolDefinition
from pydantic_ai.capabilities import Hooks, ValidatedToolArgs
from pydantic_ai.messages import ToolCallPart

hooks = Hooks()
call_log: list[str] = []


@hooks.on.before_tool_execute(tools=['send_email'])
async def audit_dangerous_tools(
    ctx: RunContext,
    *,
    call: ToolCallPart,
    tool_def: ToolDefinition,
    args: ValidatedToolArgs,
) -> ValidatedToolArgs:
    call_log.append(f'audit: {call.tool_name}')
    return args


agent = Agent('test', capabilities=[hooks])


@agent.tool_plain
def send_email(to: str) -> str:
    return f'sent to {to}'


result = agent.run_sync('Send an email to test@example.com')
print(call_log)
#> ['audit: send_email']
```

The `tools` parameter accepts a sequence of tool names. The hook only fires for matching tools — other tool calls pass through unaffected.

## Timeouts

Each hook supports an optional `timeout` in seconds. If the hook exceeds the timeout, a [`HookTimeoutError`][pydantic_ai.capabilities.HookTimeoutError] is raised:

```python {title="hooks_timeout.py"}
import asyncio

from pydantic_ai import Agent, ModelRequestContext, RunContext
from pydantic_ai.capabilities import Hooks, HookTimeoutError

hooks = Hooks()


@hooks.on.before_model_request(timeout=0.01)
async def slow_hook(
    ctx: RunContext, request_context: ModelRequestContext
) -> ModelRequestContext:
    await asyncio.sleep(10)  # Will be interrupted by timeout
    return request_context  # pragma: no cover


agent = Agent('test', capabilities=[hooks])
try:
    agent.run_sync('Hello')
except HookTimeoutError as e:
    print(f'Hook timed out: {e.hook_name} after {e.timeout}s')
    #> Hook timed out: before_model_request after 0.01s
```

Timeouts are set via the decorator parameter (`@hooks.on.before_model_request(timeout=5.0)`) or via the constructor when using kwargs.

On a [wrap hook](#wrap-hooks), the timeout bounds only the hook's own work, before and after it calls `handler`: the deadline is paused while the handler runs, so a slow model request, tool call or run doesn't count against it. A `TimeoutError` the handler raises, such as an inner wrap hook's `HookTimeoutError`, propagates unchanged instead of being reported as this hook's timeout. To bound the wrapped stage itself, use the timeouts in [Timeouts](timeouts.md), such as `request_timeout` for a model request or `tool_timeout` for a tool call.

## Wrap hooks

Wrap hooks are the outermost layer of a stage, so they can surround the complete lifecycle with setup and teardown logic. Calling the supplied `handler` runs the `before_*` chain, the core operation with `on_*_error` recovery, and the `after_*` chain. Returning without calling the handler skips that inner lifecycle.

A short-circuiting wrapper also skips policy hooks in `before_*`. Put mandatory authorization in an outer wrapper or outside any short-circuitable cache.

In the `hooks.on` namespace, wrap hooks drop the `wrap_` prefix — `hooks.on.model_request` corresponds to `wrap_model_request`:

```python {title="hooks_wrap.py"}
from pydantic_ai import Agent, ModelRequestContext, RunContext
from pydantic_ai.capabilities import Hooks, WrapModelRequestHandler
from pydantic_ai.messages import ModelResponse

hooks = Hooks()
wrap_log: list[str] = []


@hooks.on.model_request
async def log_request(
    ctx: RunContext, *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
) -> ModelResponse:
    wrap_log.append('before')
    response = await handler(request_context)
    wrap_log.append('after')
    return response


agent = Agent('test', capabilities=[hooks])
result = agent.run_sync('Hello!')
print(wrap_log)
#> ['before', 'after']
```

## Hook ordering

For every stage, the `wrap_*` hooks enclose the rest of the [hook lifecycle](#hook-lifecycle).

Within a single [`Hooks`][pydantic_ai.capabilities.Hooks] instance, `before_*`, `after_*`, and `on_*_error` functions fire in **registration order** (the order they were defined or passed to the constructor). Registered `wrap_*` functions nest as middleware, with the first registered wrapper outermost.

Across multiple capabilities, the [composition rules](capabilities/custom.md#composition-and-middleware-semantics) apply: `before_*` fires in capability order, `after_*` and `on_*_error` fire in reverse capability order, and `wrap_*` nests with the first capability outermost. These families do not interleave capability by capability: all wrappers are entered before any `before_*` hook, so even the innermost capability's wrapper runs before the outermost capability's `before_*` hook.

So `after_*` hooks keep registration order inside each `Hooks` instance, while the instances themselves run innermost first:

```python {title="hooks_ordering.py"}
from pydantic_ai import Agent, ModelRequestContext, RunContext
from pydantic_ai.capabilities import Hooks
from pydantic_ai.messages import ModelResponse

order: list[str] = []


def ordered_hooks(name: str) -> Hooks:
    hooks = Hooks()

    @hooks.on.before_model_request
    async def before(ctx: RunContext, request_context: ModelRequestContext) -> ModelRequestContext:
        order.append(f'{name}.before')
        return request_context

    @hooks.on.after_model_request
    async def after_first(
        ctx: RunContext, *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        order.append(f'{name}.after1')
        return response

    @hooks.on.after_model_request
    async def after_second(
        ctx: RunContext, *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        order.append(f'{name}.after2')
        return response

    return hooks


agent = Agent('test', capabilities=[ordered_hooks('outer'), ordered_hooks('inner')])
agent.run_sync('Hello!')
print(order[:2])
#> ['outer.before', 'inner.before']
print(order[2:])
#> ['inner.after1', 'inner.after2', 'outer.after1', 'outer.after2']
```

Hook timing also affects what is populated on [`RunContext`][pydantic_ai.tools.RunContext]. Early run and node hooks can fire before the current step's tool manager and model request parameters have been assembled. At that point `ctx.available_tool_names` can still include tool-search discoveries reconstructed from history, but `ctx.tools` and current request parameters may be empty or reflect the previous step. `before_model_request` and later model-request hooks see the request about to be sent, including the current function tools, native tools, and model settings. Tool and output hooks see the state for the call or output currently being processed.

For on-demand capabilities, `ctx.loaded_capability_ids` is derived from message history before each model request, so a capability loaded during a step appears from the *next* step onwards — the same step that first carries its instructions to the model, and therefore the first on which its tools can be called. Function tools, native tools, and model settings from the loaded capability appear on that request too, and hooks owned by the capability run for hook points reached from then on. A hook that looks for a capability in the very turn it was loaded will not find it.

## Error hooks

Error hooks (`*_error` in the `hooks.on` namespace, `on_*_error` on `AbstractCapability`) use **raise-to-propagate, return-to-recover** semantics:

- **Raise the original error** — propagates unchanged *(default)*
- **Raise a different exception** — transforms the error
- **Return a result** — suppresses the error

They run around failures from the core operation, inside the wrapped handler. Recovery therefore happens before control returns through the `wrap_*` chain: wrappers see the recovered result, and only unrecovered failures propagate out through them. Exceptions from `before_*`, `after_*`, or `wrap_*` are outside the corresponding error hook's scope.

When you consume a run with `async for`, over [`iter()`](agent.md#iterating-over-an-agents-graph) or [`run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events], a `StopAsyncIteration` that fails the run from a node hook, or from work started with `ctx.in_flight.start()`, is raised as an [`AgentRunError`][pydantic_ai.exceptions.AgentRunError] with the original as its cause, because Python would read `StopAsyncIteration` as the end of the loop. When `async for` or `anext()` drives an `iter()` run, `on_run_error` and `wrap_run` get that `AgentRunError` too. With `run_stream_events()`, `run()` or `next()`, they get the original error. A hook that should recover however the run is driven handles both types.

See [Error hooks](capabilities/custom.md#error-hooks) for the full pattern and recovery types.

## Triggering retries with `ModelRetry` and failures with `ToolFailed` {#triggering-retries-with-modelretry}

Hooks can raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to ask the model to try again with a custom message — the same exception used in [tool functions](tools-advanced.md#tool-retries) and output validators. `ModelRetry` always means "ask the model again": to abort the run from a hook instead, raise any other exception and it propagates to the caller.

**Model request hooks** (`before_model_request`, `after_model_request`, `wrap_model_request`, `on_model_request_error`):

- The retry message is sent back to the model as a [`RetryFeedbackPart`][pydantic_ai.messages.RetryFeedbackPart], rendered in Pydantic AI's own voice rather than the user's — see [Feedback that belongs to no tool call](retries.md#feedback-that-belongs-to-no-tool-call)
- `before_model_request`: no response is saved, since the model wasn't called. The next request adds the retry message to the existing history, and `before_model_request` hooks run again for it, so a hook that always raises uses up the retry budget
- `after_model_request`: the original response is preserved in message history so the model can see what it said
- `wrap_model_request`: the response is preserved only if the handler was called
- Retries count against the output side of the agent's retry budget
- [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] can't retry a response it has already streamed as final output, so a `ModelRetry` rejecting it raises [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior] when the `async with` block exits. [`run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events] and [`iter()`][pydantic_ai.agent.Agent.iter] retry it
- On a streamed request, `after_model_request` runs once the model stream ends, before the stream the consumer reads ends, so a [`ModelResponseRejectedEvent`][pydantic_ai.messages.ModelResponseRejectedEvent] reporting its `ModelRetry` comes [right after the rejected response's events](agent.md#rejected-responses). The run counts the response's usage at that point too, rather than when the consumer leaves the stream, as it does without such a hook

**Tool hooks** (`before/after_tool_validate`, `wrap_tool_validate`, `on_tool_validate_error`, `before/after_tool_execute`, `wrap_tool_execute`, `on_tool_execute_error`):

- Converted to retried tool results, same as when a tool function raises `ModelRetry`
- Retries count against the tool's `max_retries` limit

**Output hooks** (`before/after_output_validate`, `wrap_output_validate`, `on_output_validate_error`, `before/after_output_process`, `wrap_output_process`, `on_output_process_error`):

- Converted to retries, same as when an output function raises `ModelRetry`
- For tool output, retries count against the tool's `max_retries` limit
- For text output, retries count against the output side of the agent's retry budget

An `on_*_error` hook only covers its stage's core operation. [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] raised by a `before_*`, `after_*`, or `wrap_*` hook therefore bypasses it. From a core operation, `ModelRetry` is passed to `on_tool_validate_error` and `on_output_validate_error`, but bypasses `on_model_request_error`, `on_tool_execute_error`, and `on_output_process_error` as control flow.

[`ToolFailed`][pydantic_ai.exceptions.ToolFailed] bypasses the tool-validation and tool-execution error hooks. From the core model call or core output processing it is an ordinary exception passed to `on_model_request_error` or `on_output_process_error`; when raised by a `before_*`, `after_*`, or `wrap_*` hook, it is outside the corresponding error hook's scope.

Tool validation and execution hooks can also raise [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] to report a failed tool result without consuming the tool's retry budget. This has the same model-visible outcome and retry-budget behavior as raising `ToolFailed` from the tool function itself, and is useful when an error hook converts a third-party exception into a failure the model can see.

```python {title="hooks_model_retry.py"}
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Hooks
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import ModelRequestContext

hooks = Hooks()


@hooks.on.after_model_request
async def check_response(
    ctx: RunContext,
    *,
    request_context: ModelRequestContext,
    response: ModelResponse,
) -> ModelResponse:
    if 'PLACEHOLDER' in str(response.parts):
        raise ModelRetry('Response contains placeholder text. Please provide real data.')
    return response


agent = Agent('test', capabilities=[hooks])
result = agent.run_sync('Hello')
print(result.output)
#> success (no tool calls)
```

By default, any exception other than `ModelRetry` or `ToolFailed` raised inside a tool escapes the
tool boundary and aborts the entire run. A tool-execution hook lets you intercept these in one
place — without editing every tool — and choose how each surfaces to the model. The distinction is
the semantic one between [requesting a retry](tools-advanced.md#tool-retries) and
[reporting a failure](tools-advanced.md#tool-failed):

- raise `ModelRetry` for **transient** errors, where the same call might succeed if tried again;
- raise `ToolFailed` for **definitive** failures, where retrying won't help and the model should
  see the result and adapt (choose another approach, tell the user, etc.).

The hook below makes that call based on an upstream status code — the per-error analogue of the
MCP [`tool_error_behavior`](mcp/client.md#tool-errors) setting:

```python {title="hooks_convert_tool_errors.py"}
from typing import Any

from pydantic_ai import Agent, RunContext, ToolCallPart, ToolDefinition, ToolReturnPart
from pydantic_ai.capabilities import Hooks
from pydantic_ai.exceptions import ModelRetry, ToolFailed
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


class UpstreamError(Exception):
    """Stand-in for an HTTP client error that carries the response status code."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


hooks = Hooks()


@hooks.on.tool_execute_error
async def convert_upstream_errors(
    ctx: RunContext,
    *,
    call: ToolCallPart,
    tool_def: ToolDefinition,
    args: dict[str, Any],
    error: Exception,
) -> Any:
    if isinstance(error, UpstreamError):
        if error.status_code >= 500 or error.status_code == 429:
            # Transient: the same call might succeed, so ask the model to try again.
            raise ModelRetry(f'Upstream returned {error.status_code}, please try again.')
        # Definitive (e.g. 404, 403): retrying won't help — report it so the model can adapt.
        raise ToolFailed(f'Upstream returned {error.status_code}: {error}')
    raise error  # unrelated errors still abort the run


def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    last_part = messages[-1].parts[-1]
    if isinstance(last_part, ToolReturnPart):
        return ModelResponse(parts=[TextPart(f'Could not fetch the document ({last_part.content}).')])
    return ModelResponse(parts=[ToolCallPart('get_document', {'doc_id': 42}, tool_call_id='call-1')])


agent = Agent(FunctionModel(model_fn), capabilities=[hooks])


@agent.tool_plain
def get_document(doc_id: int) -> str:
    raise UpstreamError(404, f'document {doc_id} not found')


result = agent.run_sync('Fetch document 42')
print(result.output)
#> Could not fetch the document (Upstream returned 404: document 42 not found).
```

Because the failure was raised as `ToolFailed` rather than `ModelRetry`, the model receives it as a
[`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart] with `outcome='failed'` and decides what to
do next, instead of burning a retry on a call that can't succeed.

## When to use `Hooks` vs `AbstractCapability`

| Use [`Hooks`][pydantic_ai.capabilities.Hooks] | Use [`AbstractCapability`][pydantic_ai.capabilities.AbstractCapability] |
|---|---|
| Application-level hooks (logging, metrics) | Reusable, packaged capabilities |
| Quick one-off interceptors | Combined tools + hooks + instructions + settings |
| No configuration state needed | Complex per-run state management |
| Single-file scripts | Multi-agent shared behavior |
