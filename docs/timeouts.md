---
description: "Set timeouts in Pydantic AI for model requests, tool calls, hooks, MCP servers and realtime sessions, bound a whole run, and end a run early from inside a tool."
---

# Timeouts

Bounding how long one step inside a run may take, bounding the whole run, and ending a run from inside a tool are answered by separate mechanisms with separate failure modes. This page maps them. To stop a run that is already in flight, see [Cancelling a Run](agent.md#cancelling-a-run).

## Bounding how long a step takes

Each knob below bounds a different unit of work.

| What you want to bound | How to set it | What happens on expiry |
|---|---|---|
| A single model request attempt — a provider SDK client's retries re-arm it for every attempt, and on a streamed response it bounds the wait for each chunk, not the whole response | `timeout` on [`ModelSettings`][pydantic_ai.settings.ModelSettings] | [`ModelTimeoutError`][pydantic_ai.exceptions.ModelTimeoutError], a [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError], on the model classes that [map transport errors](models/overview.md#handling-model-api-errors); the run fails unless a [`FallbackModel`](models/overview.md#fallback-model) or a [transport retry](retries.md#transport-retries) handles it |
| A whole model request — every attempt the provider SDK and transport make, and reading a streamed response through its last chunk | `request_timeout` on [`ModelSettings`][pydantic_ai.settings.ModelSettings] — see [Model request deadlines](#model-request-deadlines) | [`ModelRequestTimeout`][pydantic_ai.exceptions.ModelRequestTimeout], a [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError]; the run fails unless a [`FallbackModel`](models/overview.md#fallback-model) falls back on it |
| The wait for a streamed response to start — every attempt until its first output, but not the output after it | `first_event_timeout` on [`ModelSettings`][pydantic_ai.settings.ModelSettings] — see [Waiting for the first event](#waiting-for-the-first-event) | [`ModelRequestTimeout`][pydantic_ai.exceptions.ModelRequestTimeout] with `setting='first_event_timeout'`; nothing has been streamed yet, so a [`FallbackModel`](models/overview.md#fallback-model) or the [`ModelFallback`](capabilities/model-fallback.md) capability falls back on it |
| A function tool call | `Agent(tool_timeout=...)`, or `timeout=` on an individual tool — see [Tool Timeout](tools-advanced.md#tool-timeout) | The model receives a retried tool result `'Timed out after N seconds.'`, consuming that tool's [retry budget](retries.md#tool-retries). A `def` tool is not actually stopped: the deadline is enforced around the await, so the worker thread runs to completion |
| A [hook](hooks.md) function — for a [wrap hook](hooks.md#wrap-hooks), only its own work, not the `handler` it calls | `timeout=` on the `@hooks.on.*` decorator | [`HookTimeoutError`][pydantic_ai.capabilities.HookTimeoutError], which is an [`AgentRunError`][pydantic_ai.exceptions.AgentRunError] and aborts the run. Like a `def` tool, a `def` hook is not actually stopped: the worker thread runs to completion |
| Connecting to an MCP server | `MCPToolset(init_timeout=...)`, default `5` seconds | The connection and `initialize` handshake fail |
| A single MCP request | `MCPToolset(read_timeout=...)`, default `300` seconds | The request fails; under the default [`tool_error_behavior='retry'`](mcp/client.md#tool-errors) the model sees it as a retryable tool error |
| Opening a [realtime session](realtime/overview.md) | `handshake_timeout` on [`RealtimeModelSettings`][pydantic_ai.realtime.RealtimeModelSettings], default `30` seconds — OpenAI, Azure OpenAI, xAI, and Gemini | Opening the session raises [`RealtimeError`][pydantic_ai.realtime.RealtimeError]. On a reconnect it consumes a [`ReconnectPolicy`][pydantic_ai.realtime.ReconnectPolicy] attempt instead |
| Total work done by a run | [`UsageLimits`][pydantic_ai.usage.UsageLimits] — requests, tool calls, tokens, or cost — see [Usage Limits](agent.md#usage-limits) | [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded] |
| Wall-clock duration of a whole run | `timeout=` on any run method — see [Bounding a whole run](#bounding-a-whole-run) | [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut], carrying everything the run completed |

Three of these need qualifying:

- **`ModelSettings['timeout']` is applied per model class, not universally.** The model classes that forward it to their provider client are listed under [`ModelSettings.timeout`][pydantic_ai.settings.ModelSettings.timeout]; the ones built on OpenAI's inherit the forwarding from [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel] / [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel]. Other model classes ignore the setting, warning with [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning], and the timeout on the HTTP client they were built with applies instead. When Pydantic AI creates that client itself, it defaults to a 600-second total timeout (20 minutes for [Google](models/google.md#long-decode)) with a 5-second connect timeout. Google and Mistral additionally reject an `httpx.Timeout` object and accept only a number of seconds.

    To bound a request on a model class that ignores the setting, configure the timeout where that provider actually takes one. Most providers accept your own `http_client`, but several don't: [`XaiProvider`][pydantic_ai.providers.xai.XaiProvider] takes a client-level `timeout` (or a preconfigured `xai_client`), [`BedrockProvider`][pydantic_ai.providers.bedrock.BedrockProvider] takes `aws_read_timeout` and `aws_connect_timeout` (or a preconfigured `bedrock_client`), and [`HuggingFaceProvider`][pydantic_ai.providers.huggingface.HuggingFaceProvider] rejects `http_client` outright in favor of `hf_client`.

    On a client Pydantic AI created, including one from [`create_async_httpx2_client()`][pydantic_ai.models.create_async_httpx2_client], a request timeout given in seconds can shorten but never lengthen the client's connect timeout (5 seconds by default) and pool timeout (600 seconds by default, 20 minutes for Google). This includes the timeout google-genai sends with every Gemini request, which equals the client's read timeout. To connect for longer, pass an `httpx.Timeout` whose `connect` differs from its other phases, or your own `http_client`.
- **`ModelSettings['request_timeout']` and `ModelSettings['first_event_timeout']` are enforced by Pydantic AI, on every model.** They are never sent to the provider, so they work the same everywhere, including on the model classes that ignore `timeout`. See [Model request deadlines](#model-request-deadlines).
- **Tool timeouts are enforced by [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset] only, and each toolset carries its own.** `Agent(tool_timeout=...)` sets the default for tools you register *on the agent* — it does not reach into a `FunctionToolset` you constructed yourself and passed via `toolsets=[...]`. Give that toolset its own `FunctionToolset(timeout=...)`, or set `timeout=` on the individual tools. Tools coming from an [MCP server](mcp/client.md), an [external toolset](deferred-tools.md), or a custom [`AbstractToolset`][pydantic_ai.toolsets.AbstractToolset] read neither; bound those with the server-side or transport-level timeout instead.

If you enforce a deadline inside a tool body yourself, catch the `TimeoutError` and re-raise it as [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] or [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] rather than letting it escape. What happens to a bare `TimeoutError` depends on whether that tool has a timeout of its own:

- **No `timeout` on the tool or its toolset.** It is an ordinary exception and propagates out of the agent run — unless a [capability](capabilities/overview.md) implements `on_tool_execute_error`, which can turn it into a replacement tool result or a `ModelRetry`.
- **A `timeout` is configured.** The call runs inside `anyio.fail_after(timeout)`, which signals expiry with `TimeoutError` too, so a `TimeoutError` you raised yourself is indistinguishable from the deadline expiring and becomes the same `'Timed out after N seconds.'` retried tool result — reporting a deadline that may never have passed.

Re-raising in the tool is the more local choice; the hook is for applying one policy across every tool.

## Model request deadlines

[`ModelSettings['timeout']`][pydantic_ai.settings.ModelSettings.timeout] is applied by the provider client to one attempt at a request: each SDK retry gets a fresh one, and for a streamed response it only limits the wait for each chunk, not the whole response. That includes an Anthropic request Pydantic AI [streams behind the scenes](models/anthropic.md#model-settings) because of its `max_tokens`. `request_timeout` is one clock over the whole request to one model, enforced by Pydantic AI: every attempt the provider SDK and [HTTP transport](retries.md#transport-retries) make, the backoff between them, any continuation of a response the provider paused, and reading a streamed response through its last chunk. In Temporal's terms, `timeout` is the start-to-close timeout of one attempt, and `request_timeout` is the schedule-to-close timeout of the request.

```py {title="request_timeout.py"}
from pydantic_ai import Agent, ModelRequestTimeout

agent = Agent(
    '{{ openai:medium }}',
    model_settings={
        'timeout': 30,  # (1)!
        'request_timeout': 90,  # (2)!
    },
)


async def main():
    try:
        result = await agent.run('What is the capital of France?')
        print(result.output)
        #> The capital of France is Paris.
    except ModelRequestTimeout as e:
        print(f'{e.model_name} took longer than {e.timeout} seconds')
```

1. Each attempt gets 30 seconds, and the OpenAI SDK retries a failed attempt twice by default.
2. However many attempts it takes, the request ends after 90 seconds.

When the deadline passes, the request is cancelled and [`ModelRequestTimeout`][pydantic_ai.exceptions.ModelRequestTimeout] is raised. It's a [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError], so an [`on_model_request_error`][pydantic_ai.capabilities.AbstractCapability.on_model_request_error] hook can recover from a timeout of a non-streamed request, like from any other failed request. A timeout of a single attempt, raised by the provider client or transport and controlled by `timeout`, is a different error and is never reported as `ModelRequestTimeout`.

- **Streaming.** The deadline is fixed when the request is made and covers reading the stream until its last chunk, so the time your code takes to consume the events counts towards it: a consumer that is still reading when the deadline passes gets `ModelRequestTimeout` from the stream. What has been streamed so far is kept in the message history as an `'interrupted'` response. Once the last chunk has been read, the deadline no longer applies. This includes the streaming `run()` does behind the scenes, for example with an [event stream handler](agent.md#streaming-all-events).
- **Fallback.** The [`ModelFallback`](capabilities/model-fallback.md) capability and a [`FallbackModel`](models/overview.md#fallback-model) give each model they try a fresh deadline, and their default `fallback_on` moves on to the next model when one runs out. Each attempt that ran out is recorded in the response's [`failed_attempts`][pydantic_ai.messages.ModelResponse.failed_attempts]. If the model it picked pauses its response, the continuation is still the same request to that model and keeps its deadline, while a later run that resumes the paused response from message history starts a fresh one. A model's own `settings` can set a different `request_timeout` for it, which applies only when neither the agent nor the run sets one, as those take precedence. Once a streamed response has started, neither falls back any more, so running out while it's being read raises `ModelRequestTimeout`.
- **Durable execution.** On [Temporal](harness/temporal.md), the deadline runs on the workflow's clock, as a durable timer. When it passes, the model request activity is cancelled, which also ends its activity retries, and `ModelRequestTimeout` is raised in the workflow. With `ModelFallback`, each model it tries is a request of its own, in an activity of its own, with its own deadline. A `FallbackModel` runs inside one activity, along with the deadlines it gives each model. Each segment of a paused response is a separate activity, and the deadline of the model it picked carries over from one to the next as a wall-clock timestamp, so it still covers the whole continuation. On [DBOS](harness/dbos.md) and [Prefect](harness/prefect.md), a `FallbackModel`'s deadlines carry over between steps the same way. Otherwise the deadline runs on the process's clock, around the model request step, and a workflow that is recovered after a crash starts a fresh one.
- **Run timeouts.** `timeout=` on a run method [bounds the whole run](#bounding-a-whole-run), including its model requests, so both deadlines apply to a request and the earlier one wins. If the run's deadline passes first, the request is cancelled along with the rest of the run, which raises [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut] rather than `ModelRequestTimeout`, and neither `ModelFallback` nor a `FallbackModel` falls back.
- **Direct requests.** [`model_request()`][pydantic_ai.direct.model_request] and [`model_request_stream()`][pydantic_ai.direct.model_request_stream] apply it too.
- **Batching.** Under [`BatchModelRequests`](batch.md#request-timeouts), the deadline covers the whole wait, from when the request is queued until its batch result arrives. [`model_request_batch()`][pydantic_ai.direct.model_request_batch] refuses it.
- **Worker threads.** [Bedrock](models/bedrock.md#concurrent-requests) makes its requests in AnyIO worker threads, which it shares with sync tools, 40 at a time by default. The deadline covers the wait for a free thread, as `first_event_timeout` does, so once they're all taken a healthy request can run out of time.

## Waiting for the first event

`request_timeout` has to be long enough for your longest healthy response, so it can't also give up quickly on a provider that accepts a request and then takes far longer than usual to start answering. `first_event_timeout` bounds just that wait: from when a streamed request is made until its first event, a part starting or a delta of one, thinking included. Once output has started, it no longer applies, so a long chain of reasoning, or a long pause in the middle of one, runs on.

Say your primary model usually starts streaming within 2 seconds, but during a provider degradation the first token can take 45 seconds, long after your users have given up. Giving it 20 seconds to start, and falling back to another provider when it doesn't, looks like this:

```py {title="first_event_timeout.py"}
from pydantic_ai import Agent
from pydantic_ai.models.fallback import FallbackModel

agent = Agent(
    FallbackModel('{{ anthropic:medium }}', '{{ openai:medium }}'),
    model_settings={
        'first_event_timeout': 20,  # (1)!
        'request_timeout': 600,  # (2)!
    },
)


async def main():
    async with agent.run_stream('What is the capital of France?') as result:
        print(await result.get_output())
        #> The capital of France is Paris.
```

1. If the primary hasn't produced any output 20 seconds after the request was made, the request is cancelled and the fallback model gets its turn, with 20 seconds of its own.
2. Once a model has started, its response can take up to 10 minutes in total.

When the deadline passes, the request is cancelled and [`ModelRequestTimeout`][pydantic_ai.exceptions.ModelRequestTimeout] is raised, with its [`setting`][pydantic_ai.exceptions.ModelRequestTimeout.setting] set to `'first_event_timeout'`. A plain agent without a fallback gets this error too, wherever its stream is consumed.

- **What counts as the first event.** Only output counts: a provider event that carries none, like OpenAI's `response.created`, which acknowledges a Responses API request right away, doesn't.
- **What it covers.** Like `request_timeout`, every attempt the provider SDK and [HTTP transport](retries.md#transport-retries) make and the backoff between them, and the continuations of a response the provider paused or [runs in the background](models/openai.md#background-mode), until one of them produces output. A later run that resumes a paused response from message history starts a fresh deadline.
- **Only streamed requests.** A request is streamed whenever something consumes the run's events, such as [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] or an [event stream handler](agent.md#streaming-all-events). On a non-streamed request the first output arrives with the whole response, so the setting has no effect there: use `request_timeout` instead.
- **Fallback.** Nothing has reached the consumer yet when the deadline passes, so a [`FallbackModel`](models/overview.md#fallback-model) and the [`ModelFallback`](capabilities/model-fallback.md) capability fall back on it by default, and give each model they try a fresh deadline. A model's own `settings` can set a different `first_event_timeout` for it, which applies only when neither the agent nor the run sets one, as those take precedence.
- **With `request_timeout`.** Both apply until the first event, and whichever passes first raises; after it, only `request_timeout` does.
- **Durable execution.** A streamed request runs inside a durable unit, such as a Temporal activity, which consumes the stream and hands the workflow the final response. So the deadline is enforced inside the unit, on the process's clock. A [`FallbackModel`](models/overview.md#fallback-model) runs inside the unit too, so it falls back there as usual. Otherwise the unit fails with `ModelRequestTimeout`. On Temporal, it's in [`non_retryable_model_errors`](harness/temporal.md#activity-retries) by default, so the activity isn't retried and the [`ModelFallback`](capabilities/model-fallback.md) capability, which falls back in workflow code, moves on to the next model straight away, or the request fails. On DBOS and Prefect, it's retried according to the step's or task's retry policy, which doesn't retry by default. Each segment of a paused response is a separate unit, and the deadline carries over from one to the next as a wall-clock timestamp until the response has produced output.

## Bounding a whole run

Pass `timeout=` (in seconds) to [`run()`][pydantic_ai.agent.AbstractAgent.run], [`run_sync()`][pydantic_ai.agent.AbstractAgent.run_sync], [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream], [`run_stream_sync()`][pydantic_ai.agent.AbstractAgent.run_stream_sync], [`run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events] or [`iter()`][pydantic_ai.agent.Agent.iter] to bound everything the run does: every model request, tool call and hook, and, for the streaming methods, the time you spend consuming the stream. When the time is up, the run is [cancelled](agent.md#cancelling-a-run) the same way as with [`CancellationToken`][pydantic_ai.CancellationToken]: the in-flight model request or stream is closed, running tool calls are cancelled, and the run raises [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut] with everything it completed:

```python {title="run_timeout.py"}
from pydantic_ai import Agent, RunTimedOut

agent = Agent('{{ openai:medium }}')


async def main():
    try:
        result = await agent.run('What is the capital of France?', timeout=30)
    except RunTimedOut as exc:
        history = exc.all_messages()  # (1)!
        print(f'Timed out with {len(history)} messages to resume from')
        return
    print(result.output)
    #> The capital of France is Paris.
```

1. [`all_messages()`][pydantic_ai.exceptions.RunCancelled.all_messages] includes the completed tool results and the partial response of an interrupted stream. Pass it as `message_history` to a new run to resume.

To bound every run of an agent, pass `timeout=` to the [`Agent`][pydantic_ai.agent.Agent] constructor. A run method's own `timeout=` replaces it for that run, whether it is shorter or longer.

`RunTimedOut` subclasses [`RunCancelled`][pydantic_ai.exceptions.RunCancelled], so `except RunCancelled` handles every way a run can be stopped on purpose. It also subclasses `TimeoutError`, the error `asyncio.timeout()` raises. Unlike `asyncio.timeout()`, it doesn't need the run's state recovered from the exception chain, and the deadline is visible inside the run:

- [`RunContext.deadline`][pydantic_ai.tools.RunContext.deadline] is the time the run has to finish by, in UTC, and [`RunContext.remaining_time()`][pydantic_ai.tools.RunContext.remaining_time] returns the seconds left, so a tool can size its own work or timeouts to fit.
- An agent run from a tool, as in [agent delegation](multi-agent-applications.md#agent-delegation), inherits the deadline. Its own `timeout=` can make it earlier, but not later. When the shared deadline passes, the parent raises `RunTimedOut`; a sub-agent's own, shorter timeout fails just the delegate tool, like a sub-agent [cancelling itself](agent.md#cancellation-and-sub-agents).
- Running out of time is cancellation, not a model error, so neither [`ModelFallback`](capabilities/model-fallback.md) nor a [`FallbackModel`](models/overview.md#fallback-model) falls back on it. To give up on one slow model request and fall back while the run goes on, use [`request_timeout`](#model-request-deadlines) too: whichever deadline passes first applies.
- The deadline is enforced with a timer on the asyncio event loop, so under another async backend, such as Trio, `timeout=` raises a [`UserError`][pydantic_ai.exceptions.UserError] before the run starts.

```python {title="run_timeout_delegation.py"}
from pydantic_ai import Agent, RunContext

research_agent = Agent('{{ openai:medium }}')
agent = Agent('{{ openai:medium }}')


@agent.tool
async def research(ctx: RunContext, topic: str) -> str:
    remaining = ctx.remaining_time()
    if remaining is not None and remaining < 10:
        return 'Not enough time left to research this topic.'
    result = await research_agent.run(topic)  # (1)!
    return result.output
```

1. The sub-agent run stops at the same deadline as the run that called this tool.

The [UI adapters](ui/overview.md)' [`run_stream()`][pydantic_ai.ui.UIAdapter.run_stream], [`run_stream_native()`][pydantic_ai.ui.UIAdapter.run_stream_native] and [`dispatch_request()`][pydantic_ai.ui.UIAdapter.dispatch_request] take `timeout=` too. `run_stream()` and `dispatch_request()` report a run that runs out of time to the client the same way as a first-party cancellation (see [Vercel AI](ui/vercel-ai.md#cancellation) and [AG-UI](ui/ag-ui.md#usage)), and pass the `RunTimedOut` to their `on_cancel` callback. `run_stream_native()` raises it.

Under [durable execution](durable_execution/overview.md), the deadline is stored as wall-clock time, so a run that's replayed or recovered keeps the deadline it started with. The `TemporalDurability`, `DBOSDurability`, `PrefectDurability` and `HatchetDurability` capabilities take care of this; the deprecated wrapper agents reject `timeout=`. See the notes for [Temporal](harness/temporal.md#run-timeouts), [DBOS](harness/dbos.md#run-timeouts), [Prefect](harness/prefect.md#run-timeouts) and [Hatchet](durable_execution/hatchet.md#run-timeouts).

## Ending a run from inside a tool

What a tool raises decides whether the run continues, and what the model gets to see:

| Raise | Run continues? | The model sees |
|---|---|---|
| [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] | Yes | A [retried tool result](retries.md#tool-retries) asking it to correct the call — consumes that tool's retry budget |
| [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] | Yes | A [failed tool result](tools-advanced.md#tool-failed) to adapt to — does not consume the retry budget |
| [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] / [`CallDeferred`][pydantic_ai.exceptions.CallDeferred] | Ends the run with a [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] output, unless a [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] handler resolves the call inline | Nothing yet — see [Deferred Tools](deferred-tools.md) |
| Any other exception | No | By default nothing — it propagates out of `agent.run()`. A [capability](capabilities/overview.md) implementing `on_tool_execute_error` sees it first and can return a replacement tool result or raise `ModelRetry`, letting the run continue |

The deferred row reads differently inside a [realtime session](realtime/overview.md), which has no way to pause: a live conversation can't wait for an out-of-band result. A `HandleDeferredToolCalls` handler still gets the chance to resolve the call inline, but where a run would end with a `DeferredToolRequests` output, a session instead answers the model with an explanation that the tool can't complete during the session, and keeps going. See [Deferred and approval-required tools](realtime/tools.md#deferred-and-approval-required-tools). The last row reads differently there too: a session answers the model with a generic failure, never the exception's message, and keeps going, while the exception is still raised to you. See [Function tools](realtime/tools.md#function-tools).

A tool can also end the run without raising, by calling [`RunContext.cancel()`][pydantic_ai.tools.RunContext.cancel] — the run ends with [`RunCancelled`][pydantic_ai.exceptions.RunCancelled] and the tool's return value is discarded. See [Cancelling the Run from a Tool](tools-advanced.md#cancelling-the-run-from-a-tool).

There is no exception that ends a run early with a *successful* output. To let a tool finish the run with a value, make that value the run's output: give the agent an [output tool](output.md#tool-output) the model can call, or an [output function](output.md#output-functions) that produces the result.
