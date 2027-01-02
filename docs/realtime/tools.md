---
description: "Give Pydantic AI realtime voice agents tools that run on your backend, with argument validation, retries, concurrent execution and recorded tool-call messages."
---

# Tools

[Tools](../tools.md) registered on an agent are offered to the realtime model and execute on your
backend. The session validates arguments, applies retries, runs tools concurrently, returns results
to the provider, and records ordinary tool-call messages for later handoff. Capability hooks around
tool calls are covered in [Capabilities and hooks](capabilities.md).

## Function tools

When a model calls a tool, the session emits
[`FunctionToolCallEvent`][pydantic_ai.messages.FunctionToolCallEvent], runs the tool, returns the
result, and emits [`FunctionToolResultEvent`][pydantic_ai.messages.FunctionToolResultEvent]. Parse
failures and [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] answer the call with a
[`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart] carrying `outcome='retried'`, matching a
standard agent run, and [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] answers it with its own message as an
`outcome='failed'` result ([details](../tools-advanced.md#tool-failed)). When a tool raises any other unhandled
exception, the model is told the call failed: the call's result is
`{"error":"The tool raised an unhandled error."}`, never the exception's message, and the model answers it, so
[`wait_for_reply()`][pydantic_ai.realtime.RealtimeSession.wait_for_reply] returns, and
[`RealtimeTurnCompleteEvent`][pydantic_ai.realtime.RealtimeTurnCompleteEvent] arrives, once that answer ends.
The exception is raised to you as well. While the event stream is being iterated, it is raised from `async for`, and
the session goes on receiving: a consumer that catches it and iterates again keeps a working session, and a reply
asked for afterwards is answered as usual. Otherwise the session stops receiving, the audio and transcript views
end, and the exception is raised when the session closes. If the receive side has already ended, an outbound session
method raises the failure instead; it is delivered only once.
A tool that raised is recorded with `outcome='failed'`, so the settled history can be passed to
[`Agent.run(message_history=...)`][pydantic_ai.agent.AbstractAgent.run].
To give the model something better to go on than the generic failure, raise `ToolFailed` from the tool, or use the
general [`on_tool_execute_error`][pydantic_ai.capabilities.AbstractCapability.on_tool_execute_error] capability hook,
which also applies in realtime and can turn an exception into a replacement result or `ModelRetry`.

A tool that returned is recorded with what it returned, and gets its `FunctionToolResultEvent`, even when its result
can't be delivered: the link drops as the result, or what goes out ahead of it, is sent, or the result would ask for
a request past a [usage limit](../agent.md#usage-limits), in which case nothing is sent. No failure is sent in its
place, the exception is raised to you, and as the model never gets the result, the exchange the call was part of ends
with a `RealtimeTurnCompleteEvent` after the exception (see [the turn boundary](events.md#the-turn-boundary)), as it
does when a failed tool's result can't be sent.

Tool return values reach the model exactly as in a
[standard run](../tools-advanced.md#advanced-tool-returns): the model receives the string rendering
of the return value — plus, where the provider supports it, multimodal content attached via
[`ToolReturn`][pydantic_ai.messages.ToolReturn]'s `content` — while local history keeps the full
structured [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart] with its `return_value`,
`content`, and `metadata`. Attached content is delivered for real or refused loudly — never
silently degraded: OpenAI and Azure OpenAI deliver it as a follow-up user message (GPT-Live to its
delegated backend, which also takes documents), and Gemini Live inside the tool result, as a standard
Gemini 3 request does. Media the model can't carry raises [`UserError`][pydantic_ai.exceptions.UserError]
before anything is sent.
A session refuses a capability below full [authority](../capabilities/custom.md) that contributes tools, raising [`UserError`][pydantic_ai.exceptions.UserError] when it opens or failing the model's `load_capability` call, since it can't offer their [gate tool](../toolsets.md#definition-authority) yet ([#14458](https://github.com/pydantic/pydantic-ai/issues/14458)). Content attributed to such a capability through a nested call is held to its authority as in a standard run: it's recorded as that capability's data and sent in a `<pyai:data capability="<id>">` frame behind a `<system>`-tagged note naming the capability, rendered for the live channel as [Framework frames and content fidelity](../message-history.md#framework-frames-and-content-fidelity) describes.
If the provider cancels an in-flight call, Pydantic AI cancels the task
and records a synthetic cancellation result locally without sending that result back to the
provider.

### Restricting the available tools

The [`tool_choice`](../tools-advanced.md#tool-choice) setting in
[`RealtimeModelSettings`][pydantic_ai.realtime.RealtimeModelSettings] is resolved as it is for a
standard run, but applied once, when the session is created, and it then holds for every response.
`'auto'` and `'none'` work as usual, and
[`ToolOrOutput(function_tools=[...])`][pydantic_ai.settings.ToolOrOutput] limits the model to the
named tools while leaving it free to answer:

```python
from pydantic_ai.realtime import RealtimeModelSettings
from pydantic_ai.settings import ToolOrOutput

settings = RealtimeModelSettings(tool_choice=ToolOrOutput(function_tools=['get_weather']))
```

A choice that forces a tool call — `'required'` or a list of tool names — raises a
[`UserError`][pydantic_ai.exceptions.UserError] before connecting, on every provider. Applied to every
response, including the one after a tool result, it would never let the model answer: it would keep
calling tools until a [usage limit](../agent.md#usage-limits) ended the session. Gemini Live has no
tool-choice configuration, so it couldn't force a call at all. On [ElevenLabs Agents](elevenlabs.md#settings), a
restriction narrows the hosted agent's attached tools for the conversation, which needs the agent's
*Tool IDs* override enabled. To choose the tools from the run context, filter them
with a [filtered toolset](../toolsets.md#filtering-tools) or
[`prepare_tools`](../tools-advanced.md#prepare-tools) instead.

### Concurrent tool execution

Every tool runs in the background, so a slow tool does not block session events, other tools, or
turn tracking. [`all_messages()`][pydantic_ai.realtime.RealtimeSession.all_messages] keeps each
result adjacent to its call even when calls finish out of order.

When one response calls several tools, each result goes back to the model as its tool finishes, but the
model is asked to answer only once all of them are in, so it answers them together, once, rather than
answering the first result while its siblings are still running.

On OpenAI, Azure, xAI and Eleven Realtime, a request to answer results that arrives while a response is active is
held until that response completes, and skipped if nothing joined the conversation since the last response was
requested: a response answers the conversation as it stands when it starts, so one with nothing new would only repeat
the last.

Whether the *model* keeps the conversation going while a tool runs — speaking (typically saying
what it's doing) and answering the user before the result is back — depends on the model. Its
profile's [`async_tool_call_mode`][pydantic_ai.realtime.RealtimeModelProfile.async_tool_call_mode]
says which:

| Mode | Models | Tool calls |
| --- | --- | --- |
| `'always'` | OpenAI (GPT-Live and gpt-realtime), Azure OpenAI, xAI, `gemini-3.8-live-extended-thinking` | The model keeps talking; there's no mode that waits |
| `'optional'` | Gemini native-audio models, `gemini-3.8-live`, `gemini-4-live` | The model waits for the result, unless the session asks otherwise |
| `'never'` | Other Gemini Live models, ElevenLabs Agents, Fish Audio Agents | The model waits for the result |

On an `'optional'` model, set the shared
[`async_tool_calls`][pydantic_ai.realtime.RealtimeModelSettings.async_tool_calls] setting to `True` to
have it keep talking. The setting doesn't change what an `'always'` or `'never'` model does, so a
cross-provider app can set it once for every model: it takes effect wherever the model offers the
choice, and is ignored elsewhere.

```python
from pydantic_ai import Agent
from pydantic_ai.realtime import RealtimeModelSettings

agent = Agent(instructions='Look up orders with the tool, and keep the caller company while it runs.')
realtime = agent.realtime(
    '{{ google:realtime }}', model_settings=RealtimeModelSettings(async_tool_calls=True)
)
```

Async tool calls pay off for tools that take a noticeable moment. With a fast tool, the result can
arrive just as the model starts speaking, cutting that reply short. See
[Asynchronous tool calls](gemini.md#asynchronous-tool-calls) for how Gemini runs them. To make only
your slow tools asynchronous, mark them as [long-running](#long-running-tools) instead.

### Long-running tools

Mark a tool that typically takes seconds or more with
[`long_running=True`][pydantic_ai.tools.ToolAnnotations.long_running] (one of its
[behavior annotations](../tools.md#behavior-annotations)), and the session keeps the conversation going
while it runs, in the way each provider supports:

```python {title="realtime_long_running_tool.py"}
from pydantic_ai import Agent, ToolAnnotations

agent = Agent(instructions='Help the caller book flights.')


@agent.tool_plain(annotations=ToolAnnotations(long_running=True))
async def search_flights(origin: str, destination: str) -> str:
    """Search the flights between two airports."""
    return f'3 flights from {origin} to {destination}'
```

| Provider | What `long_running=True` does |
| --- | --- |
| OpenAI, Azure OpenAI (including Voice Live), xAI, Eleven Realtime | A line after the instructions names the long-running tools, and asks the model to say one short sentence before calling one of them and to call the others without announcing them. It's a hint the model may not follow: see the [OpenAI](openai.md#gpt-realtime-provider-specific-quirks) and [xAI](xai.md#provider-specific-quirks) quirks |
| Gemini Live models where [asynchronous tool calls](gemini.md#asynchronous-tool-calls) are optional | The tool is declared `NON_BLOCKING`, so the model keeps talking while it runs and its result cuts in when it's ready, while the other tools still wait for their results. An explicit `async_tool_calls=False` keeps every tool blocking. See [Asynchronous tool calls](gemini.md#asynchronous-tool-calls) |
| ElevenLabs Agents | With [tool sync](elevenlabs.md#settings) on, the synced tool's pre-tool speech is set to `force`, unless it was set to anything but the default on the ElevenLabs side |
| OpenAI GPT-Live, other Gemini Live models | Nothing: GPT-Live's voice model keeps talking while its backend runs tools, and the other Gemini Live models either run every call [asynchronously](gemini.md#asynchronous-tool-calls) already or always wait for a tool's result |

A tool that leaves `long_running` unset, or sets it to `False`, runs exactly as it would without it. On ElevenLabs Agents, a `force` that an earlier sync set stays until it's reset on the ElevenLabs side (see [tool sync](elevenlabs.md#settings)).
The instruction line names the tools the session opens with, so a long-running tool
[revealed later in the session](#tools-revealed-mid-session) isn't in it.

## Native tools

Provider-native tools execute server-side. Add them through high-level capabilities such as
[`WebSearch`][pydantic_ai.capabilities.WebSearch] and
[`WebFetch`][pydantic_ai.capabilities.WebFetch], or through
[`NativeTool`][pydantic_ai.capabilities.NativeTool]. Each model's
[`supported_native_tools`][pydantic_ai.realtime.RealtimeModelProfile.supported_native_tools] profile
is the source of truth.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import WebSearch
from pydantic_ai.messages import NativeToolReturnPart, PartEndEvent
from pydantic_ai.realtime import RealtimeTurnCompleteEvent

agent = Agent(instructions='Answer questions, searching the web when useful.')


async def main():
    async with agent.realtime(
        '{{ google:realtime }}',
        capabilities=[WebSearch()],
    ).session() as session:
        await session.send("What's the latest Pydantic AI release?")
        async for event in session:
            if isinstance(event, PartEndEvent) and isinstance(event.part, NativeToolReturnPart):
                print(event.part.content)
            if isinstance(event, RealtimeTurnCompleteEvent):
                break  # keep listening in a real call; we stop after one reply
```

An unsupported native tool with a configured local fallback is replaced before connection. Without
a fallback, opening the session raises [`UserError`][pydantic_ai.exceptions.UserError]. Provider and
model-specific combinations—including Gemini grounding and URL context—are canonical on the [Gemini provider page](gemini.md#native-tools).

## Deferred and approval-required tools

**Approval-gated tools need a
[`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] handler; without one
the call is refused every time.** A standard run can end with a
[`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] output and resume once a human
answers (see [Deferred Tools](../deferred-tools.md)), but a live conversation has nowhere to pause:
with no handler, the model is told the tool cannot complete during a realtime session, and the tool
never runs.

The handler resolves each call inline: approve it (the tool then runs and returns normally), deny it
(recorded with `outcome='denied'`), substitute a result, or request a retry. As in a standard run, an
approved call counts toward a [`tool_calls_limit`](../agent.md#usage-limits) and a denied one doesn't.
A call approved past the limit doesn't run: it's recorded with `outcome='interrupted'` and the session
raises [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded]. This handler approves
small refunds from policy and denies the rest:

```python
from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, ToolDenied
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.tools import RunContext

agent = Agent(instructions='You are a customer support voice assistant.')


@agent.tool_plain(requires_approval=True)
def issue_refund(order_id: str, amount: float) -> str:
    return f'Refunded ${amount:.2f} for order {order_id}.'


async def refund_policy(
    ctx: RunContext, requests: DeferredToolRequests
) -> DeferredToolResults:
    results = DeferredToolResults()
    for call in requests.approvals:
        if call.args_as_dict().get('amount', 0) <= 100:
            results.approvals[call.tool_call_id] = True
        else:
            results.approvals[call.tool_call_id] = ToolDenied(
                'Refunds over $100 need a human; offer to connect one.'
            )
    return results


async def main():
    async with agent.realtime(
        '{{ openai:realtime }}',
        capabilities=[HandleDeferredToolCalls(handler=refund_policy)],
    ).session():
        ...
```

This applies to both ways a call is deferred — raising
[`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] or
[`CallDeferred`][pydantic_ai.exceptions.CallDeferred] from the tool, and declaring it up front with
[`requires_approval=True`](../deferred-tools.md#human-in-the-loop-tool-approval) or an
[external toolset](../toolsets.md#external-toolset). An approval-gated
tool is still advertised to the model, exactly as in a standard run; calling it opens the approval
flow rather than running the tool.

!!! warning "A slow handler is a pending tool call"
    The handler runs as a background task like the tool itself, so it never blocks the session's
    events, and it can take as long as it needs, for example awaiting an answer from a person through
    your own UI. What the *conversation* does in the meantime depends on the model's
    [async tool call mode](#concurrent-tool-execution). A model that keeps talking carries on, and may
    tell the user the action is done before it is, so tell it in the instructions to wait for the
    result before confirming. A model that waits holds its turn, so a slow handler reads as assistant
    silence, and on Gemini the user speaking into that gap cancels the pending call outright (recorded
    as [a synthetic cancellation](#function-tools)).

As in a standard run, a deferred call emits a
[`DeferredToolRequestsEvent`][pydantic_ai.messages.DeferredToolRequestsEvent] *before* the handler
runs, and a [`DeferredToolResultsEvent`][pydantic_ai.messages.DeferredToolResultsEvent] once it has
resolved the call. A consumer can therefore relay the pending request, for example to the person a
handler is waiting on, while the handler is still deciding. If nothing resolves the call — no
handler is installed, or it declines — no results event follows and the call is refused as
described above.

What a session can't do is pause and return a `DeferredToolRequests` output for an out-of-band
result, as a standard run does
([#7301](https://github.com/pydantic/pydantic-ai/issues/7301)). Resolve the request during the call,
from policy or by asking a person from inside the handler, or move that workflow to a standard agent
run.

## Tools revealed mid-session

A tool registered with `defer_loading=True` is hidden until [tool search](../tools-advanced.md#tool-search)
reveals it, and a tool can reveal others by returning [`ToolReturn.tools`][pydantic_ai.messages.ToolReturn],
as in a standard run. On a model that takes new tools mid-session, the session sends the provider the
revealed tools ahead of the result that reveals them, so the model can call them from its next response.
Loading a [deferred capability](capabilities.md#deferred-capability-loading) reveals its tools the same
way, and that page lists the models that take new tools.

A model that keeps the tools the session opened with can't be given a hidden tool later, so opening a
session there with a `defer_loading=True` tool raises [`UserError`][pydantic_ai.exceptions.UserError] before
connecting, unless the [seeded](history.md#seeding-a-session) history already revealed it. A tool that only
appears after the session opens, such as from a [dynamically built toolset](../toolsets.md#dynamically-building-a-toolset), can still be
revealed there; the session then warns that the model can't call it.

The tools change mid-session only by a reveal: a dynamic toolset or `prepare_tools` hook that changes the tools
between turns changes which calls the session accepts, not what the model is offered
([#7251](https://github.com/pydantic/pydantic-ai/issues/7251)).

## Enqueuing prompts

[`RunContext.enqueue()`][pydantic_ai.tools.RunContext.enqueue] — the same mechanism as
[injecting follow-up messages from a tool](../tools.md#injecting-follow-up-messages-from-a-tool) in
a standard run — lets a realtime tool queue text or a
[`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart]. Code driving the session can use
[`RealtimeSession.enqueue()`][pydantic_ai.realtime.RealtimeSession.enqueue] directly, for example to
deliver an out-of-band watchdog instruction:

Delivery is reported as an [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent] on
the session's event stream, matching [standard runs](../message-history.md#injecting-messages-mid-run).

```python
import asyncio

from pydantic_ai import Agent
from pydantic_ai.messages import SystemPromptPart
from pydantic_ai.realtime import RealtimeTurnCompleteEvent

agent = Agent()


async def main():
    async with agent.realtime('{{ openai:realtime }}').session() as session:
        session.enqueue(
            SystemPromptPart(content='A watchdog detected elevated latency. Mention this briefly.'),
            priority='when_idle',
        )
        async for event in session:
            if isinstance(event, RealtimeTurnCompleteEvent):
                break


if __name__ == '__main__':
    asyncio.run(main())
```

The default `priority='asap'` delivers after any active response finishes;
`priority='when_idle'` waits until the model is idle, after all `'asap'` items. Neither priority
interrupts assistant speech. System parts enqueued on their own are delivered and recorded as
[system prompts sent with `send()`](turns.md#system-prompts) are, on each provider's channel for the
operator's own text. Enqueued together with text (a `str` or [`TextContent`][pydantic_ai.messages.TextContent]),
they're joined into one user turn, wrapped in `<system>…</system>` to distinguish them from the person
speaking. Either way, a system part marks where the text came from, not that it should be handled silently:
the model still gets a turn and may reply, call a tool, or move on. To add context without prompting a turn,
use [`send(..., respond=False)`](turns.md#text-turns) instead. Delivered turns with text become ordinary
[`UserPromptPart`][pydantic_ai.messages.UserPromptPart]s in history, as in
[injecting messages mid-run](../message-history.md#injecting-messages-mid-run). A message of user
prompt parts that holds `TextContent` is recorded as those parts, so their metadata, which isn't sent
to the model, stays in history for the code that recognizes it, such as a background task's report.

Until it's delivered, queued content can be [dequeued or given a new priority](../message-history.md#dequeuing-a-message-or-changing-its-priority)
by its `enqueue_id`, with [`RealtimeSession.dequeue()`][pydantic_ai.realtime.RealtimeSession.dequeue] and
[`RealtimeSession.set_enqueue_priority()`][pydantic_ai.realtime.RealtimeSession.set_enqueue_priority].

`enqueue()` does not replace `send()`: it waits for the response in flight to finish, while
[`send()`][pydantic_ai.realtime.RealtimeSession.send] delivers immediately, even while a tool call or
response is in progress. Reach for `enqueue()` for a follow-up that should wait its turn, and for
`send()` to interject into a gap.

Model responses are rejected because the realtime live-input channel can't preserve their
standard-run semantics; multimodal content isn't routed yet
([#7300](https://github.com/pydantic/pydantic-ai/issues/7300)).

## Ending the session from a tool

To hang up from a tool, call [`hang_up()`][pydantic_ai.realtime.RealtimeSession.hang_up] through
[`ctx.realtime_session`][pydantic_ai.tools.RunContext.realtime_session]:

```python
from pydantic_ai import Agent, RunContext

agent = Agent(instructions='When the caller says goodbye, call `hang_up`.')


@agent.tool
async def hang_up(ctx: RunContext) -> None:
    assert ctx.realtime_session is not None
    await ctx.realtime_session.hang_up()
```

`hang_up()` closes the session, like [`close()`][pydantic_ai.realtime.RealtimeSession.close]. On a
[WebRTC sideband](deployment.md#browser-webrtc-server-sideband) it also ends the browser's call,
which `close()` would leave up; on every other session the two are the same.

The session closes cleanly, and `session.result` and its history are settled before the context
exits. The tool does not resume after `hang_up()` or `close()`: there is no provider left to receive its result, so
the call is recorded locally with an interrupted result. The code that owns the `session()` context
does not receive an exception. A concurrent `send_audio()` call consuming a microphone or other
async iterable returns cleanly at the next chunk after the tool closes the session, without sending
that chunk. If the source can stall indefinitely, cancel the task in application code. Sending a
single chunk after close still raises [`UserError`][pydantic_ai.exceptions.UserError].

To abort the run instead, [`ctx.cancel()`](../tools-advanced.md#cancelling-the-run-from-a-tool)
works as in a standard run: the call is likewise recorded as interrupted, and the `session()`
context raises [`RunCancelled`][pydantic_ai.exceptions.RunCancelled] carrying the completed history.

A cancelled session doesn't wait for a synchronous tool. Its thread runs on in the background, the result is
dropped, and side effects can still land, so don't close a resource it uses, such as one in `deps`, until the tool
is done. With `anyio` 4.17 or later, the thread keeps its slot in the worker thread limit until it returns, so tools
that hang can use up the slots other synchronous tools need.

## Delegating work during a call

Realtime models do not provide structured output and can be weaker at complex reasoning than a
frontier text model. Expose a tool that delegates the hard work to a standard
[`Agent`][pydantic_ai.Agent] with an `output_type`:

```python
from pydantic import BaseModel

from pydantic_ai import Agent
from pydantic_ai.realtime import RealtimeTurnCompleteEvent


class Answer(BaseModel):
    summary: str
    confidence: float


supervisor = Agent('{{ openai:medium }}', output_type=Answer)
voice = Agent(instructions='Answer using the `consult` tool, then read the summary aloud.')


@voice.tool_plain
async def consult(question: str) -> str:
    result = await supervisor.run(question)
    return result.output.summary


async def main():
    async with voice.realtime('{{ openai:realtime }}').session() as session:
        await session.send(
            'Which of our three shipping options is cheapest for a 4 kg parcel to Berlin?'
        )
        async for event in session:
            if isinstance(event, RealtimeTurnCompleteEvent):
                break
```

The delegated run executes concurrently, so providers with asynchronous tool calls can keep talking
while analysis runs. To continue the entire conversation after the voice session, see
[History and handoff](history.md#handing-off-to-a-text-agent).

## Edge cases

- A response can speak and then call a tool. Its speech is finalized (and, with output
  transcription on, reaches
  [`stream_transcripts()`][pydantic_ai.realtime.RealtimeSession.stream_transcripts]) before the tool
  body runs, so a "has the agent spoken?" check inside the tool already includes that response's
  speech.
- A tool finishing does not necessarily finish the turn; see the
  [turn boundary](events.md#the-turn-boundary).
- Short tools can make asynchronous Gemini tool calling counterproductive: the result may interrupt
  a reply that barely started. Enable it for tools whose latency would otherwise create dead air.
- Native-tool behavior is model-specific. Check the profile and provider page rather than assuming
  every model from a provider supports the same tools.
