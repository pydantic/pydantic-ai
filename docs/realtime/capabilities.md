---
description: "See which Pydantic AI capabilities and hooks run in a realtime voice session, which do not, and how tools and hooks reach the live session through RunContext."
---

# Capabilities and hooks

A [capability](../capabilities/overview.md) attached to the agent or passed to
`realtime(capabilities=...)` participates in a realtime session where its lifecycle maps onto a
persistent connection. [Third-party capabilities](../capabilities/overview.md#third-party-capabilities)
load exactly the same way as in a regular run; nothing realtime-specific is required of them.

## Capability stages in a session

| Capability stage | Session behavior |
| --- | --- |
| `for_agent`, `for_run`, `get_instructions` | Runs during setup; instructions are resolved at connect and [again before each model turn](#instructions-that-change). |
| `get_toolset`, `get_wrapper_toolset`, `prepare_tools` | Contributes, wraps, and prepares local tools before connecting. |
| `get_native_tools` | Contributes native tools before connecting; a dynamic native-tool function is resolved once against the connect-time context. |
| `process_history` | Runs over the seeded history before connecting, then after each exchange and as the session closes; see [processing history](#processing-seeded-history). |
| Tool validation/execution hooks | Runs around each local function-tool call. |
| `handle_deferred_tool_calls` | Resolves deferred requests inline; see [deferred and approval-required tools](tools.md#deferred-and-approval-required-tools). |
| Graph node, other model-request, `get_wrapper_model`, `compact_history`, and output-processing hooks | Do not run; no agent graph, model request, or output-processing stage exists. |

All regular [tool validation](../hooks.md#tool-validation-hooks) and
[tool execution](../hooks.md#tool-execution-hooks) hooks — `before`, `after`, `wrap`, and `on_error`
for both stages — run around every local function-tool call exactly as in a standard run, retries
and all. What does not run is anything tied to the request-response graph:
[node hooks](../hooks.md#node-hooks), [model request hooks](../hooks.md#model-request-hooks) such as
`before_model_request`, and [output validation](../hooks.md#output-validation-hooks) and
[output processing](../hooks.md#output-processing-hooks) hooks — a session has no graph nodes, no
per-request boundary, and no output stage.

Opening a session emits a `UserWarning` for each capability that implements any of those hooks,
naming the capability and its hooks, since what it does there won't happen in the session — for
example, [`ReinjectSystemPrompt`][pydantic_ai.capabilities.ReinjectSystemPrompt] works through
`before_model_request`. A [`Hooks`][pydantic_ai.capabilities.Hooks] capability warns only for the
hooks it registers. Built-ins whose behavior the session provides another way, such as
[`Instrumentation`][pydantic_ai.capabilities.Instrumentation], don't warn.

## Run hooks

`before_run`, `after_run`, `wrap_run`, and `on_run_error` [run hooks](../hooks.md#run-hooks) run
once around the session — a realtime session is a run — with the same close-boundary recovery and
result-transformation semantics as [`iter()`][pydantic_ai.agent.AbstractAgent.iter].

## The event stream

`wrap_run_event_stream` wraps the consumer-facing session iterator. It can observe or transform
shared [`AgentStreamEvent`][pydantic_ai.messages.AgentStreamEvent] members and realtime-only
[`RealtimeSessionEvent`][pydantic_ai.messages.RealtimeSessionEvent] members (see the
[event reference](events.md)) without changing history or tool execution. There is no
`event_stream_handler` parameter on `realtime()`; a handler-style consumer is attached with the
[`ProcessEventStream`][pydantic_ai.capabilities.ProcessEventStream] capability, which works through
this same stream.

[Custom events](../agent.md#custom-events) and [capability events](../capabilities/overview.md#capability-events)
emitted with [`ctx.emit()`][pydantic_ai.tools.RunContext.emit] from tools and hooks flow through this
stream, and reach `on_event` listeners, as they do in [`iter()`][pydantic_ai.agent.AbstractAgent.iter].
Events emitted before the session connects, from `before_run`, lead the stream; a tool's events land
between its [`FunctionToolCallEvent`][pydantic_ai.messages.FunctionToolCallEvent] and
[`FunctionToolResultEvent`][pydantic_ai.messages.FunctionToolResultEvent]. Events emitted from
`after_run` come after the stream has ended, so as in `iter()` they aren't delivered, except to the
listeners of an [immediately dispatched](../capabilities/overview.md#reacting-to-events) event.

## Model settings and `RunContext`

`get_model_settings()` may run during capability setup, but regular model settings do not configure
a realtime model. Pass [`RealtimeModelSettings`][pydantic_ai.realtime.RealtimeModelSettings] through
`realtime(model_settings=...)` instead. Inside session hooks and tools, the
[`RunContext`][pydantic_ai.tools.RunContext] reflects the session:

| `RunContext` field | Value in a realtime session |
| --- | --- |
| [`ctx.model_settings`][pydantic_ai.tools.RunContext.model_settings] | The merged [`RealtimeModelSettings`][pydantic_ai.realtime.RealtimeModelSettings] the session was connected with. |
| [`ctx.realtime`][pydantic_ai.tools.RunContext.realtime] | `True` for the whole run, including `for_run` and instruction functions that run before the connection exists. |
| [`ctx.realtime_session`][pydantic_ai.tools.RunContext.realtime_session] | The live [`RealtimeSession`][pydantic_ai.realtime.RealtimeSession] in tool and `on_event` contexts; `None` in run hooks. |

!!! note
    `ctx.realtime_session` is `None` throughout `wrap_run`, both before and after `handler()`, because
    the hook keeps the context copy captured before the session exists. It is also `None` in
    `before_run` and instruction functions. Use tool hooks or `on_event` when a capability needs the
    live session.

A capability shared with standard runs that must skip token-based work (such as compaction) in a
session can check `isinstance(ctx.model, RealtimeModel)`, using
[`RealtimeModel`][pydantic_ai.realtime.RealtimeModel].

## Instructions that change

As a standard run resolves the agent's [instructions](../agent.md#instructions) before each request, a session
resolves them again after each model response, and before a tool's result asks for the next one, so a change a tool
makes reaches the model before it answers. That covers instruction functions, capability and toolset instructions,
the instructions passed to `realtime()`, and dynamic system prompts registered with
[`on_change='append'`](../agent.md#appending-system-prompt-changes). A text turn sent meanwhile waits for them.

A session can't rewrite the instructions it opened with, so every change is appended, as an
[appending instruction](../agent.md#appending-instruction-changes) change is in a standard run, whatever the
block's `on_change`: the session sends the block's new text as a `<pyai:context>` element naming it, on the channel a
[system prompt sent with `respond=False`](turns.md#system-prompts) uses. For a change to name its block, every
instruction that can change and has an id of its own (a named instruction function, or one contributed by a
capability or toolset with an `id`) is sent inside a `<pyai:context>` element from the start. An unnamed instruction
function can't be named by a change, so if one changes, the session warns once and the model keeps the text the
session opened with: give it a `name`.

```python {title="realtime_instruction_changes.py"}
from dataclasses import dataclass

from pydantic_ai import Agent, RunContext


@dataclass
class Call:
    verified: bool = False


agent = Agent(deps_type=Call, instructions='You are a support agent for Acme Telecom.')


@agent.instructions(name='caller')
def caller_status(ctx: RunContext[Call]) -> str:
    if ctx.deps.verified:
        return 'The caller is verified: you may discuss their account.'
    return 'The caller is not verified yet: ask for their PIN before discussing their account.'


@agent.tool
async def verify_pin(ctx: RunContext[Call], pin: str) -> str:
    """Check the caller's PIN."""
    ctx.deps.verified = pin == '1234'
    return 'Verified.' if ctx.deps.verified else 'Wrong PIN.'


async def main():
    async with agent.realtime('{{ openai:realtime }}', deps=Call()).session() as session:
        await session.send('My PIN is 1234. What plan am I on?')
        await session.wait_for_reply()
```

History records each change as the [`InstructionDeltaPart`][pydantic_ai.messages.InstructionDeltaPart] a standard
run records, so a standard run [continuing the conversation](history.md#handing-off-to-a-text-agent) sends its own
current instructions rather than the session's changes. A reconnect that replays the conversation replays each
change where it was sent.

Each provider takes the change on its operator channel (see [system prompts](turns.md#system-prompts)), with these
differences:

- On [GPT-Live](openai.md#how-delegation-works), where the agent's instructions are the backend's, the change is
  appended to the backend's instructions, which only apply to the work it's delegated from then on. To change how
  the voice model speaks, use [`append_voice_instructions()`](openai.md#voice-instructions).
- On [Gemini Live](gemini.md), text sent with a tool's result is invisible to the reply that result asks for, so a
  change a tool makes reaches the model from the turn after.
- On [ElevenLabs Agents](elevenlabs.md#elevenlabs-agents), the change is a contextual update, which the agent
  takes as background information rather than as a change to its prompt.

## Processing history {#processing-seeded-history}

[History processors](../message-history.md#processing-message-history), meaning
[`ProcessHistory`][pydantic_ai.capabilities.ProcessHistory] and any capability's
[`process_history`][pydantic_ai.capabilities.AbstractCapability.process_history] hook, run over a session's history
where a standard run would run them before a model request: once over the history the session is
[seeded](history.md#seeding-a-session) with, before it connects, then again after each exchange, and a last time as
the session closes. So a filter or redaction that a standard run applies also applies to what the provider is seeded
with, and to the history the session hands back:

```python {title="realtime_seeded_history.py"}
import re
from dataclasses import replace

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.capabilities import ProcessHistory

CARD_NUMBER = re.compile(r'\b(?:\d[ -]?){13,16}\b')


def redact(message: ModelMessage) -> ModelMessage:
    if not isinstance(message, ModelRequest):
        return message
    parts = [
        replace(part, content=CARD_NUMBER.sub('[card number]', part.content))
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
        else part
        for part in message.parts
    ]
    return replace(message, parts=parts)


def redact_card_numbers(messages: list[ModelMessage]) -> list[ModelMessage]:
    return [redact(message) for message in messages]


agent = Agent(instructions='You are a helpful voice assistant.', capabilities=[ProcessHistory(redact_card_numbers)])


async def main():
    history = [
        ModelRequest.user_text_prompt('My card number is 4242 4242 4242 4242.'),
        ModelResponse(parts=[TextPart('Thanks, I have it.')]),
    ]
    async with agent.realtime('{{ openai:realtime }}', message_history=history).session() as session:
        await session.send('Continue where we left off.')
        await session.wait_for_reply()
```

### Seeded history

Over the seed, the processors run in capability order, inside `wrap_run`, after `before_run` and after the history's
dynamic system prompts are re-evaluated, so they see and can redact the current content. As in a standard run, what
`for_run` and `before_run` hooks change in [`ctx.messages`][pydantic_ai.tools.RunContext.messages] is what the
processors get, and a [deferred](#deferred-capability-loading) processor runs once the seeded history has loaded it.
With no history to seed, they don't run, and a seed they empty opens the session as one
[started without history](history.md#reading-session-history) does, with the agent's system prompts, where a standard
run raises because its processed history can't be empty. If one raises, the session doesn't connect, and the error goes
through `on_run_error`.
Each processor gets the previous one's result as its `messages` argument, but `ctx.messages` is only updated once
they've all run. A processor that reads `ctx.messages` instead of its argument sees the seed before any processor
changed it, where in a standard run it would see the processors' changes so far.

What they return is the session's seed: what the provider is seeded with, the start of
[`all_messages()`][pydantic_ai.realtime.RealtimeSession.all_messages], and what a
[reconnect](lifecycle.md#reconnecting) replays without running them again. The instructions of the capabilities the
seed [loaded](#deferred-capability-loading) are resolved from it. A dynamic system prompt with `on_change='append'`
that a processor changed in the seed is compared with what the processor left, so it's
[delivered again](#instructions-that-change) after the first response, as it resolves.

### What the session records

Once an exchange is over, when [`RealtimeTurnCompleteEvent`][pydantic_ai.realtime.RealtimeTurnCompleteEvent] is
streamed, the processors run again, in the background, over what they returned the last time followed by what the
session recorded since, as a standard run's next request starts from its processed history. They run one at a time,
and the session keeps recording while they do: what it records meanwhile goes to the next run. Each run gets a copy of
the run context whose [`messages`][pydantic_ai.tools.RunContext.messages] is the history it processes. The messages
and their parts are copies, so a processor that sets their fields in place changes what it returns, not what the
session recorded. What the fields hold, such as a tool's return value, isn't copied.

Until a run is done, [`all_messages()`][pydantic_ai.realtime.RealtimeSession.all_messages] returns what the processors
returned the last time, followed by the messages recorded since, as recorded. A tool's
[`ctx.messages`][pydantic_ai.tools.RunContext.messages], the instructions
[resolved before each model turn](#instructions-that-change), and the history a [reconnect](lifecycle.md#reconnecting)
replays read the same history. As the session closes, the processors run over whatever they haven't seen yet, and the
session waits for them, so its [result][pydantic_ai.realtime.RealtimeSession.result] and a
[hand-off to a text agent](history.md#handing-off-to-a-text-agent) get a fully processed history.
[`new_messages()`][pydantic_ai.realtime.RealtimeSession.new_messages] starts at the first message the session recorded,
as a standard run's does, wherever the processors left it.

A reply the user [barges in on](turns.md#barge-in) is usually cut off after its exchange is over, because generation
outruns playback. If the processors passed that reply through, its cut-off copy takes its place in what they returned;
if they rebuilt it, the latest exchange is processed again, with the cut-off copy. The
[instruction changes](#instructions-that-change) the session delivers are recorded in its history too, and a
processor's copy of one is still taken for the change it records: a reconnect replays it as it was sent, and it isn't
delivered again.

The provider's own conversation stays as the model heard it: the processors change the history the session hands
back, not what the model remembers. So a processor that drops the turn that loaded a
[deferred capability](#deferred-capability-loading) doesn't take that capability's tools away mid-session.

If a processor raises after an exchange, its error is raised from `async for`, as a [tool's
failure](lifecycle.md#errors) is, and the session keeps what the processors returned before. They don't run again, as a
standard run doesn't retry a processor that raised. If one raises as the session closes, the error goes through
`on_run_error`, as one before connecting does. A session closed by cancellation stops them rather than running them
again.

### WebRTC signaling

[WebRTC signaling](deployment.md#browser-webrtc-server-sideband) resolves the same configuration a session connects
with, so the processors also run, outside any run, when
[`answer_webrtc_offer()`][pydantic_ai.agent.AgentRealtime.answer_webrtc_offer] seeds the call with the history they
return, and again when the sideband session opens with the same history. Keep them deterministic: on
[GPT-Live](openai.md), which takes its history when the offer starts the call, a sideband whose processed seed
differs from the offer's raises [`UserError`][pydantic_ai.exceptions.UserError], so a processor that summarizes with a
model or depends on the time can't be used there. That check compares the conversation only: the seed's standing
system prompt goes to GPT-Live as the session's instructions, so a processor that changes it differently for the
offer and the sideband isn't caught. Since the offer starts the call, a redaction has to apply when the offer is
answered, including one that depends on state a `before_run` hook sets, which signaling doesn't run.

## Deferred capability loading

Deferred capabilities load in a session much as they do in a regular run: the capability
catalog is part of the session's instructions, and the model calls the `load_capability` tool. A
session can't state the loaded capability's instructions in the system voice the way a regular run does,
so the tool returns them as its result, which works on every provider. When a session is
[seeded](history.md#seeding-a-session) with the history of a regular run that loaded a capability, the
session's instructions include that capability's instructions instead.

A capability that contributes tools also has to give the model those tools mid-conversation. On a
model whose [profile](overview.md#provider-support) sets
[`supports_tool_updates`][pydantic_ai.realtime.RealtimeModelProfile.supports_tool_updates] (OpenAI
`gpt-realtime`, GPT-Live, Azure OpenAI, and xAI), the session sends the provider the capability's tools
ahead of the load's result, in the same send, so the model can call them from its next response.
History records the reveal as a [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart],
as a regular run does, so a regular run continuing the session's history has the same tools, and a
reconnect sends them again. The same goes for a `defer_loading=True` tool that
[tool search](tools.md#tools-revealed-mid-session) finds.

Other models (Gemini Live, Eleven Realtime, and ElevenLabs Agents) keep the tools the session opened
with, so opening a session there with a `defer_loading=True` capability that contributes tools raises
[`UserError`][pydantic_ai.exceptions.UserError] before connecting, since accepting it would silently
provide less than requested. A capability the [seeded](history.md#seeding-a-session) history already
loaded is exempt on every model: its tools are sent when the session opens. No model turns on a native
tool mid-session, so a `defer_loading=True` capability that contributes native tools raises
everywhere.

Loading a capability from code with
[`ctx.load_capability()`][pydantic_ai.tools.RunContext.load_capability] isn't supported in a
session: it raises [`UserError`][pydantic_ai.exceptions.UserError] (see
[Loading a capability from code](../capabilities/on-demand.md#loading-from-code)).
