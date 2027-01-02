---
description: "Keep long Pydantic AI conversations within the context window using OpenAI or Anthropic native compaction, or trim and summarize message history on any model."
---

# Compaction

As a conversation grows, its message history can approach the model's context window. *Compaction* keeps it in check by shrinking older messages (trimming, clearing, or summarizing them) while preserving recent context and tool-call integrity. Pydantic AI supports this at several levels: [provider-native compaction APIs](#provider-native-compaction), [model-agnostic history editing](#model-agnostic-compaction) you write yourself, and [Pydantic AI Harness](#pydantic-ai-harness)'s menu of ready-made model-agnostic strategies.

## Provider-native compaction

Some providers expose a built-in compaction API that runs on their side. Pydantic AI wraps these as [capabilities](overview.md):

| Provider | Capability | Details |
|----------|-----------|---------|
| OpenAI Responses API | [`OpenAICompaction`][pydantic_ai.models.openai.OpenAICompaction] | [OpenAI compaction](../models/openai.md#message-compaction) |
| Anthropic | [`AnthropicCompaction`][pydantic_ai.models.anthropic.AnthropicCompaction] | [Anthropic compaction](../models/anthropic.md#message-compaction) |

Each uses the corresponding provider API, so it's only available on that provider, and, by default, compacts when the provider's server-side threshold is crossed ([`OpenAICompaction`'s stateless mode](../models/openai.md#message-compaction) compacts at a trigger of your own). A compaction item is also honored by a provider with the same [canonical system](../message-history.md#sending-history-to-another-provider): an OpenAI compaction item from the Codex backend is sent to the OpenAI API, which continues from it rather than from the full earlier history, and the other way round.

The provider's compaction item is stored as a [`CompactionPart`][pydantic_ai.messages.CompactionPart]: a readable summary in [`content`][pydantic_ai.messages.CompactionPart.content] (Anthropic), the provider's opaque compacted history in [`encrypted_content`][pydantic_ai.messages.CompactionPart.encrypted_content] (OpenAI, and Anthropic's threshold compaction), and what it stands for in [`kind`][pydantic_ai.messages.CompactionPart.kind]: `'summary'`, or `'opaque'` when there's only encrypted content. A history stored before `encrypted_content` was a field, with the payload in `provider_details['encrypted_content']`, loads into the field. `provider_details` still holds a copy under that key, which is deprecated: read `encrypted_content` instead.

A part with neither a summary nor encrypted content is a failed compaction, which Anthropic documents as a no-op: it replaces nothing, so the history before it is still sent. The OpenAI Responses API can only take encrypted content in place of the history, so an OpenAI compaction part with a summary but no encrypted content, which no provider produces, raises a [`UserError`][pydantic_ai.exceptions.UserError] instead of silently sending neither.

A provider's compaction item carries the instructions in force when it was made, so every request after one the model sends restates the current instructions after the turn that follows the item, where they're the latest the model reads; otherwise an instruction changed since can lose to the stale one in the item. It's the same text on each of those requests, so the prompt cache keeps it.

A compaction the provider does on its side arrives in an ordinary response, and the run's messages keep the history before it, which the model leaves out of later requests. Under [durable execution](../durable_execution/overview.md), it's left out of the model activity's or step's input too, so the recorded input doesn't keep growing with it. The history is kept in the input when the request reads it beyond the messages it sends: when it continues a stored response, conversation or message thread (`openai_previous_response_id`, `openai_conversation_id`, `openai_transport='websocket'`, `anthropic_previous_message_id`), when the earlier history holds anything but text, thinking, and function tool calls and results (such as files, native tool calls, tool search or a code execution container), or when a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] candidate from another provider could serve the request.

### Compacting on demand

To compact at a moment you choose, add the [`NativeCompaction`][pydantic_ai.capabilities.NativeCompaction] capability. When compaction is [requested](#requesting-compaction), it calls the [`compact_messages`][pydantic_ai.models.Model.compact_messages] API of the model that will serve the next request: OpenAI's `/responses/compact` endpoint for [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel.compact_messages], on OpenAI and Azure OpenAI, and Anthropic's [on-demand compaction](../models/anthropic.md#compacting-on-demand) for [`AnthropicModel`][pydantic_ai.models.anthropic.AnthropicModel.compact_messages]. For any other model it does nothing, so the next capability with a [`compact_history`](#the-compaction-hook) hook compacts instead:

```python {title="native_compaction.py"}
from typing import Any

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import NativeCompaction

agent = Agent('{{ anthropic:medium }}', capabilities=[NativeCompaction()])


@agent.tool
def compact_conversation(ctx: RunContext[Any], focus: str | None = None) -> str:
    """Compact the conversation before your next turn."""
    ctx.request_compaction(reason='model_requested', focus=focus)
    return 'The conversation will be compacted before your next turn.'
```

The compaction request follows the request about to be sent, so the provider can read the prompt cache the conversation wrote. On Anthropic, it's sent with that request's settings, tools and instructions. On OpenAI, it's sent with the instructions, and, by default only for the model and endpoint that the [`openai_responses_compact_supports_conversation_fields`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_responses_compact_supports_conversation_fields] profile flag names, with the tools, reasoning settings, text verbosity and `parallel_tool_calls` of the request about to be sent. Other models, Azure OpenAI and other OpenAI-compatible endpoints, regional hosts such as `eu.api.openai.com` included, are sent the instructions but none of those four. The flag overrides which models and endpoints get them: `True` sends them to one that takes them, and `False` leaves them out where they're sent by default, which keeps the compaction request's input tokens down at the cost of the cache read.

OpenAI also gets none of the four, whatever the flag says, when:

- the output is sent as a `text.format`, as native and JSON object output are;
- `tool_choice` is anything but `'auto'`, or `openai_reasoning_deadline` is set;
- `extra_body` sets one of the four;
- any tool is other than a function tool or the computer tool, tool search and OpenAI's own MCP tool ([`MCPServerTool`][pydantic_ai.native_tools.MCPServerTool]) included, or is one the conversation's own request would refuse;
- a deferred, revealed or newly added tool would be declared in `tools` unlike in the request about to be sent;
- a `focus` replaces the instructions;
- `openai_native_tools` isn't a list or tuple of plain dicts, or a tool holds a value that isn't plain JSON;
- `thinking` holds an unknown value.

When the history holds a computer call's output, the computer tool alone is still sent in each of these cases.

Even with the four fields, the compaction misses the cache after a change of tools, reasoning effort or text verbosity since the last request. Instructions that compaction places elsewhere than the request does also miss the cache.

The compaction summarizes everything before the turn being answered, which it keeps as it was: the latest request, and the response whose tool calls it answers. The compacted history is the provider's [`CompactionPart`][pydantic_ai.messages.CompactionPart], in the `ModelResponse` it arrived in, followed by that turn. Like any `compact_history` hook, it compacts the history as the request shows it, and the run keeps the persistent originals of the turn it kept; see [request-only changes and compaction](custom.md#request-only-changes-and-compaction). Under [`ModelFallback`](model-fallback.md), it compacts for the model that will serve the request, not the run's model; a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] isn't compacted for, as which of its models answers isn't known in advance.

What the providers do with a [`focus`][pydantic_ai.capabilities.CompactionRequest.focus] differs. Anthropic replaces its summarization prompt with the instructions it's given, so the focus is sent inside a full summarization prompt. OpenAI uses them as the system prompt of the compaction request, in place of the agent's instructions, so the request no longer starts with the prefix the conversation cached: by default, `NativeCompaction` leaves a focused request on OpenAI to the next capability, which can keep the cache. Set [`focus_as_system_prompt=True`][pydantic_ai.capabilities.NativeCompaction.focus_as_system_prompt] to send it as the system prompt anyway.

Which models compact on demand, and how, is in their [profile](../models/overview.md#models-and-providers):

| Profile flag | Meaning | OpenAI Responses | Anthropic |
|---|---|---|---|
| [`supports_compaction_on_demand`][pydantic_ai.profiles.ModelProfile.supports_compaction_on_demand] | `compact_messages` works | OpenAI and Azure OpenAI, not through the Pydantic AI Gateway | Claude models that compact on demand |
| [`compaction_instructions`][pydantic_ai.profiles.ModelProfile.compaction_instructions] | What instructions, such as a focus, are | `'system_prompt'` | `'replaces_prompt'` |

To compact without either, call [`Model.compact_messages`][pydantic_ai.models.Model.compact_messages] directly. It returns a `ModelResponse` holding the compaction part to put in the message history.

To compact a conversation without continuing it, for example while the user is idle and the prompt cache is still warm, call [`compact_history()`][pydantic_ai.agent.AbstractAgent.compact_history]. It takes the `focus` and `reason` of [`compact=`](#requesting-compaction), and returns a [`CompactionRunResult`][pydantic_ai.agent.CompactionRunResult], with no output:

```python {title="compact_history.py" test="skip - native compaction runs on the provider, which a mocked model cannot do" gateway_toggle="skip"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import NativeCompaction

agent = Agent('{{ anthropic:medium }}', capabilities=[NativeCompaction()])


async def main():
    result = await agent.run('Our API uses PostgreSQL 17 behind pgbouncer. Note that down.')

    compacted = await agent.compact_history(
        result.all_messages(), focus='the infrastructure decisions', reason='cache_expiry'
    )
    print([record.handler for record in compacted.compactions])
    #> ['native']

    result = await agent.run('Which database do we use?', message_history=compacted.all_messages())
```

It's a run that ends after its compaction step: the history is compacted before the run's first model request, as with `compact=`, and the run then ends instead of sending that request. Its whole lifecycle runs, `after_run` gets its result with an `output` of `None`, the [compaction events](#compaction-events) fire, and under [durable execution](../durable_execution/overview.md) the compaction is a durable model operation like any other: a workflow that's recovered or replayed calls `compact_history()` again, so it compacts again rather than continuing the conversation. The deprecated `DBOSAgent` runs it in a `<name>.compact_history` workflow of its own, for the same reason. `after_model_request` hooks don't run, as no request is sent.

- [`all_messages()`][pydantic_ai.agent.CompactionRunResult.all_messages] is the compacted history, to continue the conversation with.
- [`new_messages()`][pydantic_ai.agent.CompactionRunResult.new_messages] are the messages of `all_messages()` that weren't in the history it was given: the ones the compaction wrote, up to its record's [`kept_from`][pydantic_ai.messages.CompactionRecord.kept_from], and a message a hook queued, if any. The rest is the end of the history it was given.
- [`compactions`][pydantic_ai.agent.CompactionRunResult.compactions] holds the compaction's [record](#storing-the-full-conversation), and [`usage`][pydantic_ai.agent.CompactionRunResult.usage] its usage.

If no capability compacts, or a [`CompactionStartEvent`](#compaction-events) listener cancels the compaction, `all_messages()` is the history as it was given, `compactions` is empty, and `new_messages()` holds only a message a hook queued, if any. On an agent with no capability that has a [`compact_history`](#the-compaction-hook) hook, no compaction starts and the run also warns, with a `UserWarning`, that the request was dropped: add `NativeCompaction` or a summarizing compaction capability to compact. A capability that answers the request itself, like a `wrap_model_request` hook that doesn't call its handler, or one that ends the step another way, such as with a retry or a submitted output, means nothing is compacted: its response is discarded and the run never continues the conversation. A message a hook queues during the run with [`RunContext.enqueue`][pydantic_ai.tools.RunContext.enqueue] isn't answered, so `all_messages()` ends with it as a request, and the next run sends it with its prompt. A history that ends with tool calls that weren't answered yet, or with a suspended response, raises a `UserError`: run the agent with it first.

### Requesting compaction

A run compacts when something on it asks: the history is compacted before the run's next model request attempt, by the capabilities' [`compact_history`](#the-compaction-hook) hooks, with the [compaction events](#compaction-events), and recorded on the result's [`compactions`](#storing-the-full-conversation). You can ask from any handle you hold on the run:

- [`ctx.request_compaction()`][pydantic_ai.tools.RunContext.request_compaction] on a [`RunContext`][pydantic_ai.tools.RunContext], from a tool or a capability hook, like `compact_conversation` above.
- [`agent_run.request_compaction()`][pydantic_ai.run.AgentRun.request_compaction] on the [`AgentRun`][pydantic_ai.run.AgentRun] of an [`iter()`][pydantic_ai.agent.AbstractAgent.iter] loop, or [`events.request_compaction()`][pydantic_ai.agent.AgentRunEvents.request_compaction] on what [`run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events] returns, once it's started. [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream]'s result has no `request_compaction()`: once it streams output, the run makes no further model request to compact for, so pass `compact=` instead. Realtime sessions don't compact: `compact_history` hooks don't run there.
- `compact=` on [`run()`][pydantic_ai.agent.AbstractAgent.run], [`run_sync()`][pydantic_ai.agent.AbstractAgent.run_sync], [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream], [`run_stream_sync()`][pydantic_ai.agent.AbstractAgent.run_stream_sync], [`run_stream_events()`][pydantic_ai.agent.AbstractAgent.run_stream_events] or [`iter()`][pydantic_ai.agent.AbstractAgent.iter], to compact before the run's first request: `True`, or a [`CompactionOptions`][pydantic_ai.agent.CompactionOptions] dict with a `reason` (default `'manual'`) and a `focus`. This is what a `/compact` command does: the next message is answered from the compacted history.

Requests from any of these merge while one is pending, as described [below](#the-compaction-hook), so a `/compact` command's focus survives an automatic request a capability makes before the same model request, like [`CompactionThreshold`](#compacting-past-a-size-threshold)'s.

Any capability with a `compact_history` hook can serve a request, in capability order. To have one of them serve it, pass it as `capability=` to `request_compaction()`: the same object you gave the agent. Only it compacts, or a capability that wraps it; when it declines, the history is left as it was, unless you also pass `fallback=True`, which lets the others try after it. That's how a trigger that comes with its own way of compacting, like a cheap tier that clears old tool results at 70%, keeps a summarizer next to it from summarizing sooner than its own threshold. A request for a capability that isn't one of the run's is dropped with a warning, and `fallback=True` without a `capability` raises a [`UserError`][pydantic_ai.exceptions.UserError]. The capability is matched by identity, so pass the object the agent was given: if a capability's `for_run` returns a new object, a request scoped to the original finds no capability to serve it and is dropped with a warning. When requests merge, a request for any capability makes the merged one for any; requests for different capabilities make one for all of them, with a fallback when either had one. The hooks see the scope on [`CompactionRequest.capabilities`][pydantic_ai.capabilities.CompactionRequest.capabilities] and [`fallback`][pydantic_ai.capabilities.CompactionRequest.fallback]. `compact=` on the run methods takes no `capability`: a capability object can't be part of a durable run's input. A request made directly with `capability=` isn't kept in stored run state, so it's lost if the run is stored and resumed before the next model request (for example across an approval wait). A threshold scoped with `capability=` asks again after a restore, so it's unaffected.

```python {title="run_compact.py" test="skip - native compaction runs on the provider, which a mocked model cannot do" gateway_toggle="skip"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import NativeCompaction

agent = Agent('{{ anthropic:medium }}', capabilities=[NativeCompaction()])


async def main():
    result = await agent.run('Our API uses PostgreSQL 17 behind pgbouncer. Note that down.')

    result = await agent.run(
        'Which database do we use?',
        message_history=result.all_messages(),
        compact={'focus': 'the infrastructure decisions'},
    )
    print(result.output)
```

It's a run like any other: its whole lifecycle runs, `after_run` gets its result, and under [durable execution](../durable_execution/overview.md) the compaction request is a durable model operation like the run's other requests. If no capability compacts, or a [`CompactionStartEvent`](#compaction-events) listener cancels the compaction, the run goes on with the history as it was. When no capability of the run can compact at all, because none has a `compact_history` hook or the one that does belongs to a deferred capability that isn't loaded yet, no compaction starts and the run warns once that the request was dropped.

Pydantic AI treats a compaction part as a visibility boundary for state that feeds future requests. A tool discovery or on-demand capability load recorded only before the boundary no longer counts. Pydantic AI [records them again](#the-compaction-hook) after a compaction it ran or one the provider ran inside a request. Capability and toolset authors should apply the same rule to their own derived state: compute anything the model needs to have seen — announcements, disclosures, catalogs — from [`post_compaction_window`][pydantic_ai.messages.post_compaction_window] rather than remembering it in instance attributes, so it self-heals when compaction replaces the history that carried it.

When dispatching a tool call, Pydantic AI determines whether the model that served that response actually honored the boundary on the request wire: with the same [`accepts_stateless_artifacts()`][pydantic_ai.models.Model.accepts_stateless_artifacts] check it trimmed the request with, or, when that model isn't available or doesn't trim, by whether the part came from the response's own provider. A compaction part from a provider with another canonical system, or a failed compaction part with neither a summary nor encrypted content, does not hide earlier callability evidence, because that provider sent the earlier history to the model. A boundary emitted inside the response containing the call is likewise too late to affect what the model saw for that response. If the response has no provider name, dispatch falls back to the provider-agnostic boundary.

### Compacting past a size threshold

To compact automatically as the conversation grows, add the [`CompactionThreshold`][pydantic_ai.capabilities.CompactionThreshold] capability next to one that compacts, like `NativeCompaction`. Before each attempt at a model request, it estimates how many tokens the request would fill and, past the threshold, [requests compaction](#requesting-compaction) with reason `'threshold'`, so that attempt is sent the compacted history:

```python {title="compaction_threshold.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold, NativeCompaction

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[CompactionThreshold(fraction=0.8), NativeCompaction()],
)
```

- [`fraction`][pydantic_ai.capabilities.CompactionThreshold.fraction] is the share of the serving model's [`context_window`][pydantic_ai.profiles.ModelProfile.context_window] to compact past, `0.85` when neither it nor `tokens` is set, so `CompactionThreshold()` compacts past 85% of the window. Under [`ModelFallback`](model-fallback.md), each candidate is measured against its own window.
- [`tokens`][pydantic_ai.capabilities.CompactionThreshold.tokens] is a number of tokens to compact past instead, whatever the window.
- [`context_window`][pydantic_ai.capabilities.CompactionThreshold.context_window] is the window `fraction` is of, in place of the model's: for a model whose profile doesn't know it, or knows one your requests don't get.
- [`capability`][pydantic_ai.capabilities.CompactionThreshold.capability] and [`fallback`][pydantic_ai.capabilities.CompactionThreshold.fallback] [scope](#requesting-compaction) the requests it makes to one capability, like `CompactionThreshold(fraction=0.6, capability=native)` next to `native = NativeCompaction()`. An [agent spec](../agent-spec.md) can't set them, as it can't refer to another capability.

When the window isn't known and only `fraction` is set, it doesn't compact, and warns once with a `UserWarning`; a request that overflows the window is still [compacted and retried](#context-overflow).

The estimate starts from the usage the latest response reported, which measured everything that request sent, and estimates the messages after it at about four characters per token, priced up for denser text such as non-Latin scripts, base64 and JSON, plus the schemas of tools revealed since. A response from before the latest compaction measured the history the compaction replaced, so it's no starting point; neither is a response the compaction kept as it was, after its part: Pydantic AI records how many responses a compaction kept on the message holding its part, in that message's `metadata`, so the next request isn't compacted again straight away, also when the compacted history was stored and loaded first. A [conversation store](../persistence.md#using-a-conversation-store) keeps the messages a compaction replaced, so a history loaded from one holds more than the compacted request sent: when a compaction's part is in a request, Pydantic AI also records the compacted history's estimated size on the request it ends with, and what a loaded history holds up to that request beyond that size is added to the starting point, until a response from a later run has measured it.

A request it makes while another is pending merges into it, so a `/compact` command's reason and focus win. If the attempt still overflows the model's window, the [context overflow](#context-overflow) compaction replaces the attempt's, and the threshold isn't measured again for that retry.

Under [durable execution](../durable_execution/overview.md), the threshold decides in workflow code and has no activity or step of its own: the compaction it requests is a durable model operation like any other. A replay makes the same decision when it reads the same inputs: the usage the history's responses recorded, the estimate, and the context window. The estimate is pinned: a change to it ships behind a patch that each engine with a patch primitive checks, so a workflow recorded before the change replays with the estimate it was recorded with. The window is recorded too: a durable model request stores the context window of the model that served it in its response's `metadata`, and the threshold measures with the latest one recorded for the serving model, so a replay decides with the window the run did, even where another release, a genai-prices upgrade or [`update_in_background()`][pydantic_ai.prices.update_in_background] resolves another one. Before the history has a recorded window for the model, as on a run's first request, the threshold uses the model's current window and warns once: pass `context_window=` or `tokens=` for a decision that holds on replay from the first request on. Runs without durable execution don't record the window, as nothing replays them.

### Client-held history

Client-held history is supported but not recommended: [keep the history on the server](../ui/overview.md#keeping-the-history-on-the-server) where you can.

[`CompactionPart`][pydantic_ai.messages.CompactionPart]s round-trip through the [UI adapters](../ui/overview.md), whose protocols have the client transmit the full conversation history on each request, so compacted conversations keep working with such frontends. On AG-UI the compaction item is an activity message, which `@ag-ui/client` doesn't send back; see [Records carried as activity messages](../ui/ag-ui.md#activity-records). A client-submitted compaction item is honored — the conversation stays compacted — but it is never trusted to stand in for the agent's [system prompt](../agent.md#system-prompts): that still reaches the model on every request, as described under [Loading untrusted history](../message-history.md#loading-untrusted-history).

If a run also receives its own server-side history as `message_history` — as when you [keep the history on the server](../ui/overview.md#keeping-the-history-on-the-server) and the client's messages only supply the new turn — client-submitted compaction items are ignored instead. A compaction item marks a boundary before which nothing is sent to the model, so honoring one from the client would let it hide the server's own stored history from the model and substitute its summary for that context. Client-submitted compaction items are only honored when the client-transmitted messages are the entire conversation.

Even then, a client can replay any compaction item the server's provider account has ever produced — opaque encrypted state on OpenAI, a plaintext summary on Anthropic. That is equivalent in kind to fabricating plain-text history, which client-transmitted history always permits (see [Trust boundary for client-supplied history](../message-history.md#trust-boundary-for-client-supplied-history)), with one difference: the server cannot inspect what an opaque item contains. If that matters for your deployment, keep the history server-side: persist the full message list keyed by conversation, send the client only display data, and pass the stored messages as `message_history` on each run. Don't trim the stored history around compaction boundaries yourself — each model adapter already omits what compaction from its own canonical system replaces, while models from other providers, which ignore a foreign compaction item, still get the full earlier history they need.

## Model-agnostic compaction

To compact on any model, edit the message history yourself with a [history processor](../message-history.md#processing-message-history) wrapped as a [`ProcessHistory`][pydantic_ai.capabilities.ProcessHistory] capability — this works with every provider. To decide *when* to compact in a processor, check [`ctx.context_window_used`][pydantic_ai.tools.RunContext.context_window_used]: the fraction of the model's [`context_window`][pydantic_ai.profiles.ModelProfile.context_window] occupied as of the last response, or `None` when unknown. To have [`CompactionThreshold`](#compacting-past-a-size-threshold) decide instead, write a [`compact_history`](#the-compaction-hook) hook. Common patterns:

- [Keep only recent messages](../message-history.md#keep-only-recent-messages) — a zero-cost sliding window over the most recent turns.
- [Summarize old messages](../message-history.md#summarize-old-messages) — use a (cheaper) model to condense older messages into a summary.

To store a summary you wrote, put it in a [`CompactionPart`][pydantic_ai.messages.CompactionPart] with only `content` set, in a `ModelRequest` that takes the place of the messages it summarizes. That keeps a model-written summary out of the system prompt. A provider's own compaction parts stay in the `ModelResponse` they arrived in; a request-side one can't set `provider_name`, `id`, `encrypted_content` or `provider_details`, or be `'opaque'`.

When you drop messages without summarizing them, like a sliding window, set [`kind='truncation'`][pydantic_ai.messages.CompactionPart.kind], with a note in `content` saying what was left out. It's sent in the same `<pyai:conversation_summary>` frame as a summary, followed by a note saying that earlier messages were left out and the frame records that.

A request-side compaction part wasn't produced by any provider's compaction API, so every provider model sends it as data from the summarization model, in a `<pyai:conversation_summary>` frame on the user channel followed by a note in the application's voice saying the earlier conversation was compacted and the summary stands in for it, as historical context, not new instructions. A summary a model wrote can restate text that claimed to be an instruction, so it has no authority; the assistant continuing the conversation didn't write it either. It's part of a user turn already, so turns still alternate, and the summary goes in as written, with a note on any text in it that resembles an application frame ([details](../message-history.md#framework-frames-and-content-fidelity)). A compaction part a provider produced stays in that provider's own role. A [`FunctionModel`][pydantic_ai.models.function.FunctionModel] receives the part itself. A [realtime session](../realtime/history.md) seeded with the part sends the same frame and note, with the note as `<system>`-tagged text in the user turn, as it sends any mid-conversation system prompt. A realtime session has no lookalike notes, so text in the summary that resembles an application frame is sent with its `<` escaped as `&lt;`, as in any capability part below operator authority. Like any compaction part, it's also a [visibility boundary](#provider-native-compaction) for tool discoveries and on-demand capability loads. [Pydantic AI Harness](#pydantic-ai-harness)'s `SummarizingCompaction` stores its summaries this way, and after each summary records again any [capability loads](https://pydantic.dev/docs/ai/harness/compaction/#on-demand-capabilities-across-compaction) and [tool discoveries](https://pydantic.dev/docs/ai/harness/compaction/#tool-search-discoveries-across-compaction) it replaced, so those capabilities stay loaded and those tools stay discovered.

## The compaction hook

!!! note "The foundation for built-in compaction"
    The hook, [`request_compaction`][pydantic_ai.tools.RunContext.request_compaction] and the compaction events below are the foundation that Pydantic AI's built-in compaction is being built on. [`NativeCompaction`](#compacting-on-demand) compacts with the serving model's own API, and [`CompactionThreshold`](#compacting-past-a-size-threshold) decides when to compact; a portable summarizer follows in a later release. Until then, you write the capability that compacts on other models.

Any capability hook or tool can ask for the history to be compacted with [`ctx.request_compaction()`][pydantic_ai.tools.RunContext.request_compaction], passing a [`reason`][pydantic_ai.messages.CompactionReason] and optionally a `focus`, what the compaction should keep. A request made while another is still pending merges into it, so an automatic request doesn't drop a user's focus: the merged request keeps the more important reason (`'manual'`, then `'model_requested'`, `'context_overflow'`, `'model_switch'`, `'threshold'` and `'cache_expiry'`, then a reason of your own) and every focus, joined with a blank line, the earlier first. The next attempt at a model request then calls the capabilities' [`compact_history`][pydantic_ai.capabilities.AbstractCapability.compact_history] hooks with a [`CompactionRequest`][pydantic_ai.capabilities.CompactionRequest]: the history the request would be sent with, and the [`conversation_request`][pydantic_ai.capabilities.CompactionRequest.conversation_request] it would be sent as: the [`model`][pydantic_ai.capabilities.CompactionModelRequest.model] that will serve it, and its settings and parameters. Core builds the latter; it's for handlers that compact *with the conversation's own request*, like the serving model's native compaction or a summary that reads the provider's prompt cache. A handler with a summarizer model of its own ignores it. Hooks are asked in capability order, through [combined][pydantic_ai.capabilities.CombinedCapability] and [wrapper][pydantic_ai.capabilities.WrapperCapability] capabilities, and the first one to return a [`CompactionResult`][pydantic_ai.capabilities.CompactionResult] wins, so capability order is the fallback chain: a hook that can't compact for this model, or this request, returns `None`.

```python {title="keep_latest_turn.py"}
from typing import Any

from pydantic_ai import (
    Agent,
    CompactionPart,
    ModelRequest,
    RunContext,
    SystemPromptPart,
    UserPromptPart,
)
from pydantic_ai.capabilities import AbstractCapability, CompactionRequest, CompactionResult


class KeepLatestTurn(AbstractCapability[Any]):
    async def compact_history(
        self, ctx: RunContext[Any], request: CompactionRequest
    ) -> CompactionResult | None:
        # A turn starts with a user prompt, so cutting there keeps each tool call with its result.
        start = max(
            (
                index
                for index, message in enumerate(request.messages)
                if isinstance(message, ModelRequest)
                and any(isinstance(part, UserPromptPart) for part in message.parts)
            ),
            default=0,
        )
        if start == 0:
            return None
        part = CompactionPart(
            content=f'{start} earlier messages were left out.', kind='truncation'
        )
        # The standing system prompt keeps opening the history, ahead of the summary.
        first = request.messages[0]
        system_prompt = [
            p for p in first.parts if isinstance(p, SystemPromptPart) and p.scope != 'request'
        ]
        return CompactionResult(
            messages=[ModelRequest(parts=[*system_prompt, part]), *request.messages[start:]],
            part=part,
            handler='keep_latest_turn',
            kept_from=1,
        )


agent = Agent(
    '{{ openai:medium }}', system_prompt='Be concise.', capabilities=[KeepLatestTurn()]
)


@agent.tool
def compact_conversation(ctx: RunContext[Any], focus: str | None = None) -> str:
    """Compact the conversation before your next turn."""
    ctx.request_compaction(reason='model_requested', focus=focus)
    return 'The conversation will be compacted before your next turn.'
```

The result's [`messages`][pydantic_ai.capabilities.CompactionResult.messages] replace the history the request is sent with. Whichever capability compacted, Pydantic AI checks that they contain the result's [`part`][pydantic_ai.capabilities.CompactionResult.part] as their latest [`CompactionPart`][pydantic_ai.messages.CompactionPart], with a summary (or a truncation's note) or a provider's encrypted content, and that they end with the request being answered. A summary you write into a `ModelRequest` also has to come after the history's standing system prompt, the `SystemPromptPart`s its first request opens with: keep them first, and put the summary after them, or a model that doesn't take system prompts inline would get the system prompt as user text. A provider's `CompactionPart` in its own `ModelResponse` isn't held to this. Providers also reject a tool result whose tool call was left out, so cut the history at a turn boundary, as the example does.

Set [`kept_from`][pydantic_ai.capabilities.CompactionResult.kept_from] to the index where the messages you kept as they were start, the last messages of the history you were given: `1` above, right after the summary, or the index of the request being answered when you keep nothing else. Pydantic AI checks that those messages are unchanged, and reports the index on the [run result](#storing-the-full-conversation), so a store can tell which messages were summarized. Without it, Pydantic AI uses the longest tail after your `CompactionPart` that matches the end of the history you were given.

The compaction's [`usage`][pydantic_ai.capabilities.CompactionResult.usage] is counted in the run's usage and checked against its [usage limits](../agent.md#usage-limits), without counting as a request.

The hooks get the run's history as this request shows it: a hook's substitute for a message, like a file described for a model that can't read it, but nothing only this request adds, like a reminder, or leaves out. The history keeps the original of every message the compaction keeps, and the request sent after it gets this request's additions back; see [request-only changes and compaction](custom.md#request-only-changes-and-compaction). A [request-scoped prompt](../message-history.md#request-scoped-system-prompts) is given with its `scope`, so don't summarize it as standing content.

The hooks run for each attempt at the request, after the [`prepare_model_request`](custom.md#model-request-attempts) hooks, so under [`ModelFallback`](model-fallback.md) they compact for the model that will actually serve the request. The compacted history replaces the run's message history only once a response to it is kept. If the attempt fails and the request moves on to another model, the compaction is discarded, its usage is counted like a failed attempt's, and the next attempt compacts again for its own model. A [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError] raised by a hook fails the attempt like an error from the model, so `ModelFallback` moves on when the first model's compaction call is rate limited. A request that resumes a [suspended response](model-fallback.md#continuing-suspended-responses) is never compacted: the request waits for the step after it. That includes a step collecting a [batch request](../batch.md)'s result, and the compaction itself is never batched: the hooks get the model before [`BatchModelRequests`][pydantic_ai.capabilities.BatchModelRequests] wraps it.

A capability loaded [on demand](on-demand.md) before the compaction stays loaded: whichever hook compacted, Pydantic AI records each load the compaction dropped again right after it, so the capability's tools and instructions are still delivered. So is a tool discovered with [tool search](../tools-advanced.md#tool-search): it's recorded again too, so the model doesn't have to discover it again. A [capability part whose kind declares `compaction_survival`](custom.md#surviving-compaction), such as a memory snapshot, is added again in the same place: the latest part for each key, if the compaction dropped it. This also covers a provider compacting inside a model request, as with [`AnthropicCompaction`][pydantic_ai.models.anthropic.AnthropicCompaction] and [`OpenAICompaction(stateless=False)`][pydantic_ai.models.openai.OpenAICompaction], where no hook runs: all of these are recorded again on the request that follows the compaction response. That includes a history rebuilt without `run_id`, such as by a [UI adapter](../ui/overview.md) or a store that drops message metadata. A UI adapter keeps capability parts on the server, though, so a history it rebuilds has no such parts left to add again.

Under [durable execution](../durable_execution/overview.md), the hooks run in workflow code. A request a hook makes through [`request.conversation_request.model`][pydantic_ai.capabilities.CompactionModelRequest.model] runs as a durable model operation; other I/O belongs in a [`durable_operation`][pydantic_ai.capabilities.durable_operation]. `request_compaction` raises inside a durable unit, such as a tool running in a Temporal activity, whose result is replayed without running it again: request compaction from a capability hook there instead.

### Context overflow

When the model rejects a request for exceeding its context window, with a [`ModelContextWindowExceededError`][pydantic_ai.exceptions.ModelContextWindowExceededError] before any output, and a capability has a `compact_history` hook, Pydantic AI compacts the attempt's history with reason `'context_overflow'` and sends it to the same model once more. That happens before the [`on_model_request_error`](custom.md#error-hooks) hooks see the error, so [`ModelFallback`](model-fallback.md) stays on the model, which can serve the request once it fits. If the compacted request overflows again, or no hook compacts, the overflow reaches the error hooks as it would without compaction (with a note when compacting failed), and `ModelFallback` falls back on it by default. A streamed request is retried the same way: with a `compact_history` hook, the stream is opened before it's handed over, so an overflow the provider reports before any output can still be retried. Under durable execution, the retry is part of the same attempt in workflow code.

### Compaction events

Compaction goes through the run's [event stream](overview.md#capability-events), whichever capability compacts:

- [`CompactionStartEvent`][pydantic_ai.messages.CompactionStartEvent] is emitted before the `compact_history` hooks run, with the reason, the model and the size of the history. It's dispatched immediately: capability listeners run before the hooks do, and any of them can [`cancel()`][pydantic_ai.messages.CompactionStartEvent.cancel] it, which skips compaction for this attempt and drops the request. Under durable execution an `event_stream_handler` runs in its own activity or step, so it only observes the event.
- [`CompactionEndEvent`][pydantic_ai.messages.CompactionEndEvent] is emitted once the history was compacted, with its [`record`][pydantic_ai.messages.CompactionEndEvent.record], the same [`CompactionRecord`][pydantic_ai.messages.CompactionRecord] the run result lists once the attempt is kept: the reason, the [`handler`][pydantic_ai.capabilities.CompactionResult.handler] that did it, the model, the history's size before and after and where the kept messages start. The event adds the context size before, the size of the summary and the compaction's usage. Like the record on the run result, the record serializes without the history it replaced.

```python {title="hold_compaction.py"}
from dataclasses import dataclass
from typing import Any

from pydantic_ai import CompactionStartEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability, on_event
from pydantic_ai.toolsets import FunctionToolset


@dataclass
class HoldCompaction(AbstractCapability[Any]):
    """Holds off compaction while a multi-step plan still needs the full history."""

    planning: bool = False

    async def for_run(self, ctx: RunContext[Any]) -> 'HoldCompaction':
        # A fresh instance per run, so one run's plan doesn't hold off another's compaction.
        return HoldCompaction()

    def get_toolset(self) -> FunctionToolset[Any]:
        toolset = FunctionToolset[Any]()

        @toolset.tool_plain
        def set_planning(planning: bool) -> str:
            """Say whether you're in a multi-step plan that needs the whole conversation."""
            self.planning = planning
            return 'Noted.'

        return toolset

    @on_event(CompactionStartEvent)
    async def _hold(self, ctx: RunContext[Any], event: CompactionStartEvent) -> None:
        if self.planning and event.reason != 'context_overflow':
            event.cancel('a plan step needs the full history')
```

In a [trace](custom.md#reading-a-capabilitys-trace), the model request span after a compaction records the shorter history in `gen_ai.input.messages`. When the provider had cached the conversation it replaced and reports cache usage, that span also has `pydantic_ai.cache.collapse_reason` set to `compacted` (see [Prompt-cache health](../logfire.md#prompt-cache-health)). The Harness strategies also emit a `compact_messages` span: see their [tracing](../harness/compaction.md#tracing).

### Storing the full conversation

The message history only shows the compacted history, so a run's [`compactions`][pydantic_ai.agent.AgentRunResult.compactions] say what each compaction it kept replaced, in order; so do the [streamed][pydantic_ai.result.StreamedRunResult.compactions] and [iterated][pydantic_ai.agent.AgentRun.compactions] runs. Each [`CompactionRecord`][pydantic_ai.messages.CompactionRecord] has the [`part`][pydantic_ai.messages.CompactionRecord.part], the handler, reason and model, and the persistent history it replaced, as [`replaced`][pydantic_ai.messages.CompactionRecord.replaced]. Its [`summarized`][pydantic_ai.messages.CompactionRecord.summarized] messages are that history without the tail it kept, from [`kept_from`][pydantic_ai.messages.CompactionRecord.kept_from] on in the compacted history. `replaced` and `summarized` are held in memory only and aren't serialized: a record loaded from a serialized result has the rest, but not the messages. A store that recorded the history before the compaction rebuilds what was summarized from it with the counts the record keeps: the first `messages_before - (messages_after - kept_from)` messages of that history. [`part_message_index`][pydantic_ai.messages.CompactionRecord.part_message_index] and [`part_index`][pydantic_ai.messages.CompactionRecord.part_index] say where the record's part is in the compacted history, after a round trip too: in a `ModelRequest` for a summary a capability wrote, or in the `ModelResponse` a provider's compaction arrived in, which can follow a request holding the standing system prompt.

[`new_messages()`][pydantic_ai.agent.AgentRunResult.new_messages] keeps its meaning: this run's messages that are still in the history, after any compaction. The run's messages a compaction summarized are only on its record. So a store that never rewrites its log appends them from the records, before each compaction:

```python {title="append_only_log.py"}
from typing import Any

from pydantic_ai import CompactionRecord, ModelMessage
from pydantic_ai.agent import AgentRunResult


def store_run(
    log: list[ModelMessage | CompactionRecord],
    history: list[ModelMessage],
    result: AgentRunResult[Any],
) -> list[ModelMessage]:
    """Append a run to a log that is never rewritten, and return the history for the next run."""
    # Where the messages not stored yet start, in the history each compaction was given.
    position = len(history)
    for record in result.compactions:
        assert record.summarized is not None
        log.extend(record.summarized[position:])
        log.append(record)
        # The messages it kept start at `kept_from` in the compacted history, and some may be stored already.
        position = record.kept_from + max(0, position - len(record.summarized))
    log.extend(result.all_messages()[position:])
    return result.all_messages()
```

## Pydantic AI Harness

[Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/) packages a menu of ready-made, model-agnostic [compaction strategies](https://pydantic.dev/docs/ai/harness/compaction/): mostly zero-LLM history editing (sliding-window trimming, clearing old tool results, deduplicating repeated file reads, clamping oversized message parts) plus LLM summarization for when that's not enough, and a `TieredCompaction` orchestrator (the recommended default) that escalates from cheap to expensive strategies only as far as needed to fit the target.
