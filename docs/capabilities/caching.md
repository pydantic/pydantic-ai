---
description: "Prompt caching in Pydantic AI: why to add the Caching capability to your agents, how each provider caches, including instructions, what caching costs, what invalidates a cache, and how to check that it works."
---

# Caching

Prompt caching lets a provider reuse the work it did on the beginning of a request it has seen recently (tool definitions, instructions, and the conversation so far) instead of processing it again, which makes long and multi-turn requests cheaper and faster. Because [agent runs](../agent.md#running-agents) resend the whole conversation at every step, caching is often the difference between paying for the history once and paying for it on every turn.

A cache hit reuses an unchanged beginning of the current request, its *prefix*, that the provider cached from an earlier request. Providers read a request in a fixed order: tool definitions, then the system prompt, then messages. Appending new messages keeps the cached prefix usable, but changing anything earlier makes the cache unusable from that point onward, and everything after it is charged again.

**Add the [`Caching`][pydantic_ai.capabilities.Caching] capability to your agents.** Several providers cache nothing unless the request asks them to, so an agent without it pays full price for its instructions, tools and conversation on every request. Caching isn't on by default because it changes what requests cost: writing to the cache costs more than uncached input, so a request whose prefix is never read back costs more with caching than without. For agents that mostly make one-off requests sharing long instructions or tools, [cache only the stable prefix](#caching-only-the-stable-prefix).

## Unified caching settings

Use the [`Caching`][pydantic_ai.capabilities.Caching] capability to enable caching:

```python {title="caching_capability.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import Caching

agent = Agent('{{ anthropic:large }}', capabilities=[Caching()])
```

`model_settings={'cache': True}` is the equivalent through the `cache` field in [`ModelSettings`][pydantic_ai.settings.ModelSettings].

What it does depends on how the provider caches:

| Without `Caching()` | Providers | With `Caching()` |
|---|---|---|
| Nothing is cached | Anthropic (including on Bedrock, Vertex AI and Microsoft Foundry), Bedrock's Claude and Nova models, OpenRouter's Anthropic models | Tool definitions, instructions and the conversation are cached |
| Cached implicitly | OpenAI GPT-5.6 and later, Gemini 2.5 and later on OpenRouter | Explicit breakpoints are added on top, such as one after the instructions so separate conversations share them |
| Cached implicitly | Amazon Bedrock Ergo models | An explicit breakpoint is added after the instructions |
| Cached implicitly | OpenAI models before GPT-5.6, Gemini, DeepSeek, xAI | No effect |

To confirm that requests read from the cache, see [Monitoring cache efficiency](#monitoring-cache-efficiency).

### Configuring caching

The [`Caching.retention`][pydantic_ai.capabilities.Caching.retention] value accepts:

- `True` (the capability's default) — cache with the provider's default retention
- `False` — disable library-managed caching, for example to override a `cache` value in the model's default settings
- `'5m'` / `'30m'` / `'1h'` / `'12h'` — cache with a specific retention, snapped to the nearest tier the provider supports: down where a shorter tier exists (`'30m'` becomes `'5m'` and `'12h'` becomes `'1h'` on Anthropic, which offers 5 minutes and 1 hour), otherwise up to the shortest one (`'5m'` becomes `'30m'` on OpenAI GPT-5.6 and later)

Retention, or TTL (time to live), is how long the provider keeps a cached prefix after its last use. Start with the default. Consider Anthropic's `'1h'` when a conversation commonly continues more than five minutes after its last request: its cache writes cost more, so a prefix needs at least two reads to beat uncached input (see [Cost](#cost)). OpenAI's `'12h'` (GPT-5.6 and later, on the Responses API) suits instructions or reference material reused across gaps of hours, such as runs that pause for human approval: its writes cost 2.5x, so like Anthropic's `'1h'` a prefix needs at least two reads to beat uncached input.

These are the same values accepted by the underlying `cache` model setting, which is unset by default. Provider-specific cache settings, such as `anthropic_cache` or `bedrock_cache_instructions`, take precedence: when any of them is set, including to `False`, the unified setting is ignored for that request.

`cache=False` disables caching that Pydantic AI manages. [`CachePoint`][pydantic_ai.messages.CachePoint] markers you add to the message history and provider-specific cache settings still apply, and providers that cache implicitly still do.

### Caching only the stable prefix

By default, caching covers the tool definitions, the static instructions and (except on OpenAI) the [`on_change='append'`](../agent.md#appending-instruction-changes) instructions after them, and the conversation. When an agent handles many short, one-off conversations that share long instructions or tools, writing each conversation to the cache costs more than it saves, because it's never read back. Pass `messages=False` to cache only the stable prefix:

```python {title="caching_stable_prefix.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import Caching

handbook = '...'  # a long document, well above the provider's minimum cacheable length

agent = Agent(
    '{{ anthropic:large }}',
    instructions=f'Answer questions about this employee handbook:\n\n{handbook}',
    capabilities=[Caching(messages=False)],
)

# Two unrelated one-off questions: the second reads the handbook from the cache.
agent.run_sync('Can I expense a home office chair?')
agent.run_sync('Is remote work allowed on Fridays?')
```

On providers where `Caching()` has no effect, `messages=False` doesn't either: it doesn't turn off their implicit caching. The `cache` model setting takes the same option as a [`CacheConfig`][pydantic_ai.settings.CacheConfig], together with an optional retention:

```python {title="unified_cache_stable_prefix.py"}
from pydantic_ai import Agent

agent = Agent(
    '{{ anthropic:large }}',
    model_settings={'cache': {'retention': '1h', 'messages': False}},
)
```

### Provider translation

Pydantic AI places cache breakpoints, markers that end the content eligible for caching, at the end of the tool definitions, the static instructions, any [`on_change='append'`](../agent.md#appending-instruction-changes) instructions after them (except on OpenAI, see below), and the conversation, so the stable prefix is shared between conversations and each request reads back everything the previous one cached. Append-mode instructions are part of that shared prefix only when their first value is the same in every conversation, as for the catalogs Pydantic AI computes but not for per-user state such as memory; the breakpoint at the end of the static instructions keeps those shared either way. Where the provider has an automatic caching mode, the conversation is cached with it instead of an explicit breakpoint. When explicit `CachePoint`s would push a request over the provider's breakpoint limit, the breakpoint after the append-mode instructions is dropped first (unless there are no static instructions or system prompt before them, making it the only instruction breakpoint), then the oldest message breakpoints; on OpenAI, which doesn't trim the request client-side, the server instead drops the earliest breakpoints first, starting with the instruction breakpoint (see [OpenAI prompt caching](../models/openai.md#prompt-caching)).

| Provider | `Caching()` | `Caching('1h')` | `Caching(messages=False)` | Notes |
|---|---|---|---|---|
| Anthropic API, Vertex AI, Microsoft Foundry, the Bedrock Messages API, and the legacy `AsyncAnthropicBedrock` client on the models documented to support it | `anthropic_cache`, `anthropic_cache_instructions` and `anthropic_cache_tool_definitions` set to `'5m'` | The same, set to `'1h'` | Without `anthropic_cache` | |
| Anthropic on the legacy `AsyncAnthropicBedrock` client on other models | `anthropic_cache_instructions`, `anthropic_cache_tool_definitions` and `anthropic_cache_messages` set to `'5m'` | The same, set to `'1h'` | Without `anthropic_cache_messages` | `'1h'` snaps to `'5m'` on the models AWS doesn't grant the 1-hour TTL |
| Bedrock (Claude and Nova) | `bedrock_cache_instructions`, `bedrock_cache_tool_definitions` and `bedrock_cache_messages` set to `True` | The same, set to `'1h'` | Without `bedrock_cache_messages` | `'1h'` snaps to `'5m'` on the models AWS doesn't grant the 1-hour TTL |
| Bedrock (Ergo) | `bedrock_cache_instructions` set to `True` | The same, without a `ttl` | The same | Tool-definition, message and `CachePoint` caching stay off; requested retentions snap to the provider default |
| OpenRouter (Anthropic and Gemini) | `openrouter_cache_instructions`, `openrouter_cache_tool_definitions` and `openrouter_cache_messages` set to `'5m'` | The same, set to `'1h'` | Without `openrouter_cache_messages` | Gemini routes take no tool definition breakpoint and no TTL, and the message breakpoint goes on the message before the final one |
| OpenAI (GPT-5.6 and later, on the OpenAI API and the Azure OpenAI v1 API) | `openai_prompt_cache_options={'mode': 'implicit', 'ttl': '30m'}` and `openai_cache_instructions=True` | The same | `mode='explicit'`, so only the instructions are written | `Caching('12h')` sends `'ttl': '12h'` on the OpenAI Responses API. Chat Completions rejects it, and `AzureProvider` follows Microsoft's documentation, which lists only `'30m'`, so both snap every value to `'30m'`. Requests that can't carry an instruction breakpoint, such as those continuing server-side state (`openai_previous_response_id` or `openai_conversation_id`), keep the implicit breakpoint with `messages=False`, so they cache like `Caching()` |
| Providers that only cache implicitly | No effect | No effect | No effect | Such as Google and OpenAI models before GPT-5.6 |

### Going beyond the unified setting

The unified setting covers the common case. Reach for the lower-level controls when it can't express what you need:

- Add a [`CachePoint`][pydantic_ai.messages.CachePoint] to a user message after reusable context you supply, such as a long document followed by a changing question, so the document is cached even though it's part of the conversation.
- Use provider-specific settings for behavior the unified setting doesn't cover, such as Anthropic's [per-block message caching](../models/anthropic.md#per-block-message-caching) for gateways that don't support automatic caching, OpenAI's [retention policy](../models/openai.md#prompt-caching) on models before GPT-5.6, or Google's [cached content resources](../models/google.md#context-caching-google_cached_content). Because a provider-specific setting replaces the unified setting for the whole request (see [Configuring caching](#configuring-caching)), set every cache setting you need on that provider.

## How providers cache

Each section below summarizes a provider's native caching behavior and its provider-specific settings. The linked provider pages document those settings in detail.

### Anthropic

Anthropic caches nothing unless the request marks what to cache, with a 5-minute default TTL and a 1-hour opt-in. A request carries at most four cache breakpoints, including the one automatic caching places, and the explicit ones that don't fit are dropped as described in [Provider translation](#provider-translation). [Instrumented](../logfire.md#prompt-cache-health) requests record which breakpoints were requested and which were applied.

[`anthropic_cache`][pydantic_ai.models.anthropic.AnthropicModelSettings.anthropic_cache] uses Anthropic's [automatic caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching#automatic-caching), which places the breakpoint on the last cacheable block and moves it forward as the conversation grows. The Anthropic API, Vertex AI, Microsoft Foundry and the Bedrock Messages API (the `AsyncAnthropicBedrockMantle` client) support automatic caching, as does the legacy `AsyncAnthropicBedrock` client on the models Anthropic [documented](https://platform.claude.com/docs/en/build-with-claude/claude-on-amazon-bedrock-legacy#api-model-ids) as served from the Messages API infrastructure. On other models on that client, `anthropic_cache` falls back to a breakpoint on the last user message. [`anthropic_cache_instructions`][pydantic_ai.models.anthropic.AnthropicModelSettings.anthropic_cache_instructions], [`anthropic_cache_tool_definitions`][pydantic_ai.models.anthropic.AnthropicModelSettings.anthropic_cache_tool_definitions] and [`anthropic_cache_messages`][pydantic_ai.models.anthropic.AnthropicModelSettings.anthropic_cache_messages] place per-block breakpoints, and a [`CachePoint`][pydantic_ai.messages.CachePoint] in a user message marks one explicitly.

See [Anthropic prompt caching](../models/anthropic.md#prompt-caching) for details.

### Bedrock

The Bedrock Converse API caches explicitly on Claude and Nova models, at a 5-minute default TTL, with a 1-hour TTL on the Claude models AWS grants it to. Nova doesn't cache tool definitions. On Ergo, Pydantic AI enables only the explicit instruction cache point, at its 30-minute provider default and without an explicit `ttl` — an explicit `'5m'` or `'1h'` on `bedrock_cache_instructions` sends no `ttl` either, since Bedrock rejects one there; Ergo may also cache implicitly, as listed above. Content below the model's minimum token threshold isn't cached, and a request carries at most four cache points.

[`bedrock_cache_instructions`][pydantic_ai.models.bedrock.BedrockModelSettings.bedrock_cache_instructions], [`bedrock_cache_tool_definitions`][pydantic_ai.models.bedrock.BedrockModelSettings.bedrock_cache_tool_definitions] and [`bedrock_cache_messages`][pydantic_ai.models.bedrock.BedrockModelSettings.bedrock_cache_messages] place cache points, and a [`CachePoint`][pydantic_ai.messages.CachePoint] marks one explicitly. A cache point only finds the previous request's cache entry within about 20 content blocks, so after a turn that adds more than that, `bedrock_cache_messages` also marks the end of the previous request.

See [Bedrock prompt caching](../models/bedrock.md#prompt-caching) for details.

### OpenAI

OpenAI caches prompts implicitly once they pass a minimum length (1,024 tokens on GPT-5.6 and later).

On models before GPT-5.6, how long a cached prefix lives depends on the retention policy, which [`openai_prompt_cache_retention`][pydantic_ai.models.openai.OpenAIChatModelSettings.openai_prompt_cache_retention] overrides per request.

On GPT-5.6 and later, a cached prefix stays eligible for reuse for 30 minutes after its most recent write or read, or 12 hours with the `'12h'` TTL, which only the Responses API accepts. [`openai_prompt_cache_options`][pydantic_ai.models.openai.OpenAIChatModelSettings.openai_prompt_cache_options] sets the TTL and the mode: in the default implicit mode OpenAI also places a breakpoint of its own, in explicit mode only the request's breakpoints are cached. A [`CachePoint`][pydantic_ai.messages.CachePoint] adds a breakpoint after a user content block, and [`openai_cache_instructions`][pydantic_ai.models.openai.OpenAIChatModelSettings.openai_cache_instructions] adds one after the static instructions, but none after the `on_change='append'` instructions that follow them. OpenAI writes at most four breakpoints per request and drops the earliest first, so a second instruction breakpoint would push out the one after the static instructions first.

On any model, [`openai_prompt_cache_key`][pydantic_ai.models.openai.OpenAIChatModelSettings.openai_prompt_cache_key] groups requests that share a prefix to improve hit rates.

See [OpenAI prompt caching](../models/openai.md#prompt-caching) for details.

### OpenRouter

OpenRouter passes explicit breakpoints through to Anthropic and Gemini models, and turns them into OpenAI breakpoints on GPT-5.6 and GPT-6 (without TTLs or a tool definition breakpoint, and with no instruction breakpoint when the agent has dynamic instructions): [`openrouter_cache_instructions`][pydantic_ai.models.openrouter.OpenRouterModelSettings.openrouter_cache_instructions], [`openrouter_cache_tool_definitions`][pydantic_ai.models.openrouter.OpenRouterModelSettings.openrouter_cache_tool_definitions], [`openrouter_cache_messages`][pydantic_ai.models.openrouter.OpenRouterModelSettings.openrouter_cache_messages] and [`CachePoint`][pydantic_ai.messages.CachePoint]. Anthropic routes honor the requested TTL. Gemini routes ignore it, use only the last breakpoint in the conversation, and take no tool definition breakpoint. That last breakpoint goes on the closest user or assistant message before the final one, since one at the very end of the request makes OpenRouter's Google Vertex endpoint bill the prompt twice. Gemini's cached system instructions can't change, so put dynamic content in a later user message rather than in the instructions. Other OpenAI models on OpenRouter cache implicitly.

See [OpenRouter prompt caching](../models/openrouter.md#prompt-caching) for details.

### Google

Gemini caches prompts implicitly. [`CachePoint`][pydantic_ai.messages.CachePoint] markers are ignored. To reuse a large, fixed context explicitly, create a cached content resource and pass its name in [`google_cached_content`][pydantic_ai.models.google.GoogleModelSettings.google_cached_content]. The resource then owns the system instructions and tools, so the agent's own instructions and tools are left out of those requests.

See [Google context caching](../models/google.md#context-caching-google_cached_content) for details.

### Other providers

Other providers that cache prompts, such as DeepSeek and xAI, do so implicitly. Some take a hint that keeps related requests on the same cache: xAI's [cache sticky routing](../models/xai.md#cache-sticky-routing) metadata, Mistral's [`mistral_prompt_cache_key`][pydantic_ai.models.mistral.MistralModelSettings.mistral_prompt_cache_key], and the [prompt cache identity](../models/openai-codex.md#prompt-caching) the OpenAI Codex model derives from the conversation.

## How providers cache instructions

[Instructions](../agent.md#instructions) and [system prompts](../agent.md#system-prompts) sit near the start of every request, so where a provider puts them decides what changing them costs. Pydantic AI sends three kinds:

- Static instructions and system prompts, which stay the same for the whole conversation.
- Instructions with [`on_change='append'`](../agent.md#appending-instruction-changes): their first value goes with the static ones, and each change is appended to the history as a [mid-conversation system prompt](../message-history.md#mid-conversation-system-prompts).
- Dynamic instructions that rewrite the prefix when they change.

A mid-conversation system prompt comes after the conversation so far, so on most providers it keeps the whole cached prefix. A rewrite costs what the table below says: on most providers, everything after the tool definitions, and on several the tool definitions too.

| Provider | Where instructions and system prompts go | What a rewrite invalidates | Mid-conversation system prompts | What Pydantic AI does by default |
|---|---|---|---|---|
| OpenAI Responses on OpenAI's API, GPT-6.2 and GPT-6.3 Astra | Leading `input` messages are cached with the conversation. The top-level `instructions` field is read after the conversation and never cached | A change to the leading messages: everything, tool definitions included. A change to the top-level field: nothing | Developer messages in place, which keep the cached prefix | Static and append-mode instructions go in leading `input` messages, instructions that rewrite in the top-level field (see [OpenAI prompt caching](../models/openai.md#prompt-caching)) |
| OpenAI Responses, earlier models | The top-level `instructions` field, cached together with the tool definitions as one block in front of the conversation | Everything, tool definitions included, unless a breakpoint after the static instructions keeps them and the tool definitions (GPT-5.6 and later) | Developer messages in place, which keep the cached prefix | The top-level field. With [`Caching()`](#unified-caching-settings) on GPT-5.6 and later, a breakpoint after the static instructions |
| OpenAI Chat Completions, any model | Leading system or developer messages, cached together with the tool definitions | As on Responses before GPT-6.2: Chat Completions has no field that's read after the conversation | System or developer messages in place, which keep the cached prefix | One system message per instruction part, after the system prompts. With `Caching()` on GPT-5.6 and later, a breakpoint after the static instructions |
| Azure OpenAI (GPT models) | As OpenAI for the same model and API, including GPT-6.2 (but not GPT-6.3 Astra, whose leading-input placement is measured on OpenAI's API only), whose top-level `instructions` field is read after the conversation and never cached, measured on Azure OpenAI | As OpenAI | As OpenAI | As OpenAI, including leading `input` messages on GPT-6.2. Opt out with [`openai_responses_stable_instructions_as_input=False`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_responses_stable_instructions_as_input] |
| Bedrock Mantle (GPT models) | As OpenAI for the same model and API. Whether GPT-6.2 reads the top-level `instructions` after the conversation here hasn't been measured | As OpenAI | As OpenAI | As OpenAI, except on GPT-6.2: all instructions stay in the top-level field until leading `input` messages are measured on this endpoint. Opt in with [`openai_responses_stable_instructions_as_input=True`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_responses_stable_instructions_as_input] |
| Anthropic | The top-level `system`, after the tool definitions | The system prompt and the conversation. The tool definitions stay cached | Native system messages in place on the models that support them, `<system>` blocks in a user turn on the others. Either keeps the cached prefix | One system block per instruction part, after the system prompts. With `Caching()`, breakpoints after the tool definitions, the static instructions and the append-mode instructions |
| Bedrock Converse (Claude) | As Anthropic: the tool definitions, then `system` | As Anthropic: the tool definitions stay cached | `<system>` blocks in a user turn, which keep the cached prefix | As Anthropic, with cache points in place of breakpoints |
| Gemini | `system_instruction` and the tool definitions, cached together in front of the conversation | Everything, tool definitions included | `<system>` blocks in a user turn, which keep the cached prefix, explained by an [announcement](../message-history.md#when-the-announcement-is-sent) in `system_instruction` | The announcement joins `system_instruction` at the first request that needs it, which loses the cached prefix once. [`framing_announcement='always'`](../message-history.md#when-the-announcement-is-sent) sends it from the first request instead, where nothing is cached yet |
| OpenRouter | As the upstream provider. The opening system message is also part of what [provider sticky routing](https://openrouter.ai/docs/guides/best-practices/prompt-caching#provider-sticky-routing) keys on, so changing it can move the conversation to another provider, whose cache is empty | As the upstream provider, or everything when the conversation moves | Native system messages on OpenAI models and the Claude models that support them, `<system>` blocks on the others | With `Caching()`, breakpoints on Anthropic and Gemini models (see [OpenRouter](#openrouter)). An OpenAI Responses model on OpenRouter places instructions as on OpenAI, except on GPT-6.2, where they stay in the top-level field until measured there |
| Groq | On gpt-oss, the models Groq caches, the instructions and tool definitions form one leading developer message | Everything, tool definitions included | On gpt-oss, Groq doesn't keep a later system message in place, so the conversation after the instructions is read again. Other models keep it in place | [In place](../models/groq.md#mid-conversation-system-prompts), except on `openai/gpt-oss-*`, where they go as `<system>` text in a user turn, which keeps the conversation before it cached |
| xAI | System messages and the tool definitions, in front of the conversation. Requests reach the same cache only with [sticky routing](../models/xai.md#cache-sticky-routing) | Everything, tool definitions included | `<system>` blocks in a user turn, which keep the cached prefix | System messages. Sticky routing takes a conversation ID you set on the provider |
| gpt-oss on other hosts | The harmony format puts the instructions and tool definitions in one leading developer message | Everything, tool definitions included | System messages where the host takes them mid-conversation, `<system>` blocks elsewhere | System messages. Where `<system>` blocks are used, the announcement goes out from the first request |

So use `on_change='append'` for instructions that change during a conversation: outside Anthropic and Bedrock Converse, a rewrite costs the tool definitions too, unless a breakpoint after the static instructions keeps them. GPT-6.2's and GPT-6.3 Astra's top-level `instructions` field on OpenAI's API is the one place where rewriting costs less than appending, since it sits after the conversation and is never cached anyway. Azure OpenAI behaves the same, as measured there. Other endpoints that serve GPT-6.2, such as Bedrock Mantle, OpenRouter and OpenAI-compatible providers, keep the instructions in the top-level field until their placement is measured there.

## Cost

On Anthropic and OpenAI GPT-5.6 and later, writing a prefix to the cache costs more than sending it uncached, and reading it back costs much less:

| Provider | Cache write | Cache read |
|---|---|---|
| Anthropic (incl. Bedrock, Vertex AI and Foundry) | 1.25x the input price for the 5-minute cache, 2x for the 1-hour cache | 0.1x |
| OpenAI GPT-5.6 and later | 1.25x for the 30-minute cache, 2.5x for the 12-hour cache | 0.1x |

So a 5-minute or 30-minute cache (1.25x) breaks even after one read, and Anthropic's 1-hour cache (2x) and OpenAI's 12-hour cache (2.5x) after two. A cached prefix is read back by the next request that starts with it before the retention expires: in an agent run with tool calls that's every request after the first, and in a conversation that continues through [`message_history`](../message-history.md) it's every turn that arrives in time. A single request that's never repeated only pays the write premium.

## What invalidates a cache

### Changes under your control

- Minute-precision timestamps or other per-request values in instructions or system prompts. Prefer date-only granularity when the exact time is not required.
- Instructions whose text changes mid-conversation, such as a todo list or memory. Opt them into [`on_change='append'`](../agent.md#appending-instruction-changes) so changes are appended to the history instead of rewriting the prefix, and [keep untrusted text out of instructions](../agent.md#untrusted-instruction-text).
- Reordering or changing tool definitions between steps. A tool that [appears mid-run](../tools-advanced.md#mid-run-tool-additions) is recorded in the message history instead, which keeps the prefix on OpenAI Responses and Anthropic.
- History processors that rewrite already-sent messages on every request.
- Switching models or providers during a conversation. Each provider maintains a separate cache.

On Anthropic models that bind thinking blocks to the prefix that produced them (Claude Fable 5.1 and 5.2, Claude Mythos 5.2, Claude Opus 5.5 and 5.6, Claude Sonnet 5.5 and 5.6 and Claude Haiku 5.5), the same changes mid-conversation cause a 400 error, not just a cache miss: see [Thinking block binding](../models/anthropic.md#thinking-block-binding).

### Provider retention

Provider caches expire after idle gaps. This is unavoidable, but it creates a useful opportunity: schedule history-mutating maintenance for [cache-cold windows](../message-history.md#scheduling-maintenance-into-cache-cold-windows), when the next request would pay the full input price anyway. Each provider's documented default retention is recorded as [`ModelProfile.default_cache_retention`][pydantic_ai.profiles.ModelProfile.default_cache_retention], a longer retention requested through settings is resolved by [`Model.resolve_cache_retention()`][pydantic_ai.models.Model.resolve_cache_retention], and [`prompt_cache_outlook()`][pydantic_ai.profiles.prompt_cache_outlook] takes either to predict whether the next request will find the cache cold.

## Prefix-stability guarantees

Pydantic AI makes the following guarantees about the prompt prefix it sends to providers:

- [Instructions are assembled deterministically](../agent.md#instructions) for each request. Static instructions from `Agent(instructions=...)` always sort first, then dynamic ones with `on_change='append'`, then the dynamic instructions that rewrite the prefix, preserving the stable prefix when that content changes.
- Instructions with [`on_change='append'`](../agent.md#appending-instruction-changes) keep the prefix the conversation started with: a change is appended to the history, and the prefix only moves when a new baseline starts, for example when a block that rewrites changes or the history is compacted. See [Appending instruction changes](../agent.md#appending-instruction-changes) for every case.
- Message history is append-only within a run: Pydantic AI does not rewrite or reorder settled messages. [History processors](../message-history.md#processing-message-history) you add, and capabilities that rewrite history such as [compaction](compaction.md), are the exception.
- The [output mode](../output.md) a structured `output_type` gets when it doesn't pick one is chosen on the run's first request to each model and kept for the rest of the run (except behind a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel], where each model chooses on every request), so a [thinking](thinking.md) setting that changes between steps doesn't add or remove the output tool. A new run, including one continuing the same conversation, chooses again.
- Internal bookkeeping such as run IDs, message timestamps, and deferred-tool flags does not reach the provider wire and therefore cannot move the prompt prefix.
- [Vercel AI](../ui/vercel-ai.md) and [AG-UI](../ui/ag-ui.md) adapter round-trips are tested to reconstruct histories that serialize back to the same provider request for the wire-relevant fields (tool call arguments, thinking signatures). Older UI protocol versions can be lossy — for example, AG-UI versions without a reasoning carrier drop thinking parts, which moves the prefix — so keep the client packages current. `@ag-ui/client` also doesn't send back the activity messages that carry compaction items and tool-availability changes, which moves the prefix too; see [Records carried as activity messages](../ui/ag-ui.md#activity-records).
- Every recorded provider conversation in Pydantic AI's test suite is checked for wire-level prefix stability, so a framework change that starts moving prefixes fails CI in the pull request that introduces it.

## Monitoring cache efficiency

To check that caching works, send a request with a long shared prefix, continue the conversation, and compare the two responses' usage:

```python {title="caching_check.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import Caching

handbook = '...'  # a long document, well above the provider's minimum cacheable length

agent = Agent(
    '{{ anthropic:large }}',
    instructions=f'Answer questions about this employee handbook:\n\n{handbook}',
    capabilities=[Caching()],
)

first = agent.run_sync('How many vacation days do new employees get?')
second = agent.run_sync('And after five years?', message_history=first.all_messages())

written = first.response.usage.cache_write_tokens  # the handbook and the first question
read = second.response.usage.cache_read_tokens  # what the first request wrote
```

The first request writes its prefix to the cache and the follow-up reads it back. A prefix below the provider's minimum cacheable length, between about 1,024 and 4,096 tokens depending on the provider and model, is never cached, so both counts stay at zero. Some providers, such as OpenAI before GPT-5.6, report only cache reads.

Every response's [`RequestUsage`][pydantic_ai.usage.RequestUsage] normalizes `cache_read_tokens` and `cache_write_tokens` across providers, and a run's [`RunUsage`][pydantic_ai.usage.RunUsage] (`result.usage`) sums them over all of the run's requests. `input_tokens` includes cache reads and writes, so `cache_read_tokens / input_tokens` (the `cache_hit_ratio` property) is a comparable hit ratio per request. Compute a run's ratio only when all its requests went to the same model: a ratio aggregated across models isn't interpretable.

When [instrumentation](../logfire.md) is enabled, model-request spans carry a per-request hit ratio and the size of the established cached prefix. A request that loses a meaningful part of the established prefix is recorded as a cache collapse with a classified reason, such as an expired provider retention window or provider-native compaction, and only an unexpected collapse emits a `pydantic_ai.cache.collapse` span event. A request long enough to cache that goes to a model that needs caching configured, with none configured, is flagged as `pydantic_ai.cache.not_enabled`. On Anthropic, `pydantic_ai.cache.requested_breakpoints` and `pydantic_ai.cache.applied_breakpoints` show any [`CachePoint`][pydantic_ai.messages.CachePoint] that was dropped to fit the request's breakpoint limit. See [Prompt-cache health](../logfire.md#prompt-cache-health) for the attributes, thresholds, collapse reasons, and how the established prefix is tracked.

To get the same signals as Python warnings during development and in CI, use Pydantic AI Harness's [Warn On Cache Busts](../harness/warn-on-cache-busts.md) capability: it shares the same detector and classification, and also warns when caching isn't enabled.

These signals detect that a cache was missed, not why. When the hit rate is lower than expected:

1. Check that caching is enabled for the model, and that no provider-specific cache setting overrides the unified one.
2. Check that the shared prefix is above the provider's minimum cacheable length.
3. Compare each response's `cache_read_tokens` and `cache_write_tokens`: writes without later reads mean the prefix changed or expired before it was read.
4. Look for the [changes under your control](#changes-under-your-control) that move the prefix, and check that conversations continue with their full `message_history`.
5. Check whether the gap between requests exceeds the provider's retention, and whether requests of one conversation reach the same cache (OpenRouter's provider routing, xAI's sticky routing, OpenAI's `openai_prompt_cache_key`).
6. Ask the provider: Anthropic's [cache diagnostics](../models/anthropic.md#cache-diagnostics) and OpenAI's [prompt cache diagnostics](../models/openai.md#prompt-caching) report why a request missed.

No warning doesn't prove that caching works: a request that falls short by less than the detection thresholds, a provider that reports no cache usage, or a cache that was never established all stay silent.

## Rules for extension authors

Tool, toolset, and capability authors should preserve the same contract:

- Never mutate the cached prefix during a run.
- Put per-turn dynamic content in the user message, in tool results, or after the last [`CachePoint`][pydantic_ai.messages.CachePoint].
- Keep tool definitions and their ordering stable across steps.
- Use date-only timestamps in instructions.
- Give instructions that change mid-conversation [`on_change='append'`](../agent.md#appending-instruction-changes), which needs an `id` on your capability or toolset, and [keep untrusted text out of instructions](../agent.md#untrusted-instruction-text).
- Send events as [capability parts](custom.md#capability-parts) and current values as [state](custom.md#state), not as changes to the instructions: see [choosing how to tell the model something](custom.md#choosing-how-to-tell-the-model-something).
- Register [framing tags](custom.md#framing-data-in-prompt-text) at import time, not partway through a conversation.
