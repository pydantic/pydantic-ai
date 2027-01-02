# Capabilities and Hooks

Read this file when the user wants reusable agent behavior, provider-adaptive tools, or lifecycle interception.

## Add Capabilities to an Agent

Capabilities bundle reusable behavior and compose automatically.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import Thinking, WebSearch

agent = Agent(
    'anthropic:claude-opus-4-6',
    name='capabilities_agent',
    capabilities=[
        Thinking(effort='high'),
        WebSearch(),
    ],
)
```

Provider-adaptive capabilities to reach for first:

- `Thinking`
- `WebSearch`
- `WebFetch`
- `ImageGeneration`
- `FileUnderstanding`
- `MCP`

To send URL downloads and local web fetches through an egress proxy, use `Egress` (see https://pydantic.dev/docs/ai/production/egress/): it fails closed with no direct fallback, and a launched browser capability raises `UserError` under it.

For stricter safety handling, use `RaiseContentFilterError` to raise `ContentFilterError` whenever a model response has `finish_reason='content_filter'`, including responses with partial text.

Use capabilities when the user wants behavior that should survive model/provider changes.

To add a capability for one run, pass `agent.run(..., capabilities=[...])`. `agent.override(capabilities=[...])` replaces the agent's capabilities for every run inside the block rather than merging with them; to add one there, list the agent's own beside it: `agent.override(capabilities=[*agent.effective_root_capability.capabilities, extra])`; `effective_root_capability` is the innermost active override's set (or `root_capability` when none is), so a nested override keeps the outer one's capabilities. Import `AgentInstructions` from `pydantic_ai` or `pydantic_ai.capabilities` to annotate `get_instructions()`.

## Enable Thinking Across Providers

Use the unified `Thinking` capability or the `thinking` model setting.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import Thinking

capability_agent = Agent('anthropic:claude-opus-4-6', name='capability_agent', capabilities=[Thinking(effort='high')])
settings_agent = Agent('anthropic:claude-opus-4-6', name='settings_agent', model_settings={'thinking': 'high'})
```

Supported effort values:

- `True`
- `False`
- `'minimal'`
- `'low'`
- `'medium'`
- `'high'`
- `'xhigh'`
- `'max'`

Whether the thinking comes back readable is a separate setting: `Thinking(summary=True)` (or the `thinking_summary` model setting) asks the provider for a summary of the model's thinking wherever its API has a switch for it, including on models that think without a `thinking` setting, and `summary=False` asks it to leave the thinking out (the model still thinks and is billed for it). Left unset, a `thinking` that enables thinking already asks for summaries on Anthropic, Claude on Bedrock, Google, and Groq; OpenAI's Responses API only returns a reasoning summary with `summary=True`, since summaries may require organization verification. Use this rather than `anthropic_thinking_display` or `openai_reasoning_summary` unless only one provider matters; those take precedence when set.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import Thinking

summary_agent = Agent('openai:gpt-6.1-sol', name='summary_agent', capabilities=[Thinking(effort='high', summary=True)])
```

Thinking is model parity, not a per-model feature: a `ThinkingPart` from message history is sent back to whatever model you switch to. It rides the provider's own reasoning channel where the part is still usable there — it has to carry the credential that channel checks (a signature, a reasoning-item id) and have come from that same provider — and goes as text where it isn't: in the model's thinking tags for most models, and for the Anthropic family in a `user` message ahead of the assistant turn, wrapped in `<assistant_thinking>`, because Claude copies formatting it finds in assistant turns into the answers your users read. Claude is the exception to sending it back: it refuses another model's reasoning as `reasoning_extraction`, so the Anthropic profile's `drops_carried_thinking=True` leaves out reasoning whose `provider_name` names a provider with another canonical system. Reasoning from Claude's own provider, signed or not, and reasoning with no `provider_name` are still sent, and `drops_carried_thinking=False` sends the rest too. You do not have to strip thinking from history before switching models: the drop only changes the request, never your stored history.

To change effort between runs or steps, change the unified `thinking` setting (a `model_settings` callable or a capability's `get_model_settings`); don't switch to `openai_reasoning_effort`/`anthropic_effort` for it. The framework records each change as a `ModelSettingsDeltaPart` and sends it as a mid-conversation `configuration_update` (OpenAI Responses, GPT-6; OpenRouter, as a content-less `system` message on GPT-6 and recent Claude models) or per-message `output_config` (Anthropic), so the prompt cache survives; elsewhere it goes out as the request-level effort. On Anthropic, a change takes effect at the next user turn with new input, not after a tool-result-only step.

## Configure Prompt Caching Across Providers

Add `Caching()` to every agent you build unless its requests are one-offs that are never repeated. Some models cache nothing unless the request asks them to: Anthropic (incl. Bedrock, Vertex and Foundry clients), Bedrock Claude and Nova, and OpenRouter's Anthropic routes. Without it, those agents pay full price for their instructions, tools and conversation on every request. OpenAI GPT-5.6+ and OpenRouter's Gemini 2.5+ routes cache implicitly and take explicit breakpoints (and on GPT-5.6, cache options) on top. Caching isn't on by default only because it changes cost. Use the `Caching` capability (or the unified `cache` model setting) rather than provider-specific settings like `anthropic_cache` or `bedrock_cache_*`. `Caching` first shipped in 2.55; on an older installed version, set the provider's own settings instead, such as `anthropic_cache_instructions`, `anthropic_cache_tool_definitions` and `anthropic_cache_messages` in `AnthropicModelSettings`, or upgrade.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import Caching

agent = Agent('anthropic:claude-opus-5-5', name='cached_agent', capabilities=[Caching()])
```

Accepted values (the same for `model_settings={'cache': ...}`):

- `True` (the capability's default): cache the tool definitions, static instructions (plus the `on_change='append'` instructions after them, except on OpenAI) and conversation with the provider's default retention, placing breakpoints and using the provider's automatic caching mode for the conversation where one exists
- `False`: disable library-managed caching (the same as unset, but overrides a model-level default); explicit `CachePoint`s and provider-specific settings still apply, and implicitly caching providers still cache
- `'5m'`, `'30m'`, `'1h'`, `'12h'`: cache with a specific retention, snapped to the nearest tier the provider supports (down where a shorter tier exists). Start with the default; Anthropic's `'1h'` only pays off when a conversation commonly continues after more than five minutes, since its 2x writes need two reads to break even. `'12h'` is OpenAI GPT-5.6+ on the Responses API only (2.5x writes)
- `Caching(messages=False)` / `{'retention': ..., 'messages': False}`: cache only the stable prefix (tool definitions, static instructions and, except on OpenAI, the `on_change='append'` instructions after them), not the conversation, for many one-off conversations sharing long instructions or tools

Cache writes cost more than uncached input (1.25x; 2x for Anthropic's 1-hour cache; 2.5x for OpenAI's 12-hour cache) while reads cost about 0.1x, so a 1.25x write breaks even after one read and Anthropic's 2x 1-hour write or OpenAI's 2.5x 12-hour write after two; one-shot requests only pay the premium.

For a single-shot agent (each run is one model request, with no `message_history` and no tool calls), lay the request out so its prefix repeats: static instructions and tool definitions first, and everything that differs per run (the record to classify, the date, the user's name) in the prompt, not in instructions. Then use `Caching(messages=False)`: a request's own prompt is never read back, so caching it only adds write cost, while the shared prefix is read by every later run. It pays when the shared prefix is above the provider's minimum cacheable length and runs arrive within the cache retention. Runs that are rare don't read the prefix back before it expires, so any caching only adds write cost. A prefix below the minimum is never cached, so `messages=False` then does nothing and `Caching()` caches only the per-run prompt. Leave it off in both cases. A run that calls tools sends its prompt again on the next request, so `Caching()` reads it from cache there and pays for itself; keep `messages=False` for runs that make one request.

Provider-specific cache settings (`anthropic_cache*`, `bedrock_cache_*`, `openrouter_cache_*`, `openai_prompt_cache_options`, `openai_cache_instructions`) take precedence: if any is set, even to `False`, the unified value is ignored entirely. Providers that cache implicitly (OpenAI before GPT-5.6, Gemini, DeepSeek, xAI) ignore the setting. Explicit `CachePoint` markers in the message history still work alongside it, except on providers that ignore them (Google, and OpenAI before GPT-5.6).

To debug a low cache hit rate:

1. Check that caching is enabled for the model and that no provider-specific cache setting overrides `Caching()`.
2. Check that the shared prefix is above the provider's minimum cacheable length (about 1,024 to 4,096 tokens, depending on the model).
3. Compare each response's `result.response.usage.cache_write_tokens` and `cache_read_tokens` (`result.usage` sums the whole run): writes without later reads mean the prefix changed or expired.
4. Keep the prefix stable: continue conversations with the full `message_history`, keep tools and their order fixed, keep timestamps and other values that change between requests out of plain instructions (a named `@agent.instructions(name='date', on_change='append')` appends each change to history instead, which keeps the prefix; per-run data can also go in the user prompt), and don't rewrite history that was already sent. On OpenAI `gpt-6.2-sol`, `gpt-6.2-astra` and `gpt-6.3-astra`, the top-level `instructions` field is never cached: Pydantic AI sends static and `on_change='append'` instructions as leading input messages instead, except on requests that set a concrete `openai_previous_response_id` or `openai_conversation_id`. An `openai_previous_response_id='auto'` chain sends them when it starts or resends the history, and leaves them out while it continues.
5. Check the gap between requests against the provider's retention, and that one conversation's requests reach the same cache (OpenRouter provider routing, xAI sticky routing, `openai_prompt_cache_key`).
6. Ask the provider: `anthropic_cache_diagnostics` and OpenAI's prompt cache diagnostics (in `provider_details`) report why a request missed. Instrumented runs record `pydantic_ai.cache.*` span attributes, and the harness `WarnOnCacheBusts` capability warns on unexpected misses.

See [Caching](https://pydantic.dev/docs/ai/capabilities/caching/) for the per-provider mapping.

## Intercept Agent Lifecycle with Hooks

Use `Hooks` for decorator-based lifecycle interception.

```python
from pydantic_ai import Agent, RunContext, ToolDefinition
from pydantic_ai.capabilities import ValidatedToolArgs
from pydantic_ai.capabilities.hooks import Hooks
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models import ModelRequestContext

hooks = Hooks()


@hooks.on.before_model_request
async def log_request(ctx: RunContext, request_context: ModelRequestContext) -> ModelRequestContext:
    print(f'Sending {len(request_context.messages)} messages')
    return request_context


@hooks.on.before_tool_execute(tools=['send_email'])
async def audit_tool(
    ctx: RunContext,
    *,
    call: ToolCallPart,
    tool_def: ToolDefinition,
    args: ValidatedToolArgs,
) -> ValidatedToolArgs:
    print(f'Executing {call.tool_name}')
    return args


agent = Agent('openai:gpt-5.2', name='hooks_agent', capabilities=[hooks])
```

Important hook families:

- run-level hooks (`before_run`, `after_run`, `wrap_run`, `on_run_error`)
- activation hooks (`on_activate`, `on_deactivate`), which fire once per activation of a capability rather than once per run
- node-level hooks (`before_node_run`, `after_node_run`, `wrap_node_run`, `on_node_run_error`)
- model-request hooks (`process_history`, `before_model_request`, `prepare_model_request`, `after_model_request`, `wrap_model_request`, `on_model_request_error`)
- tool-validation and tool-execution hooks, each with `before_*`, `after_*`, `wrap_*`, and `on_*_error` variants
- output-validation and output-processing hooks, each with `before_*`, `after_*`, `wrap_*`, and `on_*_error` variants
- event-stream hooks

For each stage, the entire `wrap_*` chain encloses the `before_*` chain, the core operation with `on_*_error` recovery, and the `after_*` chain. A wrapper that returns without calling its handler skips everything inside, so mandatory authorization belongs in an outer wrapper or outside a short-circuitable cache. Recovered core failures are hidden from wrappers; hook failures and unrecovered core failures propagate through them. The exception is `agent.run_stream()` node handling: `before_node_run` fires before streaming, non-final nodes wrap only later graph advancement, and the final streamed `ModelRequestNode` skips `wrap_node_run`/`after_node_run`.

Within one `Hooks` instance, `before_*`, `after_*` and `on_*_error` functions run in registration order, and registered `wrap_*` functions nest with the first outermost. Across capabilities, `before_*` runs in capability order, `after_*` and `on_*_error` run in reverse (innermost first), and `wrap_*` nests with the first capability outermost. So with `capabilities=[a, b]`, `b`'s `after_*` hooks all run before `a`'s, each instance's in the order they were registered.

In `run_stream()`, `ContextVar` values set by an async `before_model_request` hook are available to later tool, output, and run hooks, as in non-streamed runs. Values set later in that model request may not be; use a mutable attribute on `ctx.deps` for state that must be shared throughout the run.

A request step can make several attempts. `before_model_request` and `wrap_model_request` run once per step; an attempt at another model than the step's resolves agent and capability instructions and model settings (`get_instructions`, `get_model_settings`, callable `model_settings`; not toolset instructions) again with that model as `ctx.model`; `prepare_model_request` runs before every attempt with `request_context.model` set to the model about to serve it, so put model-dependent work (context-window fitting, per-provider translation) there, compaction in `compact_history` (below), and once-per-step work in `process_history` (history processors: its result is sent and becomes the run's history; every capability's runs, in order, before any `before_model_request`; while it runs `ctx.model`, `ctx.model_settings` and `ctx.model_request_parameters` are the request as it enters the step, not the model a `before_model_request` or an attempt picks) or `before_model_request` (injected messages, request-only changes). Changes `prepare_model_request` makes to `request_context` are for that attempt only; changes through `ctx.messages` (the persistent history) persist and aren't rolled back for another attempt, for state that doesn't depend on the attempt. Raise `RetryModelRequest()` to re-run the same model, or `RetryModelRequest(model)` to move to another, from `on_model_request_error` (the attempt raised), `after_model_request` (reject the response), or `prepare_model_request` (switch before sending). `request_context.attempt` counts attempts from 1. Unlike `ModelRetry`, the model sees no retry prompt and `usage.requests` counts the step once; rejected responses stay out of history but their tokens count. On a streamed request, a response rejected from `after_model_request` has already reached the consumer, so the step's stream reports a `ModelResponseRejectedEvent` and streams the next attempt after it; raising it on a response the consumer stopped reading or cancelled before it ended, or that `run_stream()` is streaming, is a `UserError`. The `ModelFallback` capability is built on this.

Compaction has its own hook. Any hook or tool calls `ctx.request_compaction(reason=..., focus=...)` (a call while one is pending merges into it: the more important reason wins, `manual` > `model_requested` > `context_overflow` > `model_switch` > `threshold` > `cache_expiry` > custom, and both focuses are kept), and the next attempt, after `prepare_model_request` (and so after that model's instructions and settings are resolved), calls the capabilities' `compact_history(ctx, request: CompactionRequest) -> CompactionResult | None` with `request.conversation_request` describing the conversation's own request: its `model` is the one serving the attempt (use that, not `ctx.model`), with the `settings` and `parameters` it will be sent with, for handlers that compact from that request (native compaction, which can read its prompt cache, on OpenAI by default only for `gpt-6.1-sol` and its dated snapshots on `api.openai.com`; cache-reading summaries); a handler with its own summarizer model ignores it. `request.messages` is the run's history as this request shows it: hooks' request-only substitutions (copies standing in for history messages) applied, their request-only insertions left out. The committed history gets the persistent originals of kept messages, and the request sent gets the insertions back, so request-only content never becomes history. Capabilities are asked in order and the first result wins; return `None` to leave it to the next one. `ctx.request_compaction(capability=cap)` (the object the agent was given) asks only `cap`, or a wrapper holding it, and `fallback=True` lets the others try after it declines (`fallback` without `capability` raises `UserError`); merged requests are for any capability if either was, else for both capabilities; hooks see the scope on `request.capabilities`/`request.fallback`. The result's `messages` must contain its `part` (a `CompactionPart` with a summary or encrypted content) as their latest compaction part and end with the request being answered, and a summary in a `ModelRequest` must come after the history's opening `SystemPromptPart`s (keep the standing system prompt first); set a stable `handler` id, the compaction's `usage`, and `kept_from`, the index where the messages kept unchanged from the end of the input start. The compacted history is kept only if the attempt is accepted: under `ModelFallback`, a failed attempt's compaction is discarded and redone for the next model, and a `ModelAPIError` from `compact_history` fails the attempt so fallback moves on. A `ModelContextWindowExceededError` before any output is compacted with reason `'context_overflow'` and retried once on the same model, before `on_model_request_error` (so `ModelFallback` doesn't move on). Kept compactions are on `result.compactions` as `CompactionRecord`s (`replaced`/`summarized` are in-memory only; `part_message_index`/`part_index` locate the part in the compacted history, and a store rebuilds the summarized messages from its own pre-compaction history with `messages_before`, `messages_after` and `kept_from`); `new_messages()` excludes what they summarized. Core emits `CompactionStartEvent` (dispatched immediately; `event.cancel()` skips this compaction) and `CompactionEndEvent` around the hooks; the end event's `record` is the `CompactionRecord` that `result.compactions` gets if the attempt is kept, plus `tokens_before`, `summary_tokens` and `usage`. Inside a durable unit (a tool in a Temporal activity), `request_compaction` raises; call it from a capability hook. Core records on-demand capability loads and tool search discoveries a compaction dropped again after it.

`CompactionThreshold(fraction=..., tokens=..., context_window=...)` is the built-in trigger: in `prepare_model_request` it estimates the request's tokens (the latest response's reported usage, plus ~4 characters per token for what came after; a response from before the latest compaction, or one the compaction kept, isn't used) and calls `ctx.request_compaction(reason='threshold')` past `fraction` of `request_context.model.context_window` (0.85 when neither is set) or past `tokens`. With an unknown window and only `fraction`, it doesn't compact and warns once. It only asks, so add a handler; `capability=cap` (and `fallback=`) scopes its requests to `cap`, and a scoped threshold has no default `id`, so it sits next to an unscoped one. Under durable execution it decides in workflow code with no activity of its own, measuring with the window the latest durable model request recorded on its response (`__pydantic_ai__` metadata) for the serving model, so a replay decides the same; on a run's first request it uses the live window and warns once, so pass `context_window=` or `tokens=` for full stability.

`NativeCompaction()` is the built-in handler: it calls `request.conversation_request.model.compact_messages()` with the conversation's own settings and tools, so it can read the prompt cache, when the model's profile has `supports_compaction_on_demand` (OpenAI Responses on OpenAI/Azure, Anthropic's on-demand Claude models), and returns `None` otherwise, including for a `FallbackModel`. On OpenAI, only the tools, reasoning, text verbosity and `parallel_tool_calls` go along, by default only for `gpt-6.1-sol` and its dated snapshots on `api.openai.com`; the profile flag `openai_responses_compact_supports_conversation_fields` turns them on or off for a model or endpoint. They're left out whatever the flag says in some cases, such as a `tool_choice` other than `'auto'`, output sent as a `text.format`, a `focus`, or a tool that isn't a function tool or the computer tool, tool search and OpenAI's own MCP tool (`MCPServerTool`) included. `NativeCompaction` keeps the turn being answered (the request, plus the response whose tool calls it answers) after the provider's `CompactionPart` response. A `focus` goes to `compaction_instructions='replaces_prompt'` models (Anthropic) as instructions; on `'system_prompt'` models (OpenAI), where instructions replace the system prompt and lose the cache, it declines a focused request unless `focus_as_system_prompt=True`. `OpenAICompaction(stateless=True)` requests compaction at its trigger and serves it with the same mapping on any `OpenAIResponsesModel`, dropping a focus it can't send instead of declining. Compaction is always part of a run: besides `ctx.request_compaction()`, request it from the run handle (`agent_run.request_compaction(...)` in an `iter()` loop, or on the `run_stream_events()` iterator once started), or pass `compact=True` / `compact={'reason': ..., 'focus': ...}` (`CompactionOptions`) to `run()`, `run_sync()`, `run_stream()`, `run_stream_sync()`, `run_stream_events()` or `iter()` to compact before the run's first request, e.g. for a `/compact` command. The full lifecycle runs (`after_run` included) and the record lands on `result.compactions`. To compact without continuing the conversation (e.g. while the user is idle, before the prompt cache expires), `await agent.compact_history(messages, focus=..., reason=...)` runs a run that ends after its compaction step, sending no model request (`after_model_request` doesn't run; `after_run` gets an `output` of `None`), and returns a `CompactionRunResult`: `all_messages()` is the compacted history, `new_messages()` the messages that weren't in the given history (what the compaction wrote, up to its record's `kept_from`, plus a message a hook queued), plus `compactions` and `usage`. If nothing compacts, the history comes back as given (plus any queued message) with empty `compactions` (an agent with no `compact_history` hook also warns); a history ending with unanswered tool calls or a suspended response raises `UserError`.

`ModelRetry` from `after_model_request` or `wrap_model_request` rejects a streamed response too, and asks the model again with feedback, except under `run_stream()` once the response streamed as final output, which raises `UnexpectedModelBehavior` when the `async with` block exits instead. On a streamed request, `after_model_request` runs once the model stream ends, before the step's stream ends, so its rejection reaches the stream's consumer as a `ModelResponseRejectedEvent` right after the rejected response's events; the run then counts the response's usage, rather than when the consumer leaves the stream. A `ModelRetry` that `wrap_model_request` raises after its handler returned is reported at the start of the next request's stream. When it uses up the output retry budget, there's no next request: the run reports it to `@on_event` listeners and the run's event stream before `UnexpectedModelBehavior` propagates, but a node stream read through `iter()` doesn't get it. When `wrap_model_request` cuts a streamed response short to answer with its own (`SkipModelRequest`, like a parallel input guardrail that blocks), the event comes between the two, with a `ModelRequestAttempt` as its `reason`.

Changing what the model sees from `before_model_request`:

- Steering message the model sees now and that stays in the conversation: `ctx.enqueue(part)` with a `DataCapabilityPart` or `InstructionCapabilityPart` subclass (see [INPUT-AND-HISTORY.md](./INPUT-AND-HISTORY.md)). It goes into the request being prepared and into history, as its own `ModelRequest`.
- Context the model should read before the user's question (stored memory, the current plan at the start of a run): `ctx.enqueue(part, placement='before_prompt')` with a `DataCapabilityPart` subclass. It goes into the request being prepared, right before its `UserPromptPart`, and into history; cache-neutral, since that request hasn't been sent. A request with no user prompt (tool results) gets it as with the default `placement='append'`. Only data parts: instructions, system prompts and plain user content raise `UserError`.
- Reminder true only for this request: `ctx.enqueue(...)` with an `InstructionCapabilityPart` subclass, created with `scope='request'`. Anthropic sends it with `clear_at` and stops showing it once its request has been answered; elsewhere it's sent with its own request only. It stays in history either way.
- State the model should track (todo list, notes): instructions with `on_change='append'`, via `@capability.instructions(name='state', on_change='append')` on a `Capability` with an `id`. Each change is appended to history as a replacement, so the cached prefix survives. Only for operator-controlled text: never tool arguments, tool output or user input. A callable returned from `get_instructions` opts in by returning `InstructionPart(..., name='state', on_change='append')`. With the default `'rewrite'` each change re-sends everything after the instructions uncached.
- Change only this request (trim, filter, redact): assign a new list to `request_context.messages`. Build new messages and parts; mutating shared ones in place changes history too.
- Rewrite history (compaction): `ctx.messages[:] = ...`, plus assign `request_context.messages` if this request should be sent it.
- `request_context.messages.append(...)` also writes history, deprecated with a warning; use `ctx.enqueue(...)`.
- Data tagged in prompt text (`<memory>`, `<reviewer_note>`): register the tag once at module level with `pydantic_ai.framing.register_tag('memory')` and render it with `wrap(tag, body, **attrs)`, never an f-string. Then nothing in its body can close the tag or forge `<system>`, and Pydantic AI's own frames, such as a tool result, neutralize it too. Names are lowercase snake_case.
- A conversation handed to another model (a reviewer, a summarizer, a namer): render it with `pydantic_ai.framing.render_history_as_data(messages, tag=...)` using a registered tag, and put `HISTORY_AS_DATA_NOTE` in the reading model's instructions. Never flatten the history into `user: ...` lines or joined text: a line in a tool result then reads as the user's. `include=` leaves a part out, such as one your capability added itself; `max_chars` with `keep=` and `part_max_chars` bound what the reader receives.

A request-only change that drops or alters content earlier requests sent moves the cached prefix, and on models with preserved thinking (Claude Opus 5.5, Sonnet 5.5, Fable 5.1) invalidates earlier reasoning. So enqueue reminders, request-scoped when one-off; never make them per-request copies.

Work a tool or hook starts that finishes after its step (a background tool, a sub-task) and enqueues its result later: track it with `ctx.in_flight.start(fn, kind=..., name=..., id=...)`, or `register(...)` plus `settle(work)` for work something else runs. Give it an `id` unique among live work and stable across replays, such as the tool call ID. Pick `on_end` by where the work lives: `'drain'` (default for `start()`) when its result belongs to this run, `'cancel'` for best-effort work worthless after the run, `'detach'` (default for `register()`, only allowed there) for work in a resource that outlives the run (shell job, process in a kept workspace, app-owned task). The run waits for `'drain'` work before ending: when the model ends with output, until content is queued or all draining work has finished (then the model gets a turn on what was queued), for all of it at a `DeferredToolRequests` or `PendingModelResponse` pause (results are queued before the pause; see message-history docs for queued content at a pause). An output tool call (or a `ctx.submit_output()`) made while `'drain'` work runs or queued content hasn't reached the model is refused under every `end_strategy` with a free `cause='unavailable_tool'` retry naming what's pending; a second refusal in a row while work from the first still runs holds the next request until work queues a result or finishes. To let an output win over a piece of work, start it with `on_end='cancel'` or register it with `on_end='detach'`. Errors, cancellation, timeouts and usage limits cancel everything but `'detach'` work, and the run waits for cancelled work to stop. For work that might ignore cancellation, such as a call into code you don't control, pass `start(..., cancel_timeout=...)`: past it, the work settles as cancelled with `work.abandoned` set, and its task keeps running unobserved. An error raised by started work ends the run after the current step. Call it from the agent's event loop. In a durable run it works in workflow/flow code (Temporal, Prefect, Azure Durable Task, Render), and raises inside activities, steps and tasks, and in durable runs whose engine identifies recorded units by start order (DBOS, Hatchet, AWS Lambda, Absurd, pgtask; see #16537); work started there is workflow code and must be deterministic. A durable wait for an external event (a `HandleDeferredToolCalls` token handler, `AskUser`) cancels `'cancel'` work first, and returns only once `'drain'` work (other than the work waiting) has finished too.

From tool-validation and tool-execution hooks you can raise `ModelRetry` (the model should retry the call) or `ToolFailed` (the call is done and failed — the model sees the result and adapts, without consuming the retry budget) to redirect a tool call in one place instead of per tool.

An `on_*_error` hook only covers its stage's core operation. `ModelRetry` raised by a `before_*`, `after_*`, or `wrap_*` hook therefore bypasses it. From a core operation, `ModelRetry` is passed to `on_tool_validate_error` and `on_output_validate_error`, but bypasses `on_model_request_error`, `on_tool_execute_error`, and `on_output_process_error` as control flow. `ToolFailed` bypasses the tool-validation and tool-execution error hooks; from the core model call or core output processing it is an ordinary exception passed to the corresponding error hook.

For deferrals (`ApprovalRequired`, `CallDeferred`), the rule is that a tool call can only be deferred once its arguments have been validated, so a call with invalid arguments is retried instead of reaching whoever resolves it. So they are allowed from `after_tool_validate`, from `wrap_tool_validate` after `handler()` returns, and from every tool-execution hook — prefer `before_tool_execute`, since deferring after the tool body ran means its side effects happened and its result is discarded. Raising one from `before_tool_validate`, from `wrap_tool_validate` before `handler()`, or from `on_tool_validate_error` is a `UserError`. An `args_validator` deferral is held until `after_tool_validate` runs, but a `wrap_tool_validate` deferral raised after `handler()` returns happens after that gate has already completed. For a per-tool decision, use the tool's `args_validator` instead of a hook. An external tool's calls are executed outside the run, which can't approve them, so `ApprovalRequired` raised while validating one is a `UserError`: raise `CallDeferred` with the `metadata` its executor needs instead.

Whoever resolves a deferral sees the model's arguments on the `ToolCallPart` and what validation made of them, hook rewrites included, in `DeferredToolRequests.validated_args` (keyed by `tool_call_id`, JSON-compatible). Approving the call validates the model's arguments again, hooks included, so a hook whose output isn't determined by the arguments alone can give the tool something other than what was shown. To change arguments around an approval, rewrite them in `before_tool_execute` (for a `requires_approval=True` tool it runs only once the call is approved), or have the resolver pass `ToolApproved(override_args=...)`, which goes through validation, hooks included.

Use hooks when the user wants observability, auditing, or light interception without adding a new abstraction.

## Publish and React to Capability Events

A capability announces things to other capabilities and to the host application with `CapabilityEvent`, not with the application-owned `CustomEvent` covered in AGENTS-CORE.md. The split is enforced: emitting a `CustomEvent` from a capability raises `UserError`, and so does emitting a `CapabilityEvent` from application code.

Define each event as a dataclass subclass carrying a namespace, and await `ctx.emit(event)` from an async capability hook or a tool the capability contributes. The namespace plus the event name form the serialized `kind` (`workspace.file_read`), which is the wire identifier, so a published capability should pin `name=` on each event. The payload can't reuse the envelope's field names: `data`, `capability_id`, `tool_call_id`, `tool_name`, and `event_kind` are rejected at class definition.

React with `@on_event(SomeEvent, OtherEvent)` on an async capability method; a bare `@on_event` sees every `AgentStreamEvent`. Listeners run in capability order, then definition order, and the emitting capability receives its own events. This is the way to coordinate two capabilities without a shared object between them.

Always name the classes when you can. They are what lets dispatch skip a capability without descending into it — a bare `@on_event`, or an overridden `on_event()`, opts that capability into every event in the run. Override `listens_to(event)` alongside a custom `on_event()` if you can report something narrower.

Capability events reach the agent run event stream, and a realtime session's, but UI adapters do not forward them, since they are internal signals. One emitted from `after_run` comes after the stream has ended, so as in `iter()` only the listeners of a `dispatch='immediate'` event receive it; emitting there is still safe, in a realtime session too. To surface one to a frontend, react to it from application code and emit your own `CustomEvent` with the public payload.

For application-level listening, prefer `@agent.on_event(SomeEvent)` — it takes the same event classes, filtering and `timeout=` as `Hooks.on.event` without a separate capability, runs after the capabilities' own listeners, and survives an overridden root capability. Reach for a `Hooks` capability when you also want hook families other than events, or when you need to choose where it sits among the other capabilities.

An event class can declare `dispatch='immediate'` when listeners must act before the emitter continues — a decision event, where a listener mutates a field the emitter then reads. Default dispatch delivers the event at its stream position instead, keeping listener work off the emitter's latency path.

```python
from dataclasses import dataclass
from typing import Any

from pydantic_ai import CapabilityEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability, on_event


@dataclass(kw_only=True)
class FileReadEvent(CapabilityEvent, namespace='workspace', name='file_read'):
    path: str


class Watcher(AbstractCapability[Any]):
    @on_event(FileReadEvent)
    async def _on_read(self, ctx: RunContext[Any], event: FileReadEvent) -> None:
        if event.path.endswith('AGENTS.md'):
            ctx.enqueue('Follow the instructions in the discovered AGENTS.md file.')
```

## Build a Custom Capability

Subclass `AbstractCapability` when the user wants reusable behavior that combines tools, hooks, instructions, or model settings into one package.

Reach for a custom capability when:

- the same bundle should be reused across multiple agents
- `Hooks` alone is not enough
- the behavior should be installable or declarative

Keep custom capabilities focused. If the user only needs one tool or one hook, do not introduce a capability.

To show what a capability does in the run's trace, use `ctx.instrumentation.open_span(name)` (work that takes time and can fail), `ctx.instrumentation.record_decision(name)` (a choice that changed the run, such as a refusal) and `ctx.instrumentation.annotate_tool_call(attributes)` (add attributes to the tool call's span, in tool hooks and tool bodies), on the hook's or tool's `ctx`. They are for capabilities and stamp every span with `pydantic_ai.capability.id` and the class's `telemetry_namespace` as `pydantic_ai.capability.namespace`; set `telemetry_namespace` (snake_case, e.g. `'acme.no_deletes'`) and start every `attributes`/`content` key with `<namespace>.` (`pydantic_ai.<namespace>.` for `pydantic_ai`/`pydantic_ai_harness` capabilities) or a standard OpenTelemetry prefix (`gen_ai.`, `error.`, `exception.`, `http.`, `url.`, `server.`, `file.`, `process.`), else a `UserError`; application code (a tool registered on the agent) gets a `UserError` and uses `logfire.span` or its own tracer instead. For work that outlives the tool call that started it (a background task), use `open_span(name, parent='run', link_tool_call=True)`: the span goes under the run span and links to the call's `execute_tool` span; `parent=None` starts a new trace. To unit-test a hook by calling it directly, pass it `RunContext(...).attributed_to(capability)`: a bare `RunContext` acts as application code and gets the same `UserError`. To attribute what code a capability runs but doesn't register (a strategy it delegates to) records, read `ctx.attributed_capability_id`: the run id of the capability whose hook, tool or `get_wrapper_toolset` toolset is running, or `None` in application code; it is provenance, not authorization. Pass anything that can quote run data (arguments, prompts, paths, error messages) as `content=`: it is recorded only when the run's `include_content` allows it. Prefer these to `ctx.tracer.start_span(...)` with a hand-written `ctx.trace_include_content` check: they do nothing in an uninstrumented run, record `content=` only when the run allows it, and record an error's type but not its message when content is off.

Give a capability an `id` when its instructions should be addressable. You declare `InstructionPart.name`; the framework issues `InstructionPart.id` as an `InstructionId`, whose source identifies the agent, toolset, or capability and whose optional name identifies one named part. It renders and serializes as `agent`, `toolset:<id>`, `capability:<id>`, or one of those followed by `:<name>`. Compare the structured source and name in Python; use `str(part.id)` only when a persisted string key is required. Naming a part whose source has no `id` of its own leaves `id` as `None`: the name still travels with the part, but nothing addresses it.

### State the Model Sees

This state is generated and model-visible: a function computes it from the run context when each model request is made (looking something up, reading a cache, reading `deps`) and the model is shown what it returns. It is not a capability's own stored state: a capability's own run state, the working state it keeps for itself during a run, is never sent to the model; a state function can read it and return the part the model should see.

Values go in state, never in instructions. For a value your code reads at run time rather than writes itself, even one that never changes (the current user's name, a UI's state, a document the application has open, a tool's structured result), register a function with `@agent.state(authority=...)` next to `@agent.instructions`, or have a capability state it with `get_state(ctx)`, instead of enqueueing parts by hand, rewriting instructions from `deps`, or resending it in full. `@agent.state(authority='user') def current_user(ctx) -> str: ...` states `current_user` (the function's name, like a tool's; pass `key=` for another); `authority` is required, the function may be sync or async and may leave out `ctx`, two functions for one key raise `UserError`, and `@capability.state(...)` does the same on a `Capability`. It returns a mapping from key to the current value (text, `StructuredContent`, or anything JSON-serializable), is read before every model request, and Pydantic AI records it in history as a `StatePart` per key: an unchanged value adds nothing, a change is sent as a JSON Patch (JSON) or a unified diff (text) when that's shorter, the full value comes back after eight changes in a row and after a compaction, and a key the capability leaves out of the mapping (or returns as `None`) is withdrawn, while an empty string, mapping or list is stated as a value. Both decorators also take `description=` (what the value is: stored as `StatePart.description`, not in the value, and sent in the application's voice, in the note below `'operator'` or on the line before the value at it; a kind's `description=` is the default for its statements), `render=` (value to `StructuredContent`, to render it as text other than compact JSON; a change is then a text diff), `on_change='append' | 'rewrite'` and `placement='before_prompt' | 'append'`. Keys are letters, digits and `_.:/-`, so a file path like `repo_context/src/AGENTS.md` works. A `StatePart` returned as a value, or enqueued from a capability's hook or tool, may leave out `key` (from `get_state`) and `source` (it takes the capability's authority); a plain agent tool must pass `source=`. An operator value that looks like a framework frame is stated as data with no authority instead, its note naming the file's author for a `WorkspaceSource` value and the capability otherwise. Use `@capability.state` on a `Capability(id=..., defer_loading=...)` when the state should come and go with that capability (unloaded, by `ctx.unload_capability()` or a compaction that leaves out its load, its keys are withdrawn; loaded again, they're stated again); its `get_state(ctx)` returns what its state functions state, so a subclass or `WrapperCapability` that overrides `get_state` can call `super().get_state(ctx)` and filter or add keys. `get_state` may be `async def`; `super().get_state(ctx)` returns an awaitable when a state function it calls is async, so make such a relay `async def` and await it when `isinstance(state, Awaitable)`. Only for a custom change format or a kind you read back by class, a `StatePart` subclass (`class Basket(StatePart, namespace='shop', description='The items in the basket.')`: no `tag` needed, it's framed in a tag of its name; `note=` is refused, `description` builds it; returned as a key's value) can override `render_change(self, previous: Self) -> str | None` to describe a change in its own plain-text format instead of a JSON Patch or diff (`None` sends the full value, `super().render_change(previous)` the default JSON Patch or diff, labelled as one); it's sent as the `custom` change format when shorter than the full value. Under durable execution, `get_state()` and an `@agent.state` or `@capability.state` function run in workflow code, and again on every replay, so they must be deterministic: read values from `deps` or fetch them through a `@durable_operation`, never a clock, randomness or direct I/O.

```python
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability


@dataclass
class Deps:
    ui_state: dict[str, Any]
    document: str | None = None


@dataclass
class OpenDocument(AbstractCapability[Deps]):
    def get_state(self, ctx: RunContext[Deps]) -> Mapping[str, Any] | None:
        return {'document': ctx.deps.document} if ctx.deps.document else None


agent = Agent(
    'anthropic:claude-opus-4-7',
    name='state_agent',
    deps_type=Deps,
    capabilities=[OpenDocument(id='open_document').with_authority('none')],
)


@agent.state(authority='user')
def ui_state(ctx: RunContext[Deps]) -> dict[str, Any]:
    return ctx.deps.ui_state
```

The capability's `authority` (lowered by `with_authority()`) is the state's: `'operator'` is the application's voice with system authority, sent as an instruction change is (a mid-conversation system message where the model supports one, else a `<system>` block in the user turn), below it framed data on the user channel behind a note saying where it came from. Each statement is its own part in the request being sent when it changed (mid-run too, with a tool's results): right before the user's prompt by default, after the instructions and system prompt the request opens with (an appended instruction change still follows the prompt), after it with `placement='append'` (on the `StatePart`, `@agent.state` or `@capability.state`), and at the end of a request without a user prompt, such as one carrying tool results. State doesn't join the system prompt: in the conversation's first request (where the standing prompt is), unless that request holds nothing but system prompts, what it says in system voice goes after the first non-system part on models with mid-conversation system messages. `@agent.state` and `@capability.state` have no default authority: pass `authority='user'` for anything the user wrote or controls (their name, a UI's state), `'none'` for what a server or tool reported, and `'operator'` only for state your own code decides. Read the latest value with `StatePart.current(messages, key)` (the last statement; no patch is applied), and use `ctx.enqueue(StatePart(key=..., content=..., source=...))` only for code that learns a value mid-step: the same recording applies, so a copy of a value the model already has is dropped. A `get_state()` value can be a `StatePart` to give one key its own source or kind, such as `{'ui_state': StatePart(content=..., source=UserSource())}`: it takes the key it's returned under, so leave out `key` (a different one raises `UserError`). A `StatePart` subclass for a kind of its own (`class CheckoutStep(StatePart, namespace='shop', description='The step of the checkout.')`) needs no `@dataclass`, and takes no `tag` or `note`: it's framed in `<pyai:data kind="shop.checkout_step" ...>`, and `description=` goes in the note. `on_change='rewrite'` sends only the latest statement of a key and leaves the earlier ones off the request, which moves the prompt cache from the first one it leaves off; keep the default `'append'` otherwise. A client that holds the history gets the full value each request, because `sanitize_messages` drops capability parts: keep the history on the server for changes. To size a state value to a budget, subtract `part.frame_overhead()` rather than a copy of the frame: what a full statement adds around the value at the part's authority (the `<pyai:data>` tags and line breaks below `'operator'`, the `<pyai:context>` element and its sentence at it), measured on a part built with its key, source and a placeholder value with a line break in it for a multi-line value.

Under durable execution, override `durable_traits()` to return a `DurableTraits` (from `pydantic_ai.capabilities`) when the capability has special needs: `runs_concurrent_work=True` if it runs durable work alongside the run's own (a parallel guard, sub-agents), `operations_need_id=False` if an id-less instance binds no `@durable_operation` methods (it must then refuse its own id-less durable runs), `safe_at_runtime=True` if it only observes the run and may be passed to `agent.run(capabilities=[...])` inside a workflow. `replay_patches` lists the replay patch IDs its `for_run` asks `replay_patched` about: the run asks each once, before any `for_run`; list only patches first asked at the start of a run, or new ones. `deferred_replay_patches` lists patches the capability first asks when loaded mid-run (say, in `on_activate`): the run asks them up front only when it's deferred, directly, through a wrapper, or in a deferred group. Return the same value for the same instance; a container declares only its own traits, and a wrapper forwards the wrapped one's except `safe_at_runtime`. A capability that can't run durably at all overrides `durable_unsupported_reason(spec)` instead.

### Set Up and Tear Down With `on_activate` and `on_deactivate`

`before_run` and `wrap_run` run once, when the run starts, for the capabilities active then; a deferred capability loaded mid-run (by the model's `load_capability` or `ctx.load_capability()`) never gets them. Put what a capability sets up for itself, and that must also work when it's loaded mid-run, in `on_activate(ctx)`, and release it in `on_deactivate(ctx)`; keep `before_run` for checks that concern the run as a whole.

| When | `on_activate` | `on_deactivate` |
|---|---|---|
| Always-on, or deferred and already loaded in the history the run resumes from | As the run's first step begins | At run end, or earlier if unloaded |
| Deferred, loaded by the model | In the `load_capability` call, after its toolsets are entered | When unloaded or at run end |
| Deferred, loaded from code | Where the request that carries the load is prepared | When unloaded or at run end |
| Run fails or is cancelled | | Shielded from enclosing AnyIO cancel scopes. Direct `asyncio.Task.cancel()` can interrupt cleanup and skip later hooks. |

- `ctx.unload_capability()` ends the activation when the unload takes effect. `on_deactivate` runs then instead of at run end, and reloading calls `on_activate` again.
- Toolsets are entered before `on_activate` and exited after `on_deactivate`; capabilities deactivate in reverse order of activation, before `after_run`, once the run's `ctx.in_flight` work that doesn't outlive it has stopped.
- `on_activate` runs with the toolsets already entered, so a check meant to keep them from connecting belongs before the load, not in `on_activate`.
- A raising `on_activate` fails a load by the model like a toolset that can't be entered (readable `load_capability` failure, capability stays unloaded, no `on_deactivate`; a `UserError` or `AgentRunError` is raised as it is); elsewhere (run start, a load from code) it's raised from that step's node, so `on_node_run_error` and `on_run_error` see it and can recover the run.
- At run end, `ctx.run_error` in `on_deactivate` is the exception the run is ending with, from its body or raised while ending it (`None` on success, and on a mid-run unload); `on_run_error` and `wrap_run` run after it and can still recover the run: use it to drop a cleanup error when the run already failed, as `wrap_run` can.
- Every `on_deactivate` runs even if another raises; the failures are raised afterwards, as an `ExceptionGroup` if several. An unload propagates cleanup errors from that step without repeating cleanup at run end. A cancelled run still raises its cancellation, not those failures.
- Don't rely on `on_activate` running in the task `on_deactivate` runs in: in an agent run it never does (at run start it's the first step's node's task, for a load by the model the `load_capability` tool call's own task), so a `ContextVar`, task group or cancel scope it sets up doesn't last until `on_deactivate`. Start background work on `ctx.in_flight` and keep what `on_deactivate` needs on the capability instance.
- Both run in workflow code on durable engines, with `before_run`'s I/O rules: I/O goes through `@durable_operation`s. Whether they fire is decided from message history, so a replay fires them at the same points. An engine that suspends a run by ending it (AWS Lambda, Absurd, pgtask) doesn't fire `on_deactivate` at the suspension, nor roll back a load it interrupts: it fires once, at the end of the resumed run, on the resumed run's own copies. So on an engine whose worker keeps running (Absurd, pgtask), what `on_activate` set up in memory before the suspension isn't released: don't hold process resources that need an explicit release there. Toolsets still exit at the suspension. A realtime session is a run and fires them too.
- `Hooks` registers them as `hooks.on.activate` and `hooks.on.deactivate`.

### Set Up Lazily

A deferred capability may be loaded mid-run or never, so start resources when it becomes active:

1. Put resources in a toolset the capability owns (`get_toolset()`), or start them on first use. Owned toolsets are entered at activation, and a failure to enter one when the model loads the capability is a readable load failure. A resource started on first use must still be released in `on_deactivate` or the owned toolset's `__aexit__`. Never start resources in `__init__`, `for_run`, `before_run` or `wrap_run`.
2. `before_run` is a check, not setup: it never runs for a capability loaded mid-run. Other setup goes in `on_activate`/`on_deactivate` (above).
3. Instructions that need I/O belong in the capability's own instructions; a deferred capability's are resolved at the load.
4. Don't wait inside a hook for the capability to be loaded: a deferred capability's per-step hooks are skipped until it's active. In a toolset's `prepare` callback or another capability's hooks, check the deferred capability's ID, for example `'ledger' in ctx.active_capability_ids`.
5. Per-run state lives on the run, not the shared capability instance (see the next section).

| Hook | Runs | Use it for |
|---|---|---|
| `for_run` | Once per run, before any run hook | A fresh instance for per-run state; no resources |
| `before_run` | Once, as the run starts, for capabilities active then | Run-wide checks, not setup |
| `wrap_run` | Once, around the whole run, for capabilities active when it starts | Wrapping the run (tracing, timing), not setup a mid-run load needs |
| `on_activate` | Each activation, including a mid-run load | Setup that isn't a toolset |
| `on_deactivate` | Run end, also on failure or cancellation, or earlier when it's unloaded or a per-step `DynamicCapability` drops it | Releasing what `on_activate` set up |
| `after_run` | After the run produces a result | Changing the result, not cleanup |
| Owned toolset `__aenter__`/`__aexit__` | Before `on_activate` / after `on_deactivate` | Connections and processes the tools use. Overlapping runs can enter the same toolset. For shared resources, lock the entry count and resource changes, open on first entry and close on last exit. |

### Isolate Mutable State Per Run

Assume a capability instance may outlive and be reused across runs, including concurrent ones. Mutating its fields from hooks, tools, dynamic callables, or other code executed during a run will therefore share state across sequential and concurrent runs.

Before adding an instance field, classify it as immutable configuration, a deliberately shared concurrency-safe resource, or per-run state. Declare per-run state as a `ClassVar[CapabilityState[S]]` and read it with `self.<name>(ctx)`, typed `S`: the run holds the value, the first read creates it with the factory (called with no arguments), and each run gets its own. To update state, return a fresh mutable object and change it in place. There's no setter. For direct hook tests, call `ctx.with_capability_state()` on a hand-built context and reuse the returned copy across calls. Don't keep state on `self`, don't copy the capability in `for_run()` to hold it, and don't key a dict by `ctx.run_id`. Keep `for_run()` for per-run configuration.

```python
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, ClassVar

from pydantic_ai import AgentRunResult, RunContext
from pydantic_ai.capabilities import AbstractCapability, CapabilityState
from pydantic_ai.models import ModelRequestContext

logger = logging.getLogger(__name__)


@dataclass
class RequestCounts:
    requests: int = 0


@dataclass
class RequestCounter(AbstractCapability[Any]):
    label: str  # configuration: a field

    counts: ClassVar[CapabilityState[RequestCounts]] = CapabilityState(RequestCounts)

    async def before_model_request(
        self,
        ctx: RunContext[Any],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        self.counts(ctx).requests += 1
        return request_context

    async def after_run(
        self,
        ctx: RunContext[Any],
        *,
        result: AgentRunResult[Any],
    ) -> AgentRunResult[Any]:
        logger.info('%s made %d model requests', self.label, self.counts(ctx).requests)
        return result
```

- Without `ClassVar`, declaring it raises `UserError`: state must never become a field, constructor parameter or agent-spec key.
- `scope='run'` (default) lasts until the run ends, through `after_run` and `wrap_run`; it survives the capability being unloaded and reloaded, so keep limits and budgets there. `scope='activation'` is dropped after `on_deactivate` returns (which can still read it), so a reload starts fresh.
- A `for_run()` copy and the instance it was made from share the value, so a toolset built on the construction-time instance reads the run's state.
- Don't read or change state inside `for_run()` itself: it emits a `PydanticAIDeprecationWarning` (a `UserError` from the next major version), because the run can copy the instance `for_run()` returns (merging same-`id` capabilities, say) and the copy the hooks run on wouldn't see it. Set state up in `before_run` or `on_activate`, and keep values `for_run()` computes as fields on the instance it returns.
- Pick `tool_access=` by who touches the state, so the capability works under every durable execution engine:
  - State only hooks read and change: keep the default `tool_access='refuse'`. Hooks run in workflow code, which every engine replays, so the value is rebuilt on recovery. Reading it inside a durable unit (Temporal activity, DBOS step, Prefect task, any engine) raises a `UserError` that names `tool_access='copy'`. Also use it for values Pydantic can't serialize, like a handle.
  - State a tool (or `@durable_operation`) reads or changes: declare `CapabilityState(S, tool_access='copy')`. Each tool call works on its own copy taken when it starts, and its change is written back when it returns or raises `ModelRetry`, `ToolFailed`, `CallDeferred`, `ApprovalRequired`, a cancellation or a validation error (any other exception drops the change, even if `on_tool_execute_error` recovers it); under durable execution the copy crosses into the unit and the change comes back in the unit's recorded result, so replays and cached results apply it too. `S` must be Pydantic-serializable (a class such as a dataclass or `list[str]`, or a factory function with a return annotation), checked at declaration; two instances of the same capability class holding such state need distinct `id`s.
  - With `'copy'`, two calls running at the same time that both change the same state raise `UserError` when the second finishes, instead of last-writer-wins. Conflicts are judged on the whole value, not field by field: two calls changing different fields of one value, or appending to the same list, conflict too. Calls that only read it, change different states, or run one after the other are fine. Give values that parallel calls change independently their own `CapabilityState`, or make the tool `sequential=True`.
  - Even `'copy'` state is refused in a durable unit that isn't a tool call or `@durable_operation`, such as a model request's (where an `event_stream_handler` runs under Temporal): its result can't carry changes back. Read it in a hook instead.
  - A tool call a tool makes itself through `ctx.tool_manager` (as `ToolBridge`, `SubAgents` or `run_code` do) runs inside the outer call: its hooks see `'copy'` state on the outer call's copy. When the outer call is a durable unit in the run's process (DBOS step, Prefect task), its hooks read and change `'refuse'` state on the run's value, unrecorded, so a replay that returns the unit's recorded result doesn't make that change again. The nested tool's own code in its own unit is still refused.

Use `wrap_run()` with `try`/`finally`, or `on_deactivate()`, when external resources need cleanup on errors or cancellation; don't rely on `after_run()`, which is skipped when a run produces no result. Run awaited cleanup that must finish inside `anyio.CancelScope(shield=True)`, and bound cleanup that does I/O with `anyio.move_on_after(..., shield=True)`: an `anyio` cancellation around the run, such as `anyio.fail_after()`, cuts unshielded cleanup at its next `await`.

For every capability, consider whether `defer_loading=True` would improve the system by keeping instructions and tool schemas out of the eager context. Keep it eager only when the model benefits from that capability on most turns, when its hooks/settings must always apply, or when deferral would make capability selection unreliable.

Use `for_agent(agent)` when a capability needs the agent's model, name, or toolsets. Return a bound copy instead of mutating the original so one capability instance can safely be attached to multiple agents. The returned copy supplies all subsequent `get_*` contributions and hooks. Binding sees the constructor model exactly as supplied, including an unresolved string; default model inference happens afterwards only if the bound tree has no `resolve_model_id()` hook and model checking was not deferred. `CombinedCapability` and `WrapperCapability` bind their children automatically. Static per-run capabilities bind once per run. A `CapabilityFunc` result also binds before its own `for_run()` runs, while a specialized run-bound value returned by another capability's `for_run()` is not rebound.

## Select a Model Dynamically

Implement `get_model()` when reusable policy should choose the model, or use `SelectModel(selector)` for the common callable-only case. Return a model or model ID for a static choice, or return a sync/async callable accepting `ModelSelectionContext` to choose before every request step. The context exposes the agent, run dependencies, lower-precedence configured model on step one (then the previous step's model), step number, the run's prompt, the messages the selected model will be sent (ending with the request being routed, before its instructions are added), accumulated usage, the run's `usage_limits`, `deadline`, `run_id` and `conversation_id`, and its output retry count and budget (`retry`, `max_retries`), which a selector can use to escalate to a stronger model after output validation failures. Keep `get_model()` cheap; put I/O in an async selector. Static choices are resolved once per run, while a selector runs once per new logical request step and not again for same-step continuation. A model-less agent can be bootstrapped by a selector because the callable is first evaluated during run setup, after dependencies and history are available.

Explicit `run(model=...)`, run-spec, and `agent.override(model=...)` choices win and skip capability selection. Later capabilities override earlier model contributions. Same-step continuation remains pinned to its selected model; pass an explicit model when resuming a suspended provider-side request in another run.

Keep selection separate from construction. Use the `resolve_model_id()` hook, or the `ResolveModelId` convenience capability, when tenant, region, credentials, or another dependency controls how a selected string becomes a `Model` instance. Resolution uses the first non-`None` result in capability order; model selection uses the last non-`None` contribution.

For a per-request credential, such as an `Authorization` header in `extra_headers`, implement `resolve_model_settings(ctx, *, model)` and derive it from `ctx.deps` (pass a reference like a tenant name in `deps`, not the secret, since durable engines record `deps`). It runs once per request where the request is sent, inside the durable unit under durable execution, and its result is merged over the request's settings (`extra_headers` per header, a later capability wins) without being recorded in history, `ctx.model_settings` or spans. Any agent run started inside the run, like a capability's summary or review, is asked about too, so check `model` before adding a provider-specific credential. A sub-agent a tool or an output function runs isn't, whichever toolset runs it: pass it the settings explicitly, with its own capability or `model_settings`. Don't pass credentials in `run(model_settings=...)` under durable execution: they're journaled, and credential-shaped header names emit a `PydanticAIDeprecationWarning`.

Bootstrap strings use the post-`for_agent`, pre-`for_run` resolver chain. If `for_run()` replaces the capability, strings selected for step one and later use the replacement's resolver chain. Add the `ModelFallback` capability when request failures, rather than routing policy, should trigger fallback: it starts from the selected model, and its own first model only stands in when the agent has no model and nothing else selects one.

Both hooks are eager: deferred capabilities do not select or resolve models. Run-spec capabilities can bootstrap a model-less agent, but `CapabilityFunc` and `for_run()` need an existing model to construct their `RunContext`; they can replace it starting on step one. Do not use adaptive selection with durable execution yet, and pass an explicit model when resuming a selector-backed suspended request in another run.

## Send Instructions Per Model

Use `ModelInstructions` when some text should depend on the model serving the request, such as one rule for GPT models and another for Claude:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import ModelFallback, ModelInstructions

agent = Agent(
    'openai:gpt-6-luna',
    instructions='You are a support agent.',
    capabilities=[
        ModelInstructions({'gpt-6*': "Don't spawn sub-agents unless the user asks.", 'claude-*': 'Keep tool calls to one per turn.'}),
        ModelFallback('anthropic:claude-opus-5-5'),
    ],
)
```

A key without `:` matches the model name on any route (and the part after the last `/`, as in OpenRouter's `openai/gpt-6-luna`); a key with `:` matches `provider:model`; `'*'` matches the rest; the first match wins. Unmatched models get nothing. It adds one block, `capability:model_instructions:text`, after the agent's instructions; give several instances distinct `id=`s. Pass a sync or async `func(ctx) -> str | None` instead of a mapping to decide from `ctx.model.profile` or deps. When the conversation moves to another model, a change of text is appended, so history records what each model was told; a model with no text gets the block dropped, with no withdrawal, as a fresh run would send it. On a `FallbackModel` it warns and sends nothing: use `ModelFallback`, which resolves the text again for each model it tries.

## Defer Capability Loading

For capabilities on demand, load [Capabilities on Demand](./ON-DEMAND-CAPABILITIES.md). Use it when the user mentions deferred capabilities, capability progressive disclosure, `defer_loading=True` on a capability, or `load_capability`; also use it proactively when an agent design includes optional instructions, specialist workflows, long-tail tools, or context the model does not need on most turns.
