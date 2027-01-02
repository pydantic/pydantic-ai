---
title: Compaction
description: "Keep a long Pydantic AI agent run within the context window on any model: clear old tool results, trim, or summarize history, with tiered escalation."
---

# Compaction

Compaction keeps an agent's conversation history within a model's context window. Each strategy is a capability that compacts the message history when compaction is [requested](#triggers), such as by a `CompactionThreshold` as the conversation grows. The edits **persist** into the run's history, so a trim, clear, or summary carries forward instead of being recomputed every turn.

Across runs, the run's [`result.conversation`][pydantic_ai.agent.AgentRunResult.conversation] keeps the whole history, including what a strategy dropped, so a [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore] stores every message. Carried into the next run, it is compacted again, which for `SummarizingCompaction` and `RelevanceCompaction` means another model call over the whole, growing history. To carry the compacted history instead, pass [`result.all_messages()`][pydantic_ai.agent.AgentRunResult.all_messages] as `message_history=`.

Every strategy keeps tool calls **paired** with their returns: core does not validate this, and a provider rejects an orphaned call or return. Only `SummarizingCompaction` and `RelevanceCompaction` (and `TieredCompaction` when it escalates to one) call a model.

On OpenAI and Anthropic, core also ships [provider-native compaction](../capabilities/compaction.md), where the provider summarizes server-side. These strategies work with every model and keep the logic and its costs under your control.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/compaction/)

```mermaid
flowchart TB
    accTitle: Compaction: keep the history inside the context window
    accDescr: When compaction is requested and the message history is over target_tokens, TieredCompaction runs its tiers, starting with DeduplicateFileReads, which makes no model call. If the history is still over, ClearToolResults runs, also with no model call, and if still over, SummarizingCompaction makes one model call. The history goes to the model once it fits, or after SummarizingCompaction.
    history["message history<br/>over target_tokens"]
    subgraph tiers["TieredCompaction()"]
        dedupe["DeduplicateFileReads<br/>no model call"]:::capability
        clear["ClearToolResults<br/>no model call"]:::capability
        summary["SummarizingCompaction<br/>one model call"]:::capability
    end
    model(["model"])
    history -->|"compaction requested"| dedupe
    dedupe -->|"still over"| clear
    clear -->|"still over"| summary
    dedupe -->|"fits"| model
    clear -->|"fits"| model
    summary --> model
    classDef capability stroke:#E520E9,stroke-width:2px
```

## The problem

A long run accumulates tool outputs, file reads, and reasoning until the history outgrows the window and the next request fails. Pick a strategy by where the bloat is and what you can spend reclaiming it.

## The menu

| Component | Cost | What it does | Reach for it when |
|---|---|---|---|
| `ClampOversizedMessages` | zero-LLM | Head/tail-truncates one oversized part (response text, tool-call args) | One runaway generation exceeds the context cap |
| `SlidingWindowCompaction` | zero-LLM | Drops the oldest whole messages down to a tail | Only the recent turns matter |
| `ClearToolResults` | zero-LLM | Blanks old tool *results* in place, keeping the last `keep_pairs` or `keep_turns` | Tool outputs dominate and can be re-fetched |
| `DeduplicateFileReads` | zero-LLM | Blanks file reads superseded by a newer read of the same file | The agent re-reads files and only the latest version matters |
| `SummarizingCompaction` | one LLM call | Summarizes older messages, keeping the recent tail | Old context matters but must shrink; use behind the cheap tiers |
| `InContextCompaction` | one request on the cached prefix | The conversation's own model writes a summary and verbatim quotes, reading the prompt cache | Opt-in: the prompt cache is warm, as when a `CompactionThreshold` fires right after a turn |
| `RelevanceCompaction` | one judge request per new step, plus an optional summary | Keeps, reduces, or drops each older step by a judge model's answers | Some old tool results are needed verbatim, others are dead weight |
| `ResetCompaction` | zero-LLM | Clears the history down to the first request, the user's later turns and a short tail, with a notice pointing the model at a [`WorkLog`](work-log.md) | A long autonomous run can look up its earlier tool results instead of keeping them in context |
| `TieredCompaction` | escalates | Runs cheap passes first, summarizes only if still over `target_tokens` | The sensible default: pay for a summary only when needed |
| `FallbackCompaction` | depends on chain | Tries the next strategy when one declines or raises | Summarization can fail and truncation must keep the run alive |
| `CompactOnRequest` | depends on the agent's compaction | Gives the model a tool to request compaction before its next request | The model knows when a phase of work ends better than a size trigger |
| `PruneToolResults` | zero-LLM | Gives the model a tool to replace a result it just received with its own summary | A tool can return far more than the model needs, and only the model can tell after reading it |
| `WarnNearLimits` | zero-LLM | Injects an URGENT/CRITICAL warning as limits approach | The agent should wrap up rather than have its history rewritten |
| `ReportContextUsage` | zero-LLM | Reports context usage to your application; never edits history | You want a live context gauge in a UI |

`ClampOversizedMessages` edits the history in the [`process_history`](../capabilities/custom.md#processing-history) hook, which runs once per request step before any capability's `before_model_request`, so a message a `before_model_request` hook adds for one request only is never clamped into the history. What it returns is both what the model is sent and what the run keeps, so `all_messages()` and durable replay see the history the model saw. A [realtime session](../realtime/capabilities.md#processing-seeded-history) runs the same hook over the history it's seeded with, so it clamps that history once, at the start. Compaction is not redaction: a [`ConversationStore`](conversation-store.md) saves `result.conversation`, which can still hold output that clamping trimmed from the history before the run ended, so don't rely on compaction to delete sensitive tool output from stored transcripts.

## Searching compacted history

Compaction drops or rewrites older turns, so exact details can end up only in a summary's paraphrase. To keep the original turns findable, add [`StepPersistence`](step-persistence.md) and [`ConversationSearch`](conversation-search.md) on the same store alongside the compaction capability: search writes nothing itself, and reads the snapshots `StepPersistence` saved, which still hold the original turns. Over a plain `HistorySource` it scores only the newest `max_scanned_messages` in-scope messages and warns when it cuts the corpus, so pass a `SearchableHistorySource` such as `SqliteIndexedHistorySource` when the whole history must stay searchable.

## Triggers

Pydantic AI [compacts when something on the run asks](../capabilities/compaction.md#requesting-compaction), and then calls the agent's compaction capabilities' [`compact_history`](../capabilities/compaction.md#the-compaction-hook) hooks in capability order until one compacts; a strategy with nothing to compact leaves the request to the next. Compaction is requested, with a reason the strategy sees:

- `'threshold'`: by [`CompactionThreshold`](../capabilities/compaction.md#compacting-past-a-size-threshold) from `pydantic_ai.capabilities`, once the request would fill a `fraction` of the serving model's context window or a number of `tokens`, or by `InContextCompaction` with `model_settings` when no explicit threshold applies;
- `'manual'`: by `compact=` on a run, or [`agent.compact_history()`][pydantic_ai.agent.AbstractAgent.compact_history] between runs, as a `/compact` command does (see [`compact_now`](#compacting-outside-a-run-compact_now));
- `'model_requested'`: by a tool or capability calling [`ctx.request_compaction()`][pydantic_ai.tools.RunContext.request_compaction], like [`CompactOnRequest`](#compactonrequest-let-the-model-choose-the-moment)'s tool;
- `'context_overflow'`: by a request the model rejected for exceeding its context window, which is compacted and [sent again](../capabilities/compaction.md#context-overflow).

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai_harness import SummarizingCompaction

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[CompactionThreshold(fraction=0.9), SummarizingCompaction(keep_messages=20)],
)
```

A `'manual'` compaction is yours to see fail: a summary that fails raises, and one that [isn't smaller](#a-summary-that-isnt-smaller) is applied anyway. On any other reason, `'model_requested'` included, so a model asking through [`CompactOnRequest`](#compactonrequest-let-the-model-choose-the-moment) doesn't fail its run, the strategy records the failure on its [span](#tracing) and leaves the request to the next capability, or sends it uncompacted. `ClampOversizedMessages` is the exception to all of this: it clamps on its own per-*part* trigger (`max_part_tokens` / `max_part_chars`) before each request, since its failure is one oversized part, not a large total.

A threshold can name the strategy it's for. With `capability=`, only that strategy compacts past it, so a cheap tier can clear old tool results at 70% while a summarizer on the same agent still waits for its own threshold. A threshold with a `capability` has no default `id`, so it stays next to the agent's other `CompactionThreshold`; `fallback=True` lets the other strategies compact when that strategy has nothing to do. A strategy that a `FallbackCompaction` or `TieredCompaction` holds isn't one of the run's capabilities, so name the chain. The strategy is matched by identity, so pass the object the agent was given: if a capability's `for_run` returns a new object, a request scoped to the original finds no capability to serve it and is dropped with a warning. See [requesting compaction](../capabilities/compaction.md#requesting-compaction) for how scoped requests merge.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai_harness import ClearToolResults, SummarizingCompaction

clear = ClearToolResults()
agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[
        CompactionThreshold(fraction=0.7, capability=clear),
        CompactionThreshold(fraction=0.9),
        clear,
        SummarizingCompaction(keep_messages=20),
    ],
)
```

!!! warning "Upgrading: strategies no longer take triggers"
    `max_messages`, `max_tokens` and `max_fraction` on a strategy, and `context_window` and `fallback_context_window` on one that has no `target_fraction`, raise a `TypeError`. Add a `CompactionThreshold` next to the strategy instead: `ClearToolResults(max_fraction=0.7)` becomes `clear = ClearToolResults()` with `CompactionThreshold(fraction=0.7, capability=clear)`, so only it compacts there, as before, and `max_tokens=N` becomes `CompactionThreshold(tokens=N)`. Pydantic AI has no message-count trigger, so replace `max_messages` with a token or fraction threshold. `FallbackCompaction` no longer takes `background_start`: call `agent.compact_history()` between runs to have a summary ready before the next one. `DeduplicateFileReads`, which ran on every request without a trigger, now runs when compaction is requested. `SummarizingCompaction` no longer takes `preserve_first_user_message`: [its summary](#summarizingcompaction-compress-do-not-discard) carries the user's original request. The `CompactionStrategy` and `SupportsFocus` protocols were removed: a strategy is a capability that compacts in its [`compact_history`][pydantic_ai.capabilities.AbstractCapability.compact_history] hook and reads the focus from `CompactionRequest.focus`. Importing either raises an `ImportError` saying so. `ReportContextUsage` registered after a strategy used to measure the history that strategy had compacted, since both ran before the request; compaction now runs in core's compaction step, after it, so a reading taken when compaction runs is the size before compaction. Pass [`measure_after_compaction=True`](#reporting-usage-reportcontextusage) to also measure the compacted history.

Without a `tokenizer`, history that provider usage doesn't cover is measured with a text estimate of about 4 characters per token for English-like prose. Non-ASCII text, emoji, base64-like runs, and compact JSON count as denser. The estimate errs high on dense content, since an undercount can send a request over the context window, but some scripts, such as Hebrew, Thai, and Indic scripts, can still use more tokens than it counts; pass a `tokenizer` if your history is mostly in one of them. The same estimate measures `keep_tokens`, `target_tokens`, `max_part_tokens`, `ToolOutputLimits(over_tokens=True)` bands and the `compaction.tokens_*` span attributes.

### Fractions: one setting for every model

An absolute token count fits one model: at `180_000`, a 1M-context model compacts at a fifth of its capacity and pays for needless summaries; at `1_000_000`, a 128K model never compacts before the provider rejects the request. A fraction resolves per request against the serving model's real window: `CompactionThreshold(fraction=0.9)` compacts past 900K on a 1M model and past 115K on a 128K one. `TieredCompaction` and `RelevanceCompaction` size their target with `target_fraction`, and `WarnNearLimits` warns at `max_context_fraction`.

The window is the model's [`context_window`](../models/overview.md#inspecting-a-models-profile): its profile's value (including `profile={'context_window': ...}`), else the one [`genai-prices`](https://github.com/pydantic/genai-prices) records. A `FallbackModel` reports the smallest window among its models, since any may answer. `resolve_context_window` is exported. Nothing is cached, and only a window the model or registry states counts as real.

The model consulted is the one the request goes to; if a capability ordered earlier replaces it, the budget follows.

Under durable execution, a model request records the window of the model that served it on its response. `CompactionThreshold`, `TieredCompaction`, `RelevanceCompaction` and `WarnNearLimits` read the window the latest response from that model recorded ahead of the one it reports now, so a replay under another release or pricing data decides as the recorded run did.

### When the window does not resolve

Local endpoints, bespoke deployments, registry models without a recorded window, and a `FallbackModel` with no windowed model resolve to nothing. `CompactionThreshold(fraction=...)` then doesn't compact, and warns once; a request that overflows the window is still compacted and retried. The harness capabilities that take a fraction take it of `fallback_context_window` instead, by default a conservative 200K (`DEFAULT_CONTEXT_WINDOW`): compacting early costs one summary, overestimating costs the request. Pass the window you know as `context_window=`:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai_harness import SummarizingCompaction

agent = Agent(
    'ollama:qwen3',
    capabilities=[CompactionThreshold(fraction=0.9, context_window=40_000), SummarizingCompaction()],
)
```

`TestModel` has no window, so `CompactionThreshold(fraction=...)` never compacts in a test. Pass `tokens=` or `context_window=` in tests.

### When the window resolves to the wrong number

A fallback cannot help when resolution succeeds with the wrong number:

- **The registry entry is wrong.** Harness cannot validate `genai-prices`. Measured against 0.1.3:

  | model id | registry records | real window |
  |---|---|---|
  | `anthropic:claude-sonnet-4-5` | 1,000,000 | 200,000 |
  | `anthropic:claude-opus-4-6` | 200,000 | 1,000,000 |

  An over-recorded window compacts too late: on `anthropic:claude-sonnet-4-5`, `CompactionThreshold(fraction=0.9)` compacts past 900,000 tokens of a 200,000-token window, so it never fires, and compaction waits until the provider rejects a request as too long. Pass `context_window=200_000` explicitly on `claude-sonnet-4-5`. `claude-sonnet-5`'s recorded 1,000,000 matches Anthropic's documentation; check other Sonnet ids against it. An under-recorded window is safe but compacts early.
- The registry records the maximum a model accepts. Where that is gated (a beta header, a pricing tier), ordinary requests get less, and the fraction isn't reached before the provider rejects the request.
- A self-hosted or proxied endpoint reports a model id whose registry entry describes someone else's deployment.

`context_window` overrides resolution on `CompactionThreshold` and on every harness capability that takes a fraction:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai_harness import SummarizingCompaction

agent = Agent(
    '{{ openai:small }}',  # served by a local endpoint with a smaller window than the registry records
    capabilities=[CompactionThreshold(fraction=0.9, context_window=32_000), SummarizingCompaction()],
)
```

### What counts toward the fraction

Token counts anchor on the provider-reported usage of the latest model response, which covers everything billed for that request, including instructions, tool definitions, and `FilePart` payloads. When billed usage sums several model requests, the anchor is the input tokens of the one that measures the context, plus the output: the first request of a [Google long decode](../models/google.md#long-decode) (its billed input re-counts earlier requests' output), or the last sampling pass of an [Anthropic response that reports its passes](../models/anthropic.md#server-side-tool-loops) (its billed input re-counts each pass's context).

Messages after the anchor, or a history with no anchor, are estimated with `tokenizer` or the [text estimate](#triggers). The estimate cannot see `FilePart` payloads and counts a file in a tool return as its `See file <identifier>.` reference. Instruction replacement and withdrawal records count their full rendered system text; superseded updates before a new instruction baseline are excluded. Instructions changed since the anchor replace the old set in the estimate rather than adding to it, since a request sends one. Tool schemas newly revealed for the pending request are estimated conservatively, since the anchor does not cover them.

If you already set an absolute `target_tokens`, re-check it. Besides user and system prompts, tool returns, response text, and tool calls, the estimator now counts `ThinkingPart` / `CompactionPart` content, retry content, `NativeToolCallPart` / `NativeToolReturnPart`, and the latest `ModelRequest.instructions`, so a history measures higher and an unchanged token budget is reached earlier. On a thinking-heavy, tool-calling history it can be several times the old count, depending on how much of it is thinking blocks, retries, and instructions. What each strategy clears is unchanged.

### What counts toward `keep_tokens`

The retained tail is measured per message with `estimate_message_tokens`, in provider-counted tokens. A response counts at least its reported `output_tokens`, which includes thinking some providers return as an empty, signature-only part. Messages between two responses with usage share the difference of their `input_tokens`, exactly what the provider counted for them. A multi-request response enters that difference with the input tokens of the request that measures its context, as above; Anthropic's last pass also read the response's earlier passes, which the difference credits to the preceding messages, so the tail measures high. `tokenizer` or the [text estimate](#triggers) applies before the first such response, after the last, where the history did not grow between two (as across an earlier compaction), and with no provider usage. Instructions are not part of the tail.

If you set `keep_tokens`, re-check it. Before, it was measured with the heuristic alone, which can see a third or less of a thinking-heavy history's real tokens, so a budget kept several times more history than it named. It now keeps the named amount, so fewer messages.

## Reporting usage: `ReportContextUsage`

`ReportContextUsage` reports how full the context is, for a gauge such as `context: 73%`, using the strategies' estimator and resolved window. It never edits history:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai_harness import ReportContextUsage, SummarizingCompaction
from pydantic_ai_harness.compaction import ContextUsageMeasuredEvent

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[
        CompactionThreshold(fraction=0.9),
        SummarizingCompaction(keep_messages=20),
        ReportContextUsage(),
    ],
)


@agent.on_event(ContextUsageMeasuredEvent)
async def show(ctx, event):
    print(f'{event.fraction:.0%}')
```

Each reading carries `used_tokens`, `window_tokens`, `fraction`, and `resolved` (`False` when the window is the fallback, so the percentage is a guess). `used_tokens` follows [the accounting above](#what-counts-toward-the-fraction). It measures before the history is compacted for a request, so a reading taken when compaction runs is the size that triggered it, until the next request. Pass `measure_after_compaction=True` to also measure the history once it's compacted, so a gauge shows the compacted size right away. That reading comes from a `CompactionEndEvent` listener, and a run with an event listener streams every model request, so leave it off for a model that can't stream.

## Compacting outside a run: `compact_now`

Between runs, such as when a user types `/compact`, call [`agent.compact_history()`][pydantic_ai.agent.AbstractAgent.compact_history] on your agent: it compacts with the agent's capabilities, instructions and instrumentation, with reason `'manual'`, and returns the compaction's record too. Or pass `compact=` to the next run, so the next message is answered from the compacted history. `compact_now` compacts with a strategy that isn't on an agent: it's a thin wrapper that calls `compact_history` on an `Agent(model, capabilities=[strategy])`:

```python
from pydantic_ai import ModelMessage
from pydantic_ai_harness import SummarizingCompaction
from pydantic_ai_harness.compaction import compact_now

strategy = SummarizingCompaction(keep_messages=20)


async def compact_command(history: list[ModelMessage]) -> list[ModelMessage]:
    return await compact_now(
        strategy,
        history,
        model='{{ anthropic:medium }}',
        focus='the auth refactor, not the earlier CSS work',
    )
```

It returns the `history` it was given when nothing was compacted. A `'manual'` compaction runs at any history size, a summary that fails raises, and `TieredCompaction` runs its tiers until one compacts, even when the history already fits its target. The strategy's `compact_messages` [span](#tracing) goes to the tracer of the instrumentation [`Agent.instrument_all()`][pydantic_ai.agent.Agent.instrument_all] set, or to `tracer=` when you pass one. That span records statistics only: the agent `compact_now` compacts on isn't instrumented, so no agent run span exports the history. A summarizer runs as its own agent, which is instrumented as in a run. The span measures with the strategy's own `tokenizer`.

`SummarizingCompaction` adds the `focus` to its summary prompt, as "Give particular weight to: ...", and `RelevanceCompaction` shows it to its judge with the task and passes it to its summarizer. Strategies that drop or blank content ignore it. It reaches every tier of a `TieredCompaction` and every strategy of a `FallbackCompaction`. A `focus` passed to `compact=`, `ctx.request_compaction()` or `CompactOnRequest`'s tool works the same way.

Pass `deps=` for a strategy that declares a deps type, `usage=` to bill a summary call to your own counter, and `conversation_id=` so the summary run is recorded under that conversation (its messages and `gen_ai.conversation.id` span attribute) instead of a fresh id. Inside a run, it takes the run's `conversation_id`.

## The recommended default: `TieredCompaction`

Compacting early isn't free on a model with prompt caching. A stable history prefix is read from the cache at a fraction of the input price, and every compaction rewrites that prefix, so the next request pays for it in full, on top of any summary call. Until the context window actually fills, keeping the full history is usually cheaper than compacting it. So compact near the limit, which is what `CompactionThreshold`'s default of 85% of the model's context window does. Run the zero-LLM tiers first, and give `SummarizingCompaction` a cheaper `model=` than the conversation's own.

A summary keeps the gist of what it replaces, not the details: exact paths, values and quoted output are often gone after it, and the model can't get them back. Prefer the zero-LLM strategies, which keep recent messages verbatim, and keep `SummarizingCompaction` as the last tier of a `TieredCompaction`, for when they aren't enough.

Summarization turns input tokens into output tokens, which cost more and are generated serially; the zero-LLM strategies touch only the cheaper input side. `TieredCompaction` runs its tiers in order, re-measures after each, and stops once the history fits `target_tokens`, so order tiers cheap to expensive:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai.messages import ToolCallPart
from pydantic_ai_harness import ClearToolResults, DeduplicateFileReads, SummarizingCompaction, TieredCompaction


def my_file_key(call: ToolCallPart) -> str | None:
    if call.tool_name != 'read_file':
        return None
    path = call.args_as_dict().get('path')
    return path if isinstance(path, str) else None


agent = Agent(
    '{{ openai:small }}',
    capabilities=[
        CompactionThreshold(tokens=150_000),
        TieredCompaction(
            tiers=[
                DeduplicateFileReads(file_key=my_file_key),
                ClearToolResults(keep_pairs=3),
                SummarizingCompaction(keep_messages=20),  # model inherits the run's
            ],
            target_tokens=120_000,
        ),
    ],
)
```

When compaction is requested, `TieredCompaction` calls each tier's `compact_history` in turn, re-measuring after each, and stops once the history fits `target_tokens`, or `target_fraction` of the serving model's window (with `context_window` and `fallback_context_window` as [above](#when-the-window-does-not-resolve)). It decides how far to compact, not when, so pair it with a `CompactionThreshold` above its target. A tier that has nothing to compact is passed over. A `'manual'` or `'model_requested'` compaction runs tiers until one compacts, even when the history already fits. The result's `usage` sums every tier's, and its `metadata` lists the [handlers](#tracing) of the tiers that compacted, as `{'tiers': [...]}`. Any capability with a `compact_history` hook can be a tier.

Each tier keeps some messages as they are: its `keep_tokens` or `keep_messages` tail (which holds the whole current turn), the first user message on a `SlidingWindowCompaction` tier with `preserve_first_user_message`, pinned parts, and the latest response when it names a workspace (its `workspace_ref`) and only requests follow it, as the next run finds its workspace there (kept whatever its size). That sets a floor on how far the chain can shrink the history, and a `target_tokens` below it can't be reached. A `SummarizingCompaction` tier with `keep_tokens` whose only candidates are messages it keeps anyway makes no model call and leaves the history unchanged. When the last tier leaves the history above the target, the outermost `TieredCompaction` logs a warning on each attempt and sets `compaction.target_unreached` on its [span](#tracing) when the history changes; if no tier changes it, no span is emitted, but the warning still reports the estimate and target. Pass `preserve_first_user_message=False` to a `SlidingWindowCompaction` tier that may drop the first user message.

A tier's failure is the tier's to handle: a `SummarizingCompaction` or `RelevanceCompaction` tier whose model call fails on any reason but `'manual'` [skips itself](#a-summary-that-fails), and the next tier runs. Whatever a tier raises, such as a failed summary on a `'manual'` compaction, `UsageLimitExceeded` or a programming error, propagates, so a `FallbackCompaction` around the chain can fall back. `skip_on` was removed with the `'tier_failed'` skip it selected.

## `FallbackCompaction`: recover when a strategy fails

!!! warning "Compatibility impact: `FallbackCompaction` falls back on `UnexpectedModelBehavior`"

    `FallbackCompaction` now tries the next strategy on `UnexpectedModelBehavior` by default, such as a summary that exhausted its retries, instead of propagating it. Pass `fallback_on=(ModelAPIError, FallbackExceptionGroup)` to keep the previous selection.

Pydantic AI already asks the agent's compaction capabilities in order until one compacts, so strategies listed one after another fall back when one declines, such as a summarizer whose summary failed or [isn't smaller](#a-summary-that-isnt-smaller) on an automatic compaction. `FallbackCompaction` also falls back when a strategy raises an exception in `fallback_on`, by default `ModelAPIError`, `FallbackExceptionGroup` (raised when every model in a `FallbackModel` fails) and `UnexpectedModelBehavior`, as a summary that fails on a `'manual'` compaction does. If no strategy compacts, the history is left unchanged, unless one raised: then the last exception is re-raised. Other exceptions, cancellation, and other `BaseException` subclasses pass through immediately; `fallback_on` accepts only `Exception` subclasses.

Here it falls back from summarization to deterministic truncation:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai_harness import FallbackCompaction, SlidingWindowCompaction, SummarizingCompaction

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[
        CompactionThreshold(fraction=0.85),
        FallbackCompaction(
            fallback_chain=[
                SummarizingCompaction(keep_tokens=20_000),
                SlidingWindowCompaction(keep_tokens=20_000),
            ],
        ),
    ],
)
```

A `focus` reaches each strategy. The chain emits one `compact_messages` span, and its result reports the [handler](#tracing) of the strategy that compacted.

## `CompactOnRequest`: let the model choose the moment

A size trigger can fire mid-sub-task and summarize away the file the model was about to edit, or stay quiet after a phase whose output is no longer needed. `CompactOnRequest` gives the model a `compact_context(focus=None)` tool, and an accepted call [requests compaction](https://pydantic.dev/docs/ai/capabilities/compaction/#requesting-compaction) before the run's next model request, with reason `'model_requested'` and the model's `focus`. The agent's compaction capabilities compact it, as they compact for a `CompactionThreshold`:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai_harness import CompactOnRequest, SummarizingCompaction

agent = Agent(
    '{{ openai:small }}',
    capabilities=[
        CompactionThreshold(fraction=0.8),
        SummarizingCompaction(keep_messages=6),
        CompactOnRequest(
            min_tokens=30_000,  # refuse requests that would save little
            max_per_run=2,
        ),
    ],
)
```

The tool compacts nothing itself: it acknowledges the request, and the tool call and its return, as the newest messages, stay paired in the kept tail, so the model sees that it asked. Strategies that write a summary, like `SummarizingCompaction` and `RelevanceCompaction`, give the `focus` particular weight; others pass it over.

The tool return tells the model when a request is refused:

- the history is below `min_tokens`, estimated the way the context estimate is;
- `max_per_run` of its requests already compacted the history in the run, counting one still waiting for the next model request, and one whose compaction made model requests and was then discarded, like a summary that wasn't smaller. A request that compacted nothing without a model request, because a `CompactionStartEvent` listener cancelled it, nothing could compact or the strategy declined, doesn't count, and calls merged into one compaction count once.

Otherwise it says compaction is scheduled, even when nothing on the agent can compact. With no capability that has a `compact_history` hook, or only one that isn't loaded yet, Pydantic AI drops the request with a `UserWarning`, once per run, and the history is left as it was, so register a strategy next to `CompactOnRequest`. A strategy that declines, or whose summary fails, also leaves the history as it was.

Two calls in one response, or a call while a `CompactionThreshold` request is pending for the same model request, compact once: the requests merge, keeping the model's reason and both focuses.

Under durable execution, the guards and the request run in a capability hook in workflow code, not the tool function, because the tool may run in an activity that sees neither the history nor the run's state. The compaction is the run's own durable compaction step, so a strategy's model calls, like `SummarizingCompaction`'s `summarize`, run as its durable operations, with the run's capabilities and tracer, under Temporal too.

!!! warning "Upgrading with durable runs in flight"
    Earlier releases ran the strategy as a `compact` durable operation of `CompactOnRequest`: a DBOS step, or a Temporal activity. That operation no longer exists, so a run recorded before the upgrade fails at it when it is recovered or replayed. On DBOS, where the `compact` step worked, recovering such a run raises `DBOSUnexpectedStepError`: "During execution of workflow ... step 2, function <agent>__capability__compact_on_request.compact was recorded when <agent>__capability__summarizing_compaction.summarize was expected. Check that your workflow is deterministic." On Temporal the `compact` activity already failed ([#14403](https://github.com/pydantic/pydantic-ai/issues/14403), [#16016](https://github.com/pydantic/pydantic-ai/issues/16016)), and a replay of a history that scheduled it fails as nondeterministic. Finish or cancel in-flight DBOS and Temporal runs that use `CompactOnRequest` before upgrading.

## `PruneToolResults`: let the model drop a result it just read

A tool's output size is not known until it returns: a search can match build artifacts, a test run can print thousands of lines around one traceback. `ClearToolResults` keeps the newest `keep_pairs` results, which is where such a result sits. Whether it is useless is a judgement the model can make once it has read it. `PruneToolResults` gives it a `prune_tool_result(tool_call_id, summary)` tool to replace that result with `[tool result pruned]` followed by its summary:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai_harness import ClearToolResults, PruneToolResults

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[CompactionThreshold(fraction=0.7), ClearToolResults(), PruneToolResults()],
)
```

The replacement happens as soon as the call is accepted, in a hook after the tool runs, so it holds even when the run then ends or pauses for an approval. It persists in the run's message history as a cleared result does, and the tool call stays paired with it. Only results the model's latest response answered can be pruned, so the edit lands at the end of the history and the cached prefix before it is kept. The tool return tells the model when a call is refused: for an ID that is not one of those results, a typed result that `ClearToolResults` would also leave intact, or a summary that is not shorter than the result.

A prune isn't a compaction request: it edits the one result, and compaction on a later request works on the pruned history. `CompactionThreshold` and `ReportContextUsage` anchor their estimates on the [usage of the latest response](#what-counts-toward-the-fraction), which still counts the pruned result, so a prune lowers those estimates from the following response on. A prune emits a `compact_messages` [span](#tracing) with `compaction.strategy` set to `prune_tool_results` and `compaction.model_requested` set. The original result is not kept in the history; a [`TrajectoryJudge`](trajectory-judge.md) still reviews it, and with instrumentation that includes content, the tool's execution span still records it. A pruned Code Mode `run_code` result loses its nested returns too, as with `ClearToolResults`. A prune isn't a compaction, so it emits no `CompactionStartEvent` to cancel: to hold one back, skip the `prune_tool_result` call from a `before_tool_execute` hook by raising `SkipToolExecution` with the answer for the model, or require approval for it.

## `ClampOversizedMessages`: surviving a runaway generation

A response of repeated whitespace or a tool call with a giant payload can make one part so large the *next* request exceeds the context cap. No other strategy reaches it. The offender is the newest message, but `SlidingWindowCompaction` drops the oldest; it is not a tool *result*, which is all `ClearToolResults` touches; `WarnNearLimits` never edits history; and summarizing hits the same cap.

`ClampOversizedMessages` truncates the part in place to a head and tail slice joined by a `[clamped: removed N of M characters]` marker. Degenerate generations are low-entropy repetition, so little is lost.

```python
from pydantic_ai import Agent
from pydantic_ai_harness import ClampOversizedMessages

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[ClampOversizedMessages(max_part_tokens=50_000, keep_head_chars=2_000, keep_tail_chars=2_000)],
)
```

A part is clamped only when oversized *and* the clamp shrinks it, so keep `keep_head_chars + keep_tail_chars` well below the per-part threshold. A clamped part loses its item ID (`TextPart.id`, `ToolCallPart.id`), since the OpenAI Responses API would use its stored copy of an item sent with its ID and ignore the clamped content.

It clamps two kinds of part in each `ModelResponse`:

- **Response text** (`TextPart`): the critical case, a runaway text part.
- **Tool-call args** (`ToolCallPart`), when `clamp_tool_call_args=True` (the default), such as a runaway `write_plan`. The args become `{"_clamped": "<head>...<tail>"}` so they stay valid function arguments; the call already executed, so only the history copy shrinks. Set `clamp_tool_call_args=False` to clamp response text only. A typed call (`run_code`, `search_tools`, `load_capability`, ...) keeps its args' shape, since its args are validated when persisted history is restored (for example a `StepPersistence` resume), which the `_clamped` object would fail: each long string in them is clamped, or, if that isn't enough, each argument as a whole (a list becomes a list of one clamped string). When neither fits the args' shape, such as a huge map of numbers, the call becomes a plain `ToolCallPart` with `_clamped` args, still paired with its return. Args that aren't a JSON object, such as a call cut off mid-stream, are cut as one raw string.

Request-side parts (user prompts, tool *returns*, system prompts) are out of scope: user input should not be rewritten, and oversized tool returns are for [`ToolOutputLimits`](tool-output-limits.md), which reduces a return when the tool produces it. `ClearToolResults` keeps the newest `keep_pairs` results intact, and with `keep_pairs=0` blanks a fresh return rather than shrinking it.

It clamps before every request on its own per-part trigger, not when compaction is requested, so register it on the agent next to the compaction capabilities rather than as a tier:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai_harness import ClampOversizedMessages, ClearToolResults

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[
        ClampOversizedMessages(max_part_tokens=50_000),
        CompactionThreshold(fraction=0.8),
        ClearToolResults(keep_pairs=3),
    ],
)
```

## `ClearToolResults`: the cheap first tier

Tool outputs usually dominate context, and the agent can re-run a tool to get the data again. `ClearToolResults` replaces the oldest tool *results* with a short placeholder, keeping the newest `keep_pairs` call/return pairs intact and every call paired. A retried return, which asks the model to call again, isn't a result: it is never cleared or counted toward `keep_pairs`, and `DeduplicateFileReads` doesn't let a retried read supersede an earlier one. A read `DeduplicateFileReads` already blanked as superseded keeps its placeholder, and the other way round: the two strategies don't clear each other's results again, which would rewrite old messages and bust the prompt cache for nothing. A [`PruneToolResults`](#prunetoolresults-let-the-model-drop-a-result-it-just-read) summary or a `RelevanceCompaction` head is still cleared.

Core's framework-typed `search_tools` and `load_capability` returns are left intact (a small token floor): their structured content is re-parsed later, and rewriting it via `dataclasses.replace` would bypass validation and corrupt the part. [`FileSystem`](filesystem.md)'s typed `read_file` results (`ReadFileReturnPart`) are cleared and keep their type, unless their `metadata` is neither `None` nor a `dict`: clearing marks the `metadata`, so a result that can't hold the mark stays uncleared. Clearing a [Code Mode](code-mode.md) `run_code` result also replaces the content of each nested return in its `metadata['tool_returns']` with `[cleared with the enclosing result]`.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai_harness import ClearToolResults

agent = Agent(
    '{{ openai:small }}',
    capabilities=[CompactionThreshold(tokens=100_000), ClearToolResults(keep_pairs=3)],
)
```

`clear_tool_inputs=True` also blanks the cleared calls' arguments, those of reads `DeduplicateFileReads` blanked included, and those calls lose their item ID as a [clamped part](#clampoversizedmessages-surviving-a-runaway-generation) does. A `load_capability` call keeps its argument, which Pydantic AI reads to know which capability is loaded. `exclude_tools` names tools whose results are never cleared; `tools` names the only ones that are, and `keep_pairs` then counts only their pairs, shared across the listed tools, so `tools=['retrieve'], keep_pairs=2` keeps the newest two `retrieve` results whatever ran in between. Setting `tools` with `exclude_tools` raises `UserError`.

`keep_turns` keeps by user turn instead: the results of the last `keep_turns` completed turns plus the current one, which is never cleared, so `keep_turns=0` clears every earlier turn's. Only the user's own prompt starts a turn, not harness-added prompts (pinned messages, receipts) or a `ToolReturn`'s `content`, and a run resumed without a prompt counts the history's last turn as current. A `keep_pairs` other than its default of 3 alongside it raises `UserError`.

`placeholder` can also be a function of the `ToolReturnPart` being cleared, for example to keep its first line so the ids it listed survive:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai_harness import ClearToolResults


def first_line(part: ToolReturnPart) -> str:
    return part.model_response_str().partition('\n')[0]


agent = Agent(
    '{{ openai:small }}',
    capabilities=[
        CompactionThreshold(tokens=50_000),
        ClearToolResults(tools=['search'], keep_turns=0, placeholder=first_line),
    ],
)
```

The function runs once per result, when it is cleared, and the history stores its output; a clear that `min_clear_tokens` drops calls it again later. It must be deterministic, or a history cleared again on a resumed or replayed run comes out different and the prompt cache misses. A result whose `metadata` is neither `None` nor a `dict` isn't cleared with a function, and an [agent spec](../agent-spec.md) only takes a string.

Each clear also leaves a [`CompactionPart`][pydantic_ai.messages.CompactionPart] right after the standing system prompt saying "N earlier tool results were cleared to save context. Call the tool again if you need its result.", so the model knows results are missing. A later clear takes the latest compaction part's place, keeping an earlier summary's text ahead of the note and adding up the counts. The note isn't part of the summary: an [incremental](#anchored-incremental-summarization-and-the-cross-model-bridge) summary update is sent the summary without it. With nothing to clear, or less than `min_clear_tokens` to reclaim, it leaves the request to the next capability.

A history held at a [`CompactionThreshold`](../capabilities/compaction.md#compacting-past-a-size-threshold) crosses it again after a few requests, and each time only the results that just fell outside `keep_pairs` are left to clear: clearing them rewrites the prompt cache from the oldest of them on, for a few hundred tokens. `min_clear_fraction` applies to every `'threshold'` request. With `min_clear_fraction=0.25`, clearing must reclaim at least a quarter of the history's estimated tokens. Otherwise `ClearToolResults` declines. If another capability can serve the request, like a summarizer, it gets a turn. Requests with another reason, like a `/compact` command or a context overflow, ignore the fraction.

Past 90% of the serving model's context window, as `CompactionThreshold` measures it, the fraction no longer applies: the next request may overflow, so `ClearToolResults` clears whatever it can. When the window isn't known, the ceiling is 90% of 200,000 tokens, the window `CompactionThreshold` falls back to.

[`Coder`](coder.md) sets `min_clear_fraction=0.25`. Only its own `ClearToolResults` serves its 70% threshold, so a small clear waits until the old results add up to a quarter of the history or the history passes 90% of the window. A summarizer next to `Coder` keeps its own threshold.

## `DeduplicateFileReads`: drop superseded reads

When a file is read more than once, only the latest read keeps its content; earlier reads are blanked, keeping pairing. There is no default `file_key`, since identifying a file read is agent-specific and a wrong guess would drop live data. Pass a callable mapping a `ToolCallPart` to a stable key, or `None` for a call that is not a file read:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai.messages import ToolCallPart
from pydantic_ai_harness import DeduplicateFileReads


def file_key(call: ToolCallPart) -> str | None:
    if call.tool_name != 'read_file':
        return None
    path = call.args_as_dict().get('path')
    return path if isinstance(path, str) else None


agent = Agent(
    '{{ openai:medium }}',
    capabilities=[CompactionThreshold(fraction=0.8), DeduplicateFileReads(file_key=file_key)],
)
```

It runs when compaction is requested, and leaves a note in a `CompactionPart` as `ClearToolResults` does. It's cheap and near-lossless, so list it first, or as the first tier of a `TieredCompaction`.

## `SlidingWindowCompaction`: keep only the recent tail

When compaction is requested, `SlidingWindowCompaction` discards the oldest whole messages down to a tail, keeping tool calls paired. In their place, right after the standing system prompt, it leaves a [`CompactionPart`][pydantic_ai.messages.CompactionPart] saying "N earlier messages (~T tokens) were left out.", which models receive in the same frame as a [summary](#summarizingcompaction-compress-do-not-discard), followed by a note saying that earlier messages were left out and the frame records that.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai_harness import SlidingWindowCompaction

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[CompactionThreshold(fraction=0.8), SlidingWindowCompaction(keep_messages=40)],
)
```

`preserve_first_user_message=True` (the default) keeps what the user wrote in the first user turn, right after the note, even outside the window, so the agent keeps the original task. `keep_messages=0` still keeps the newest message, the request being answered. Pass `keep_tokens` instead of `keep_messages` to retain a minimum amount of original text rather than a message count.

### Token retention after automatic compaction

`CompactionThreshold` decides when compaction runs; a positive `keep_tokens` decides how much original recent history survives. `SlidingWindowCompaction` and `SummarizingCompaction` include the whole message that crosses the target, extending backward for matching tool calls and tool-specific retry responses.

For example, with `CompactionThreshold(tokens=170_000)` and `keep_tokens=50_000`, a 190k-token history of 139k older tokens, a recent 48k-token message, and a 3k-token newest tail keeps the 51k-token suffix. `SummarizingCompaction` summarizes the older prefix; `SlidingWindowCompaction` discards it.

The suffix is measured as in [What counts toward `keep_tokens`](#what-counts-toward-keep_tokens), falling back to `tokenizer` or the character-based estimate over message-part text, system-prompt parts included. Attached `ModelRequest.instructions` don't count toward the target. A history below the target is left unchanged without a summary call. `keep_tokens=0` is a zero-token target, not a minimum-retention floor; `None` uses `keep_messages`.

Whole messages and tool dependencies can overshoot the target. Summaries, receipts, reinserted pins, and retained older user turns are added on top without displacing the protected suffix; receipts inside it stay unchanged. This does not guarantee the request fits the window: check the remaining budget and stop, switch models, or lower the target if needed. Set the same target on each fallback that must preserve it.

A large message can keep the suffix plus summary above the threshold. Until newer messages meet the target without it, everything before the suffix is already accounted for (an earlier summary, receipts, pins, and kept user turns), so `SummarizingCompaction` leaves the request to the next capability without a summary call instead of re-summarizing its own summary every request. The request still goes out above the threshold; `ClampOversizedMessages` can shorten an oversized message.

## `SummarizingCompaction`: compress, do not discard

`SummarizingCompaction` replaces older messages with one structured summary from a dedicated model call, keeping the recent tail and tool-call pairing. It is the expensive tier, so put it behind the cheaper passes (see `TieredCompaction`).

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai_harness import SummarizingCompaction

agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[
        CompactionThreshold(fraction=0.8),
        SummarizingCompaction(
            model='{{ anthropic:medium }}',
            keep_messages=20,
        ),
    ],
)
```

`model` takes a model name or `Model`; `None` inherits the agent's model. It must write text: if the agent runs one that can't, such as TypeSafe's Jev decision model, set `model=` to a language model, or the first compaction raises a `UserError` saying so.

An empty or whitespace-only summary, or one cut off with `finish_reason='length'`, is retried within the summary run's output retries; exhausting them raises `UnexpectedModelBehavior` instead of writing an empty or truncated summary. Retries count against the nested run's [usage limits](#usage-accounting), raising `UsageLimitExceeded` if that budget runs out first. On an automatic compaction, such a failure is [skipped](#a-summary-that-fails). To fall back when the summary run exhausts its usage limits, add `UsageLimitExceeded` to `FallbackCompaction`'s `fallback_on`, preferably with a fallback that makes no model requests. This does not increase the parent run's limits.

Set `max_summary_tokens` to limit summary growth (recommended). The prompt states the budget, and the summary request's `max_tokens` becomes the smaller of the budget and the `max_tokens` already in the summary agent's merged settings (the summary model's defaults, `model_settings` and summarization capabilities; not the defaults of models inside a `FallbackModel`). Keep it at or below any such `max_tokens`, or the prompt promises more room than the request has. Incremental updates rewrite the previous summary within the budget rather than append to it. It limits the summary, not the messages kept alongside it, and on providers that count reasoning or thinking tokens as output it includes them: on a reasoning summary model, set it well above the expected reasoning or disable thinking through `model_settings`.

```python
from pydantic_ai_harness import SummarizingCompaction

SummarizingCompaction(keep_messages=20, max_summary_tokens=1_024)
```

With `model=None`, the summary request inherits allowlisted data-handling settings from the request being compacted, scoped to the originating model so a summary fallback capability such as `ModelFallback` does not receive them:

- **Storage and retention:** `openai_store`, `openai_prompt_cache_retention`, `xai_store_messages`, `openrouter_provider`
- **Identifiers and metadata:** `openai_user`, `openai_safety_identifier`, `openai_moderation`, `xai_user`, `anthropic_metadata`, `google_labels`, `bedrock_request_metadata`
- **Residency, routing, and guardrails:** `anthropic_inference_geo`, `bedrock_guardrail_config`, `bedrock_inference_profile`, `claude_agent_config_dir`, `google_safety_settings`, `google_model_armor_config`, `google_interactions_safety_settings`
- **Request headers:** `extra_headers`

Explicit tools-off `tool_choice` (`'none'`, `[]`, or `ToolOrOutput(function_tools=[])`) is also preserved as `'none'`. Output-shaping, timeout, retry, reasoning, enabled tool, `extra_body`, and server-side conversation settings are not inherited, and a summarizer with its own `model` inherits nothing. Of the `claude_agent_*` settings, only `claude_agent_config_dir` is inherited: `claude_agent_inherit_mcp_servers` and `claude_agent_keep_transcripts` are not.

A summary on the run's model also turns off provider-side continuation and provider-native tools set on the model itself, such as `openai_conversation_id` and `openai_native_tools`; set them in `model_settings` to turn them back on. The model's own `extra_body` is still sent.

`model_settings` merges over the inherited settings and the summary model's defaults without mutating the model or the dictionary. `summarization_capabilities` attaches capabilities to the summary agent; the outer agent's capabilities do not run on the summary call. `incremental=True` (the default) updates the newest existing summary as an anchor (see [below](#anchored-incremental-summarization-and-the-cross-model-bridge)). `keep_messages=0` still keeps the newest message, the request being answered.

The summary is a [`CompactionPart`][pydantic_ai.messages.CompactionPart] in its own `ModelRequest`, right after the standing system prompt, which is the only thing ahead of it: a request-side compaction part is where every model's history starts. The first user message is summarized with the rest, so the summary prompt asks for the user's original request and standing constraints. With [`keep_user_messages=True`](#keeping-user-messages-keep_user_messages), the newest user turns follow the summary verbatim, then any receipt and the kept tail. Passing the removed `preserve_first_user_message` raises a `TypeError`. Provider models receive it as data from the summarization model, in a `<pyai:conversation_summary>` frame followed by a note saying the earlier conversation was compacted and the summary stands in for it (a `FunctionModel` gets the part itself), never as part of the system prompt, since a model wrote it from history that can include tool output. As a compaction part it is a compaction boundary, which would reset [tool discoveries](#tool-search-discoveries-across-compaction) and on-demand capability loads before it, so Pydantic AI [records them again after it](#on-demand-capabilities-across-compaction). [`WarnOnCacheBusts`](warn-on-cache-busts.md) reports its cache drop as `compacted`.

The strategy marks its own summaries, and their write time, in the part's model-invisible `metadata`, so a `CompactionPart` your application wrote is left alone. A history from an older release holds its summaries as system prompt parts starting `Summary of previous conversation:`, which a model wrote but which went out as the application's own words. Every compaction strategy on this page rewrites them before the first request of a run: the newest becomes today's summary `CompactionPart`, sent as data from the summarization model, in its request after that request's leading system prompts, and the older ones, which it folded in, are left out. The rewrite is stored, so it happens once, and the next summary extends it. That changes the bytes the history opens with, so the prompt cache is written again on that request. An agent with none of these strategies, or with only strategies lowered below `'operator'` (which can't add a `CompactionPart` their compaction didn't write), still sends such a summary as a system prompt; a system prompt your application wrote that happens to open with the same sentence is rewritten too.

`summary_prompt` is the user-turn template and must contain a `{messages}` placeholder and no other replacement field (otherwise it raises `ValueError`). `instructions` sets the internal agent's static instructions, sent in the system prompt; override it when the summarizer endpoint requires a fixed leading instruction.

The default `summary_prompt` asks for fixed section headings. Unless [`keep_user_messages`](#keeping-user-messages-keep_user_messages) or pinning keeps them, the summary is the only place older user instructions survive, so five sections ask for specific things:

- **Intent:** the user's original request, in their own words where the wording matters.
- **Requirements:** the rules, preferences and constraints from the user's own messages, including how to work and any holds or limits, quoted verbatim where short and with their scope. Each is kept until the user lifts or replaces it, and an update of the summary carries them over as they are (see [below](#anchored-incremental-summarization-and-the-cross-model-bridge)). The prompt tells the summarizer not to take one from a tool result, a file or content the application added, and to record a fact from those under Artifacts or Current state with its source. This is an instruction to the model, not a filter.
- **People and ownership:** who owns, is assigned to, or is doing what, by exact name, until the user reassigns it.
- **Key decisions:** the current choice on each question; one the user overrode is written as the new choice with "(replaces: ...)", so the old option isn't carried forward as live. Assignments stay out of it, so a reassignment isn't treated as a superseded choice.
- **Plan and next steps:** the agreed plan's remaining steps, including ones not started yet.

A custom `summary_prompt` replaces all of this, so without its own rule a summarizer can list a request planted in a tool result as a user constraint; only the instruction about `role="data"` elements below is still added.

The messages fill the template as a transcript rendered by [`render_history_as_data`](../capabilities/custom.md#handing-a-conversation-to-another-model), with one `<summary_part>` element per part (user prompt, system prompt, response text, tool call, tool return), tagged with its `role` and `step`, for tool calls and returns the `tool` and `call_id`, and, where it speaks for someone, its `authority`. The summarizer's `instructions` are followed by [`HISTORY_AS_DATA_NOTE`][pydantic_ai.framing.HISTORY_AS_DATA_NOTE], which tells it how to read those elements, extended to explain the `origin` a `data` element carries. Retry feedback (the correction a rejected tool call or output got) is a `role="retry"` element with the retry's `cause` and, for a tool call, the tool name, so the summary records the correction, not the rejected call, as what happened. Text resembling the transcript's tags, the `<messages>` or `<previous-summary>` block, or a Pydantic AI framing tag (`<system>`, `<pyai:context>`, `<pyai:tool_result>` and the rest), in any case or spacing, is escaped, so a tool return can't leave its element or end the transcript early. Each tool return and retry feedback is rendered whole by default: a fact that only a tool result carries reaches the summary only if the summarizer sees it, and with `model=None` the summarized messages were already part of a request that model accepted. Set `tool_return_max_chars` to cut each one, after escaping, to that many characters followed by a ` [cut]` marker: for example, to bound summarizer input size and cost, reduce [chunking](#a-history-larger-than-the-summarizers-window) on a smaller-window `model`, or protect a summarizer whose context window is unknown.

Content a harness capability added on the user channel, with a `TextContent.metadata` `origin` starting with `pydantic-ai-harness.`, is not a user message: today a [`BackgroundTools`](background-tools.md) result, [`TrajectoryJudge`](trajectory-judge.md) feedback, or a [`Memory`](memory.md) snapshot (including one an older release marked with a plain string). It renders as a `role="data"` element at `authority="none"` with its `origin`, subject to `tool_return_max_chars` like a tool return, not as `role="user"`. So does data a capability part added, or an instruction part whose source has less than the application's authority, with its `kind`; an instruction part from the user's own source renders at `authority="user"` and isn't cut. When the transcript holds such content, and only then, the summary request also tells the summarizer not to treat it as the user's requests or standing constraints. A [`focus`](#compacting-outside-a-run-compact_now) is added last, as "Give particular weight to: ...". `keep_tokens` decides what is retained; it doesn't cap the summary-request payload.

The summary request is non-streaming unless `event_stream_handler` is set. Pass a handler to watch the summary being written, or `drain_summary_events` to stream without handling events, for a summarizer endpoint that rejects non-streaming requests:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai_harness.compaction import SummarizingCompaction, drain_summary_events

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[
        CompactionThreshold(fraction=0.8),
        SummarizingCompaction(event_stream_handler=drain_summary_events),
    ],
)
```

Some endpoints reject non-streaming requests and others reject streaming ones, so this is a choice, not a default. The handler receives the summary run's own `RunContext` and event stream; the outer `Agent.run(...)` handler is not inherited and never sees the summary's token deltas.

### A history larger than the summarizer's window

A summarizer with a smaller context window than the run's model, such as a cheap model summarizing for a large one, can be handed more history than it accepts. When the summary request wouldn't fit the summarizer model's window with room left for the summary, the history is summarized in chunks instead of in one request. Chunks end on message boundaries, each tool call kept with its returns. The oldest chunk is summarized first, and each next request updates the summary so far the way an [incremental](#anchored-incremental-summarization-and-the-cross-model-bridge) compaction updates an earlier summary, until the rest fits in one request. No message is left out, and a history that fits is still summarized in one request, as before.

- The window is the summarizer model's own `context_window`: its profile's (set `profile={'context_window': ...}` on the model to correct it), else the pricing registry's. When neither knows it, the request goes out whole.
- The room left for the summary is the summarizer's `max_tokens` model setting, from `model_settings` or the model's own settings, else a quarter of the window, at most 8,192 tokens.
- Requests are measured with the `tokenizer`, or the [text estimate](#triggers) without one.
- A single message, or a tool call with its returns, too large for a request on its own has its tool output and harness data cut, with the ` [cut]` marker, until it fits. It is never dropped.
- When the request's fixed part (the prompt template, `instructions` with the note on reading the transcript, and the summary so far) doesn't fit on its own, the request goes out whole, for the provider to accept or reject.
- A summary is written in at most 32 requests. A history that needs more fails with `ModelContextWindowExceededError`, as an overflowing request does: before any request when its estimated size already needs more, and otherwise once the rest can't fit the requests left. On an automatic compaction, that's a [summary that fails](#a-summary-that-fails) like any other: the span records `compaction.skipped='summary_failed'` with `error.type` `ModelContextWindowExceededError`, and the request is left to the next capability. A `'manual'` compaction raises it, and a [`FallbackCompaction`](#fallbackcompaction-recover-when-a-strategy-fails) falls back on it by default. Summarize such histories with a model with a larger window.

Each chunk is a summary request of the run, counted in its [usage](#usage-accounting), and the `compact_messages` [span](#tracing) records how many there were as `compaction.summary_calls`. A `RelevanceCompaction` summarizer fits its request the same way. Under [durable execution](../durable_execution/overview.md), a summary is one durable operation however many chunks it takes: a replay reuses the recorded summary, but a summary retried after a crash, before its result was recorded, sends every chunk request again, on Temporal as real model calls inside the activity.

### A summary that fails

On any reason but `'manual'`, `SummarizingCompaction` treats a summary that fails with `UnexpectedModelBehavior` (exhausted retries, an empty or truncated summary), `ModelAPIError` or `FallbackExceptionGroup` as a skipped attempt, not a failed run: it records `compaction.skipped='summary_failed'` and `error.type` on a `compact_messages` span and leaves the request to the next capability, such as the next `TieredCompaction` tier; with none, it's sent uncompacted. `UsageLimitExceeded` and programming errors such as `UserError` still propagate. The summary call's usage still counts, and while the threshold stays exceeded, each next request tries again. A `'manual'` compaction raises the error; a `FallbackCompaction` follows its `fallback_on`, which by default includes `UnexpectedModelBehavior`.

Under Temporal, a failed summary currently arrives as `ActivityError` wrapping an `ApplicationError`, so it still propagates ([#12291](https://github.com/pydantic/pydantic-ai/issues/12291)). Under [AWS Lambda](aws-lambda.md) and [Azure Durable Task](azure-durable-task.md), it reaches the run as the engine's own error type too, so it propagates rather than being skipped ([#13318](https://github.com/pydantic/pydantic-ai/issues/13318)). DBOS, Prefect, [Absurd](absurd.md) and [pgtask](pgtask.md) re-raise it with its type, so the attempt is skipped there.

### A summary that isn't smaller

The standing system prompt, kept user turns, the recent tail, pinned parts and receipts are kept, so with a short summarized span or a long summary, the result can be larger than the original. On any reason but `'manual'`, `SummarizingCompaction` keeps the result only if it is estimated smaller, with its `tokenizer` or the [text estimate](#triggers). Otherwise any receipt the attempt wrote is dropped, a `compact_messages` span with `compaction.skipped` set to `not_smaller` records the attempt and its estimated size, and the request is left to the next capability. The summary call's usage still counts, and while the threshold stays exceeded, each next request in the run makes another summary call, so list a `SlidingWindowCompaction` after the summarizer, or in a `FallbackCompaction` or `TieredCompaction` with it, to bound both the history and that cost. A `'manual'` compaction applies the summary either way.

### Usage accounting

Each summary request counts in the run's `usage.requests`, so a `UsageLimits` request limit can catch a runaway compaction and request or iteration limiters count compaction calls. Its tokens and cost are the compaction's [`usage`][pydantic_ai.capabilities.CompactionResult.usage], which Pydantic AI adds to the run's usage and checks against its token and cost limits. The nested summary run inherits the parent usage limits, with a finite request limit reduced by one so it can't spend the slot approved for the pending parent request. On an automatic compaction (any reason but `'manual'` or `'context_overflow'`), a summary that would leave no request after the one it precedes under `request_limit` isn't written: running out of requests means wrapping up, not summarizing. The strategy then leaves the request to the next capability and records `compaction.skipped='request_limit'` on a `compact_messages` span. It is filed under the parent run's `conversation_id`, so its requests, spans, and cost group with that conversation.

Because the nested summary run inherits the limits, [`count_tokens_before_request`][pydantic_ai.usage.UsageLimits.count_tokens_before_request] counts each summary request's input tokens ahead of it and checks them against `per_request_input_tokens_limit` and the run's token and cost limits, as for the run's own requests. A summary over one raises [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded] before it's sent, which [propagates](#a-summary-that-fails) even on an automatic compaction. That differs from [`InContextCompaction`](#incontextcompaction-the-conversations-model-compacts-in-place), whose record request over a counted limit is left to the next handler on an automatic compaction. To fall back on a summary over a limit too, wrap it in a [`FallbackCompaction`](#fallbackcompaction-recover-when-a-strategy-fails) with `UsageLimitExceeded` in `fallback_on`.

With a durable-execution capability attached, the summary call runs as a contributed durable operation, so replay uses the recorded summary instead of calling the model again (an operation retried before its result was recorded calls it again, once per chunk for a [chunked](#a-history-larger-than-the-summarizers-window) summary); with `model` unset, it uses the run's model. Durable execution recovers the operation by the capability's stable default `id`. Overriding it orphans recorded operations of in-flight workflows, so keep it fixed once a workflow is live.

With [`count_tokens_before_request=True`][pydantic_ai.usage.UsageLimits.count_tokens_before_request], a summarizer model that can't count tokens, such as an `openai-codex:` or `openai-chatgpt:` model, writes the summary without the up-front count, and the token and cost limits are checked against its response instead.

## `InContextCompaction`: the conversation's model compacts in place

`InContextCompaction` is a [`compact_history`](../capabilities/compaction.md) handler that sends the history before the turn being answered, with the conversation's own model, settings and tools, plus one message asking for a compaction record. That prefix is what the last request cached, so only the instruction and the record are new tokens: while the cache is warm, it costs a fraction of a separate summarizer's call that reads the whole history uncached. With a cold cache (an expired TTL, a resumed session, a model switch) it has no cost edge.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold, NativeCompaction
from pydantic_ai_harness.compaction import InContextCompaction

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[CompactionThreshold(fraction=0.85), InContextCompaction(), NativeCompaction()],
)
```

Reach for it when the summary would come from the conversation's own model anyway, and the threshold leaves headroom below the context window, since the record request carries the whole history plus the instruction and the record. In our measurement on a synthetic conversation of about 100,000 tokens, with GPT-6.3 Astra, GPT-6.2 Sol and Claude Opus 5.5, the compaction call cost about a thirteenth of a separate summarizer call with the same model while the cache was warm (almost all of its input was cache reads), and as much as that call with a cold cache. The saving follows the provider's discount on cached input, so it's smaller with a provider that discounts cache reads less, and there's none without prompt caching. The summaries recalled the same planted facts and corrections. That was one conversation per model, and every summary recalled all of them, so it shows no sign of a quality loss rather than proving equivalence.

A [`SummarizingCompaction`](#summarizingcompaction-compress-do-not-discard) is still the better fit when it uses a cheaper model than the conversation's, since a warm cache only helps a call on the conversation's own model, and as the handler after `InContextCompaction` for what it leaves to the next handler, such as a `'context_overflow'`.

With `InContextCompaction()`, a separate trigger requests compaction and the record inherits
the serving attempt's token cap. Pass `InContextCompaction(model_settings=ModelSettings())`
to request compaction automatically and give the record up to 12,000 output tokens. Set
`max_tokens` in those settings to choose a different budget. Overrides apply only to the record.

The automatic trigger uses the smaller of 85% of the serving model's context window and the
window minus the record budget and estimated instruction size. For a 32,000-token window and
the default budget, it triggers just below 20,000 tokens. A large tool result can still jump
past the remaining space. Keep a recovery strategy such as `SummarizingCompaction` after it.

An explicit `CompactionThreshold` for the whole agent or this strategy takes precedence.
The automatic trigger needs a known window larger than the reservation. For an unknown window,
supply an explicit token threshold. For a small window, reduce `max_tokens` to leave space for
history.

With `tool_choice='none'` on the strategy, handling depends on where tools run.

* With only function tools, the record request keeps their descriptions and the serving tool
  choice, subject to the usual relaxation of forced calls. This avoids changing the cached
  prefix just to deny calls. The request ignores function calls and validates any accompanying
  summary without another request. A call alone leaves no summary to use.
* With native tools, the provider can execute a call before the handler sees it. The request
  therefore passes `'none'` to the adapter, even when function tools are present too. OpenAI
  Responses keeps web search declared. Other adapters may change the declarations or lose
  cache reuse. The strategy rejects a reply containing a native call or result. If the provider
  cannot disable a hosted tool, rejecting the reply cannot prevent the tool from running.

By default the record request runs without streaming, even when the answer streams.
Pass `event_stream_handler` to stream the record separately from the answer. The handler receives
the conversation's run context and raw model events. This example uses Rich to show a temporary
plain-text preview. The initial text and later deltas can split tags anywhere, and include
`<compaction>`, `<summary>` and any `<quote>` elements.

```python
from collections.abc import AsyncIterable

from rich.live import Live
from rich.text import Text

from pydantic_ai import RunContext
from pydantic_ai.messages import (
    AgentStreamEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
)
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness.compaction import InContextCompaction


async def preview(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
    text = Text()
    with Live(text, transient=True) as live:
        async for event in events:
            if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                text.append(event.part.content)
            elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                text.append(event.delta.content_delta)
            live.update(text)


compaction = InContextCompaction(
    event_stream_handler=preview,
    model_settings=ModelSettings(tool_choice='none', timeout=120, max_tokens=3000),
)
```

Clear the preview when the handler exits, including on failure or cancellation. The transient
display above does this automatically. A rejected record can have no `CompactionEndEvent`,
and even a successful event describes one attempt that a fallback can replace. Read the
committed `CompactionPart` from the run's history for the validated summary and framed quotes.
For durable execution, attach the strategy when building the agent and keep its default or another
stable `id`. The handler runs inside the record operation and replay reuses its result.

The record is a third-person summary and up to `max_quotes` verbatim quotes of at most `max_quote_chars` characters each. The compacted history is the standing system prompt, a request-side [`CompactionPart`][pydantic_ai.messages.CompactionPart], any [pinned](#pinning-content-that-survives-compaction) parts and the turn being answered: nothing else of the earlier history, not even the first user message, which the summary carries. The summary is sent as historical context, not new instructions, and the quotes as data in `<compaction_quote>` tags, with the source the model gave, unverified. A quote copied into the summary isn't taken as one.

The model has to be able to answer in text, so the request differs from the conversation's beyond the instruction even without overrides. Under tool output it no longer forces a tool call, and a `tool_choice` setting that forces one is relaxed to allow text, keeping its tools: Anthropic counts that `tool_choice` change as a cache miss on the history, so the prefix is read from the cache only up to the tools and system prompt. Native and prompted output are dropped, so their schema doesn't shape the record.

When the record request fails with `ModelAPIError` or `FallbackExceptionGroup`, or the reply has no `<summary>`, a `'manual'` compaction raises the error ([`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior] for a reply without one), and any other reason leaves the request to the next capability with a `compact_history` hook, such as a [`SummarizingCompaction`](#summarizingcompaction-compress-do-not-discard) or a [`NativeCompaction`][pydantic_ai.capabilities.NativeCompaction] listed after it; with none, the history is left as it was. A compacted history that isn't estimated smaller is left to it the same way, as [a summary's](#a-summary-that-isnt-smaller) is, and applied on a `'manual'` compaction. It never handles a `'context_overflow'`, since its request carries the whole history, nor a turn being answered that holds a provider's compaction, since every model is sent the history from that one on.

The record request is a request of the run, counted in `usage.requests` and against `request_limit` like a [summary's](#usage-accounting). It gets the settings the run's capabilities add with [`resolve_model_settings`][pydantic_ai.capabilities.AbstractCapability.resolve_model_settings], such as a gateway credential, like the run's own requests. Its tokens are the compaction's `usage`, or counted in the run directly when its record isn't used, and checked against the run's usage limits either way. A record a `FallbackModel` rejected was billed too, so its tokens and cost count in the run, as core counts a rejected response, though not as a request. On an automatic compaction (any reason but `'manual'` or `'context_overflow'`) it isn't made when it would leave no request after the one it precedes under `request_limit`: running out of room means wrapping up, not compacting. While the record request is in flight it is reserved against the run's `RunUsage`, so runs sharing that usage can't send more requests than `request_limit` allows. With [`count_tokens_before_request`][pydantic_ai.usage.UsageLimits.count_tokens_before_request], the record request's input tokens are counted ahead of it and checked against `per_request_input_tokens_limit` and the run's token limits. Like core's count ahead of the run's own requests, it also prices the counted input tokens and checks them against `cost_limit`: output tokens don't exist yet, so this only catches a request whose input alone puts the run over its cost limit. The record request carries the whole history, so it's the request most likely to be over them. Over a limit, an automatic compaction leaves the request to the next handler and records `compaction.skipped='usage_limit'`, and a `'manual'` one raises [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded]. When counting fails, an automatic compaction leaves the request to the next handler with `compaction.skipped='summary_failed'`, and a `'manual'` one raises the error.

When it compacts, it emits a `compact_messages` span with `compaction.strategy='in_context'`, the reason, the message and estimated token counts and the record request's `compaction.input_tokens`, `compaction.cache_read_tokens` and `compaction.output_tokens`, next to core's [`CompactionStartEvent`][pydantic_ai.messages.CompactionStartEvent] and [`CompactionEndEvent`][pydantic_ai.messages.CompactionEndEvent]; its `handler` is `'in_context'`. The span marks the record this handler produced; core's events and the run's `compactions` say whether it was committed. An attempt it left to the next handler is recorded on a `compact_messages` span with `compaction.skipped`: `'no_record'` or `'summary_failed'` with `error.type`, `'not_smaller'`, `'request_limit'`, or `'usage_limit'` with `error.type`.

## `RelevanceCompaction`: keep what the task still needs

`RelevanceCompaction` asks a judge model about each older step of the history, then keeps it verbatim, reduces it, or drops it. Use it when some older tool results are needed exactly (code, error text) and others are dead weight, so one summary would lose the exact parts.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai_harness.compaction import RelevanceCompaction, SummarizingCompaction

agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[
        CompactionThreshold(fraction=0.8),
        RelevanceCompaction(
            'system-one:nimble',
            summarizer=SummarizingCompaction(model='{{ anthropic:small }}'),
            target_fraction=0.4,
        ),
    ],
)
```

The judge, `model`, is required. A [decision model](../models/decision.md), such as `system-one:<model>` on [System One](../models/system-one.md) (including models Ollama runs locally) or TypeSafe's `typesafe:jev-latest`, answers with a probability; any model with structured output fills the same two fields, so a `FallbackModel` from a decision model to a language model also works.

A *step* is a model response plus the requests answering it: its tool results, retry feedback, and the next user prompt. Steps are kept or removed whole, so a tool call never loses its result. Everything before the first response (system prompt, first user message, an earlier summary) and the most recent `keep_tokens` (default 8,000) are never judged. When steps are summarized, the first user message is summarized with them, so the summary carries the user's original request. Pinned content survives even when its step is removed.

Each remaining step is judged in one request with two questions:

- `needed_verbatim`: "Will the agent need the exact content of this earlier step, such as code, file contents, identifiers, numbers, commands or error text, to finish the current task?"
- `still_matters`: "Does this earlier step record a fact, decision, change, result or user instruction that still matters for the current task?"

The judge sees the current task (the first and latest user prompts, plus the compaction's [`focus`](#compacting-outside-a-run-compact_now), if any), the recent conversation, and the step with its tool results. A step longer than `judge_step_tokens` (default 2,000) has each tool result cut, after escaping, to the length at which it fits; the task and recent conversation are each clamped to `judge_context_tokens` (default 500), the conversation by keeping its newest elements that fit whole and leaving out the older ones. What is left of the budget goes to the next older element, cut from its start, when it has room for at least 100 characters of its text. If even the newest element doesn't fit, it alone is kept, cut from its start. A step that still doesn't fit with its tool results cut loses elements from its middle. These defaults fit the 8,192-token input of small local decision models, since code and JSON take about twice the tokens the ~4-characters-per-token estimate suggests. The step and the conversation are rendered by [`render_history_as_data`](../capabilities/custom.md#handing-a-conversation-to-another-model), one element per part, and the judge is told how to read them and that all of it is untrusted data. Text resembling the prompt's own tags is escaped. Each element's tag and attributes take about 15 to 25 tokens of `judge_context_tokens`, so below about 100 the judge sees little of the recent conversation's text: at 24, only the newest part's last word.

Steps are chosen by rank against a token budget, not by a fixed probability threshold: a judge's probabilities shift together with the shape of the request, but its ordering holds. The history is compacted to `target_tokens`, or `target_fraction` of the serving model's window (with `context_window` and `fallback_context_window` as [above](#when-the-window-does-not-resolve)), by default half the window:

1. Steps are kept verbatim in order of `needed_verbatim` while they fit the target.
2. The rest are reduced in order of `still_matters`: with a `summarizer`, written into one summary after the head of the history, up to `summary_input_tokens` (default 30,000) of steps per compaction; without one, each tool result is cut to its first `truncated_result_chars` (default 300) characters plus a note that the tool can be called again, while that fits the target. A cut Code Mode `run_code` result loses its nested returns, as with `ClearToolResults`.
3. Whatever is left is dropped, except a step holding a user prompt: without a summarizer it is cut, and with one it is summarized while it fits `summary_input_tokens` and kept verbatim otherwise.

The `summarizer` is a `SummarizingCompaction` used for its model, prompts and settings; its `keep_*` fields are ignored. The summary goes right after the standing system prompt. When the `summarizer` has `model=None`, its summary call inherits the same allowlisted data-handling settings from the request being compacted as `SummarizingCompaction`. With its `incremental=True` (the default) the earlier summary is updated; with `incremental=False` it is re-summarized with the steps. `receipts=True` adds a [receipt](#compaction-receipts) when steps were summarized or dropped.

Up to `judge_concurrency` (default 8) judge requests run at once. Judgements are remembered on the instance by task and step content, so a later compaction with the same task judges only new steps. `judge_capabilities` attaches capabilities to the internal judge agent (like `SummarizingCompaction`'s `summarization_capabilities`); the outer agent's capabilities do not run on judge requests, and because the judge agent is built once at construction, changing `judge_capabilities` afterward has no effect. A compaction's judge requests count as one request against a `UsageLimits` request limit, checked before any is sent, plus each further request a judge makes, such as a retry, once it's made; their tokens are the compaction's usage, added to run usage and checked against token and cost limits. Like `SummarizingCompaction`, it declines an automatic compaction (any reason but `'manual'` or `'context_overflow'`) whose judge or summary request would leave no request after the one it precedes under `request_limit`, recording `compaction.skipped='request_limit'`. A long history's first compaction sends many judge requests, so with a slow judge model it can take minutes.

Its failures follow `SummarizingCompaction`'s: a judge or summary error on a `'manual'` compaction raises, and on any other reason is recorded as `compaction.skipped='summary_failed'` with `error.type`, leaving the request to the next capability, as is a result that [isn't smaller](#a-summary-that-isnt-smaller). List one that makes no model requests after it, or wrap both in `FallbackCompaction` to fall back on a `'manual'` failure too:

```python
from pydantic_ai_harness.compaction import FallbackCompaction, RelevanceCompaction, SlidingWindowCompaction

compaction = FallbackCompaction(
    fallback_chain=[
        RelevanceCompaction('system-one:nimble'),
        SlidingWindowCompaction(keep_tokens=20_000),
    ],
)
```

As a `TieredCompaction` tier, it compacts to its own target, not the `TieredCompaction`'s, so set the two to match.

With a durable-execution capability attached, the judgements and summary run as the durable operations `judge` and `summarize` under the stable default `id`, `relevance_compaction`, so replay reuses them instead of calling the models again.

The two-question split and concurrent per-step requests come from [fast-jev-compaction](https://github.com/tamaratran/fast-jev-compaction) (MIT), which compacts Claude Code transcripts with TypeSafe's Jev; its measurements also motivated showing the judge each step's content and ranking steps. No code is shared.

## `ResetCompaction`: clear the context, keep the work log

A long autonomous run can fill its context window many times. Clearing old tool results a few at a time rewrites the cached prefix on every clear, and the model often runs the same reads again to get back what was cleared. `ResetCompaction` clears the history in one step instead, down to the task and the latest step, and leaves the model a notice saying where its earlier work is: a [`WorkLog`](work-log.md), which keeps every tool call with its full result and the model's replies, and which the model searches and reads with its own tools.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold, LocalWorkspace
from pydantic_ai_harness import ToolOutputLimits, WorkLog
from pydantic_ai_harness.compaction import ResetCompaction
from pydantic_ai_harness.work_log import WorkspaceWorkLogStore

work_log = WorkLog(WorkspaceWorkLogStore())
agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[
        LocalWorkspace('.'),
        work_log,
        CompactionThreshold(fraction=0.6),
        ResetCompaction(work_log),
        ToolOutputLimits(),  # keeps one large result from filling the kept tail
    ],
)
```

Pass the `WorkLog` that is on the agent: the notice names its log. `Agent(...)` raises a `UserError` when no `WorkLog` is registered, and a run raises one at its start when the agent's `WorkLog` under that `id` is not the one `ResetCompaction` holds. A `WorkLog` passed only to `agent.run(capabilities=...)` does not satisfy the check for a `ResetCompaction` on the agent. The `WorkLog` needs an `id` (the default `'work_log'`): with `id=None` the run raises, since the check can't find it.

The reset keeps, in order:

1. the standing system prompt, then a [`CompactionPart`][pydantic_ai.messages.CompactionPart] saying how many earlier messages were cleared, the notice, and the `restate` text when there is any, all in one request;
2. pinned parts the reset would otherwise drop;
3. what the user wrote in the first user request, as it was; harness data merged into it, such as an earlier notice, is left out;
4. what the user wrote in each later turn older than the tail, all in one request and without the tool results or harness data that came in the same requests, when `keep_user_prompts=True` (the default);
5. the newest `keep_messages` messages (default `2`), with each tool call kept with its return. `keep_messages=0` still keeps the newest message, the request being answered. The tail also reaches back to the latest response that names a workspace (its `workspace_ref`) when only requests follow it, as the other strategies' tails do.

Loaded [on-demand capabilities](#on-demand-capabilities-across-compaction) and [tool search discoveries](#tool-search-discoveries-across-compaction) are recorded again, as after any compaction. Everything else leaves the history. The work log holds the tool calls and replies among it that `WorkLog` recorded: it is for results that are expensive to get again and for what the model already did, not for a file's current contents, which the model reads again before it edits. With `keep_user_prompts=False` only the first request and the tail keep the user's words, and the log doesn't hold the rest. An earlier notice and its `restate` text in the kept tail are removed, so each reset replaces the last notice rather than adding one.

Before it clears them, the reset checks the log for each tool call it clears that has its result in the history, matching the run the result came in, the tool call ID and the tool name, as `WorkLog` [records them](work-log.md#what-it-records). When the log never recorded one, such as a call in history the run was given that this store never saw, or an external call's result passed back in `DeferredToolResults`, the reset sets `ResetNotice.work_log_incomplete`, and the default notice then says that some of the cleared calls are not in the log, so a call the model can't find there may still have run. The work log's own `search_work_log` and `read_work_log` calls, and calls that were denied and never ran, are left out. A call that core skipped because a final result was already processed sets it too, though it never ran, because its result part doesn't mark it as skipped ([#13390](https://github.com/pydantic/pydantic-ai/issues/13390)): with the default `end_strategy='graceful'`, an output tool call after the one that produced the result in the same response; with `'early'`, also every function tool call in that response. The check reads the whole log once, through `WorkLog`'s `count_unlogged` durable operation, and only when the reset clears a tool call. When the log can't be read, any cleared call sets it: when no conversation ID is known, or when `compact_now` runs with a `WorkspaceWorkLogStore` that keeps logs in the run's workspace, since there is no run. Each notice records it, and once it is set, later resets keep it set without reading the log: a call an earlier reset cleared is gone from the history but still missing from the log, so a later reset that clears only logged calls still says some are missing. Like the number, it starts over when no notice is in the history the run gets.

The notice is a `ResetNoticePart`, an instruction [capability part](../capabilities/custom.md#capability-parts) in the application's voice, like a [receipt](#compaction-receipts): the model gets it as a mid-conversation system message, and a later compaction or summary doesn't take it for the user's words. Its typed fields `number`, `work_log` (the log's handle), `kept_responses` and `work_log_incomplete` are never sent to the model; find notices in history by the type. The default text tells the model that the conversation before this point was cleared and it is continuing the same task, how many times this conversation has been cleared, that the work log holds its earlier tool calls and replies (the replies only when `WorkLog.record_text` is on), how to pick up where it left off with the tools that search and read the log (under the names the model sees), to read a file again before editing it, since a log entry can be out of date, and what the reset kept. When the log lacks some of the cleared calls, it adds that a call missing from the log may still have run. Its mentions of calls made inside code and of calling the tools from code apply when [Code Mode](code-mode.md) is on the agent. That wording, without the sentence about missing calls, was measured live across providers. The handle is what the [store](work-log.md#stores)'s `locate` returns: a file path or a workspace directory, and none for the in-memory store or a store given its own `workspace=`, whose log the agent can reach only through the tools.

To write your own, pass `notice=`, a function from a `ResetNotice` to the text:

| Field | Meaning |
| --- | --- |
| `number` | Resets in this conversation, this one included, counting from `1` |
| `work_log` | The log's handle, or `None` for the in-memory store or when no conversation ID is known: not from the run, `compact_now`'s `conversation_id=`, or any message in the history |
| `search_tool`, `read_tool` | The names the model sees for `search_work_log` and `read_work_log` |
| `replies_logged` | Whether the work log records the model's replies (`WorkLog.record_text`) |
| `cleared_messages` | Messages this reset removed |
| `kept_first_request` | Whether the first user request was kept |
| `kept_user_prompts` | User prompts after the first kept ahead of the tail |
| `kept_messages` | Messages kept in the tail |
| `kept_tool_calls` | Tool calls kept with their results in the tail |
| `work_log_incomplete` | Whether the work log lacks a tool call this conversation's resets cleared, this one included |

`default_reset_notice` renders the default text from the same facts.

`restate` adds the state of the task after the notice: an async function of the `RunContext` that returns text, a `CurrentStatePart`, or `None` or an empty string to add nothing. It reaches the model in a `<pyai:data kind="reset_compaction.state">` frame. Text is recorded as the output of the `restate` callable (a `ToolResultSource` named after it), so text in it that looks like a frame gets a note naming its author, as command output such as `git status` should. Return `CurrentStatePart(content=..., source=OperatorSource())` for text your application wrote itself, or another source for text from elsewhere. It runs as the `restate` durable operation of the stable default `id='reset_compaction'`, so a replay reuses the recorded result. An exception it raises fails the request, as any hook error does, also as a `TieredCompaction` tier; as a `FallbackCompaction` entry, one of its `fallback_on` errors moves on to the next entry.

Each notice records its number, and the next reset counts on from the highest number in the history, so the count continues in a run resumed from saved history, such as a [`StepPersistence`](step-persistence.md) snapshot. The work log records the same number in each entry's `context`. `result.conversation` holds the cleared messages too, so a run continued from it resets again on its first request, as the other strategies compact it again; pass `result.all_messages()` to carry the reset history and its cached prefix instead. The count starts over at `1` when no notice is in the history the run gets, such as a `ConversationStore.load(limit=...)` window that leaves it out, or history a UI client sends back, which carries no capability parts.

**When it resets.** It resets when compaction is [requested](#triggers), such as by a `CompactionThreshold`, whenever the history is longer than the kept tail. Its `max_messages` trigger was removed: use a token or fraction threshold.

**Repeats.** After a reset it declines, leaving the request to the next capability, until the model has added a response beyond what the reset kept, also when the model asked for the compaction (`'model_requested'`); a `'manual'` compaction resets regardless. If the kept history alone is over the threshold, though, it resets after every new response. The kept user turns share one request, but their text adds to the size with every turn ([#14959](https://github.com/pydantic/pydantic-ai/issues/14959)). Set the threshold well above what `keep_messages` keeps, and add [`ToolOutputLimits`](tool-output-limits.md), which reduces a large result when the tool returns it, so one oversized tool result in the tail doesn't keep the history over the threshold. `ToolOutputLimits` leaves the work log's own results alone, and a `read_work_log` page can reach 50,000 characters, so keep the threshold above that too.

**With other capabilities.**

- Don't combine it with `SlidingWindowCompaction` or `SummarizingCompaction`, on the agent or as a tier. The notice's request holds no user turn, so `SlidingWindowCompaction` drops the notice and `SummarizingCompaction` summarizes it. `RelevanceCompaction` keeps it, since it keeps every request before the first response as it was. In `TieredCompaction`, put it last, after passes that blank content in place such as `ClearToolResults`, so it runs only when they didn't free enough.
- It orders itself ahead of [`Planning`](planning.md), so after a reset Planning records the current plan again in the same request.
- With `CompactOnRequest`, the model's request resets like any other; one made right after a reset is declined, as above.
- Used as a tier, a fallback entry or with `compact_now`, its `WorkLog` check doesn't run. The `WorkLog` must still be on the agent, or the log stays empty.
- A reset moves the cached prefix like any rewrite, so [`WarnOnCacheBusts`](warn-on-cache-busts.md) can warn on the request after it.

It holds a `WorkLog` instance and callables, so it can't be loaded from an [agent spec](../agent-spec.md): `get_serialization_name()` returns `None`. Build it in Python.

## `WarnNearLimits`: warn instead of rewrite

`WarnNearLimits` never edits history. As the run nears a configured limit, it adds an URGENT, then CRITICAL, warning to each request so the model wraps up. Each warning is a `LimitWarningPart`, a request-scoped [capability part](../capabilities/custom.md#capability-parts) in the application's voice, which the model sees as a [request-scoped system prompt](../message-history.md#request-scoped-system-prompts): it sees it only with its own request, and it stays in the message history, so earlier requests are sent unchanged and the prompt cache and earlier reasoning stay valid. Warnings older versions sent as user prompts are left out of requests when a saved history still holds them; they are recognized by part metadata, not text, so a user prompt quoting a warning is never removed.

```python
from pydantic_ai import Agent
from pydantic_ai_harness import WarnNearLimits

agent = Agent(
    '{{ google:medium }}',
    capabilities=[WarnNearLimits(max_iterations=40, max_context_tokens=100_000)],
)
```

Warnings start at `warning_threshold` (default `0.7` of the limit) and turn CRITICAL for iterations once the remaining request count drops to `critical_remaining_iterations` (default `3`). It warns on whichever of `max_iterations`, `max_context_tokens` (or `max_context_fraction`), and `max_total_tokens` are set; narrow that with `warn_on`.

To tell the model on every request how much of the run's `UsageLimits` and spend budgets is left, from the first request rather than past a threshold, use [Report Remaining Budget](report-remaining-budget.md).

## Cache tradeoff

Clearing, deduplicating, clamping, and summarizing rewrite message content, invalidating the provider's prompt cache from the edit onward, so the next request pays a cache write. `ClearToolResults`' `min_clear_tokens` skips a clear that reclaims too little to be worth it, and `min_clear_fraction` leaves a threshold's clear that reclaims too small a share of the history to the next compaction capability. For `ClampOversizedMessages` the bust is unavoidable: the alternative is a failed request.

`ResetCompaction` keeps the standing system prompt as it was, so the cached prefix stays valid through it, and rewrites what follows, which after a reset is short. Between resets the history only grows, so each request extends the previous one's prefix. Where `ClearToolResults` rewrites the prefix from the oldest result it clears on every clear, a reset rewrites it once, and the model reads back from the work log only what it still needs.

## Tracing

With core instrumentation active (the `Instrumentation` capability, `agent.instrument`, or `Agent.instrument_all()`), a strategy emits a `compact_messages` span on the run's tracer when it compacts (`ClampOversizedMessages` when it clamps a part, `PruneToolResults` when it prunes). `TieredCompaction` and `FallbackCompaction` emit one span for the whole chain, with the strategies they ran recorded on it. An attempt skipped on an automatic compaction also emits one, with `compaction.skipped`. Without instrumentation the tracer is a no-op.

The span name is always `compact_messages`, with the strategy as an attribute, to keep span cardinality low:

| Attribute | Type | Meaning |
|---|---|---|
| `gen_ai.conversation.compacted` | bool | `true` when the history was compacted, absent on a skipped attempt |
| `compaction.strategy` | str | Stable identifier of the strategy whose span it is, such as `summarizing`, `tiered` or `fallback` (see [events](#events)) |
| `compaction.handler` | str | The [handler](../capabilities/compaction.md#compaction-events) id of the strategy that compacted, also on the run result's `compactions`: `summarizing`, `sliding_window`, `clear_tool_results`, `deduplicate_file_reads`, `relevance`, `reset`, `tiered` or `in_context`. On `FallbackCompaction`'s span, whose `compaction.strategy` is `fallback`, it's the id of the strategy whose result it kept, as on its record. Absent on a skipped attempt |
| `compaction.reason` | str | Why compaction was requested: `threshold`, `manual`, `model_requested`, `context_overflow`, or another reason core or a capability gave. Absent on a skipped attempt |
| `compaction.messages_before` | int | Message count before compaction |
| `compaction.messages_after` | int | Message count after compaction |
| `compaction.tokens_before` | int | Estimated token count before compaction |
| `compaction.tokens_after` | int | Estimated token count after compaction |
| `compaction.model_requested` | bool | `PruneToolResults` only: `true`, as the model asked for the prune |
| `compaction.skipped` | str | On an attempt that left the request to the next capability: `summary_failed` when a summary or judgement failed, `no_record` when `InContextCompaction`'s reply had no summary, `not_smaller` when the result was discarded for not being smaller, `request_limit` when the model call of an automatic compaction (any reason but `'manual'` or `'context_overflow'`) would have left no request after the one it precedes, or `usage_limit` when `InContextCompaction`'s record request, counted ahead of it, was over a token limit; with `not_smaller`, the `*_after` attributes describe the discarded result. Absent otherwise |
| `error.type` | str | With `compaction.skipped='summary_failed'`, `'no_record'` or `'usage_limit'`: the exception's fully qualified class name |
| `compaction.summary_calls` | int | When the summarized history was [split into chunks](#a-history-larger-than-the-summarizers-window) to fit the summarizer's window: the number of summary requests. Absent when one request was enough |
| `compaction.target_unreached` | bool | `TieredCompaction` only: `true` when every tier ran and the history is still estimated above the target. Absent otherwise |
| `compaction.target_tokens` | int | With `compaction.target_unreached`: the resolved target |
| `compaction.estimate` | int | With `compaction.target_unreached`: the estimate the stop decision used, anchored on provider-reported usage when there is any |
| `compaction.reset.number` | int | `ResetCompaction` only: the reset's number in the conversation, this one included |

Only `gen_ai.conversation.compacted` comes from the OpenTelemetry GenAI semantic convention; the rest are harness-specific. Token counts use the strategy's `tokenizer`, else the [text estimate](#triggers). Raw message content is not recorded.

`SummarizingCompaction` runs its summarizer as a nested `Agent` named `summarizing_compaction`, so filter on `agent_name = summarizing_compaction` to track summarization usage and cost separately. It's traced under the run's own instrumentation and `include_content` setting, whether that comes from `Agent.instrument_all()`, `agent.instrument` or an `Instrumentation` capability, since its prompt is the transcript being summarized. A compaction outside an instrumented run, such as `agent.compact_history()`, traces it under `Agent.instrument_all()`.

`RelevanceCompaction` adds a `select compaction steps` span inside `compact_messages`, recording the step count and how many were judged rather than remembered (`relevance_compaction.steps`, `relevance_compaction.steps_judged`), each tier's steps and tokens (`relevance_compaction.keep.steps`, `relevance_compaction.keep.tokens`, and likewise for `reduce` and `drop`), and one `relevance_compaction.step` event per step with its position, size, both answers, whether it was remembered, and its tier. No message content is recorded. The judge's own runs are not instrumented, because their prompts carry the conversation.

## Events

Every strategy compacts from core's compaction step, as a [`compact_history`](../capabilities/compaction.md) handler, so core emits [`CompactionStartEvent`][pydantic_ai.messages.CompactionStartEvent] and [`CompactionEndEvent`][pydantic_ai.messages.CompactionEndEvent] around it, as it does for [provider-native compaction](../capabilities/compaction.md#compaction-events): one listener sees both. The start event comes before any strategy runs, with the request's `reason`: `'threshold'` from `CompactionThreshold`, `'model_requested'` with the model's `focus` from `CompactOnRequest`, `'manual'` from `compact_now` or [`agent.compact_history()`][pydantic_ai.agent.AbstractAgent.compact_history], or `'context_overflow'`. It's dispatched immediately: a capability listener ([`@on_event`][pydantic_ai.capabilities.on_event], `hooks.on.event`) or `@agent.on_event` can [`cancel()`][pydantic_ai.messages.CompactionStartEvent.cancel] it, which skips the compaction and drops the request. No strategy runs, so a cancelled attempt records no `compact_messages` span and no receipt, and `CompactionThreshold` asks again on the next request that's still over it.

The end event follows when a strategy compacted, with the [`CompactionRecord`][pydantic_ai.messages.CompactionRecord] the run result lists in [`compactions`][pydantic_ai.agent.AgentRunResult.compactions]; its `handler` is the strategy's identifier. Every strategy leaves a [`CompactionPart`][pydantic_ai.messages.CompactionPart] for the record: a summary, or a note of the messages it left out or the results it cleared. So every strategy that compacted emits the end event, the ones that only drop or clear included: `SlidingWindowCompaction`, `ClearToolResults`, `DeduplicateFileReads`, `ResetCompaction` and a `RelevanceCompaction` without a `summarizer` leave a note of what they left out, and the record locates it. On earlier releases they left no part and emitted only the start event. A strategy that declines, because there was nothing to compact, leaves the start event without an end event.

`TieredCompaction` is one handler, so its tiers emit one pair, with handler `tiered`, and cancelling the start event skips every tier. `FallbackCompaction` emits one pair too, with the handler of the strategy whose compaction it kept. `PruneToolResults` and `ClampOversizedMessages` aren't compaction handlers: they edit the history from their own hooks and emit no compaction events, only their `compact_messages` span.

The span's `compaction.strategy`, a receipt's strategy and the record's `handler` are the strategy's stable identifier, such as `summarizing` or `sliding_window`. A compaction capability of your own names itself with the `handler` of the `CompactionResult` it returns.

```python
from dataclasses import dataclass
from typing import Any

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, CompactionThreshold, on_event
from pydantic_ai.messages import CompactionStartEvent
from pydantic_ai_harness import SlidingWindowCompaction


@dataclass
class HoldCompaction(AbstractCapability[Any]):
    activity_in_progress: bool = False

    @on_event(CompactionStartEvent)
    async def hold(self, ctx: RunContext[Any], event: CompactionStartEvent) -> None:
        if self.activity_in_progress:
            event.cancel('activity state has not been saved')


agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[CompactionThreshold(fraction=0.8), SlidingWindowCompaction(keep_messages=40), HoldCompaction()],
)
```

## Compaction receipts

After compaction, the model can't see what was removed and may not notice that anything was, so it can carry on as if it still had the full history. With receipts on, a boundary-crossing strategy appends a short, deterministic note saying how much was compacted, that what survives is secondhand, and, with a handle provider attached, where the persisted run history is.

```python
from pydantic_ai_harness import SlidingWindowCompaction, SummarizingCompaction

SummarizingCompaction(keep_messages=20, receipts=True)
SlidingWindowCompaction(keep_messages=40, receipts=True)
```

The receipt text has no timestamp, so it is a pure function of the compaction; the message part keeps its ordinary request timestamp.

`SummarizingCompaction`'s receipt says the summary above is secondhand. `SlidingWindowCompaction`'s says the dropped context is gone, and is the text of the `CompactionPart` it leaves in place of the dropped messages, instead of its usual "N earlier messages were left out." note. `ClearToolResults`, `DeduplicateFileReads`, and `ClampOversizedMessages` blank in place, keep every message, and cross no boundary, so they emit none.

`SummarizingCompaction`'s and `RelevanceCompaction`'s receipt is a `CompactionReceiptPart`, a [capability part](../capabilities/custom.md#capability-parts) in the application's voice that stays with the compacted history: the model sees it where the compaction cut, as a mid-conversation system message, or as a `<system>` block on a model without one, never as the user's words, so it doesn't start a user turn. Its text is only the strategy's own wording with counts, the `by` attribution and the handle filled in. Find receipts in history by this type. Earlier versions wrote receipts as user prompts; one in a saved history is still recognized, by its metadata, never its text, and replaced at the next compaction, which already moves the cached prefix. With a [UI adapter](../ui/overview.md#trust-model-for-client-submitted-messages) in its default `manage_system_prompt='server'` mode, the dump leaves out capability parts, so history the client sends back has no receipts.

Attach a capability exposing `compaction_transcript_handle() -> str | None` (the `TranscriptHandleProvider` protocol), such as `StepPersistence`, which returns its `run_id`, and the receipt gains a `Persisted run handle: <handle>` line. The receipt is in the application's voice, so only a provider with `'operator'` authority counts, and only an identifier-shaped handle (letters, digits and `._:/-`, up to 200 characters) goes in it; any other handle, such as one with whitespace or markup, is left out of the text, and is recorded on the span event only when trace content capture is on. The check is on the handle's shape, not where it came from: an identifier-shaped handle, such as a client's thread ID used as the `run_id`, is stated as is. Each receipt is also a `compaction.receipt` event on the `compact_messages` span, with `compaction.receipt.strategy`, `compaction.receipt.messages_dropped`, `compaction.receipt.tokens_dropped`, `compaction.receipt.by`, and, when a handle was found and trace content capture is on, `compaction.receipt.handle`.

The handle points to the **persisted run**, not a pristine transcript: compaction's edits persist, so the run's latest snapshot holds the *compacted* history and does not recover what was dropped. A store keeping per-step snapshots may still hold pre-compaction steps, subject to its retention (`max_snapshots_per_run` on the shipped stores); check it before promising an agent it can read the original.

The receipt's `by` attribution uses the bridge prefix's coarse family heuristic, with [the same approximations](#anchored-incremental-summarization-and-the-cross-model-bridge).

Receipts are opt-in (`receipts=False` by default) because they add a message the model reads.

## Pinning: content that survives compaction

`pin` marks content that every shipped strategy must preserve verbatim:

```python
from pydantic_ai_harness.compaction import pin

# In a ModelRequest placed in the run's message history (by a capability or the user):
pinned = pin('Durable task state the model must never lose across compaction.')

# Content a tool or the model wrote, framed so the model doesn't read it as the user's words:
scratchpad = pin('Port 8421 is taken; use 8422.', source='model')
```

A pinned part is never summarized away or dropped; a strategy that would discard it re-injects it verbatim near the top of the surviving history. `is_pinned` recognizes `PinnedPart` as well as `UserPromptPart` pins carrying the model-invisible `TextContent.metadata` marker. A pin with the default `source='user'` returns a `UserPromptPart` in the user's voice. Pass `source='tool'` or `source='model'` for content the user didn't write: `pin` returns a `PinnedPart` (`DataCapabilityPart`) with `ToolResultSource` or `ModelSource`, which renders on the user channel as `<pinned>` data behind a note in the application's voice naming its author rather than attributing it to the user.

The strategies also keep the latest part of each key of a [capability part](../capabilities/custom.md#capability-parts) kind that declares [`compaction_survival`](../capabilities/custom.md#surviving-compaction), such as a [`Memory`](memory.md) snapshot, and `is_pinned` recognizes such parts. They pick the latest part by the same rule Pydantic AI uses to add it again after any other compaction, so the two never keep different ones. A `Memory` snapshot stored by a release before its kind declared `compaction_survival` has no such policy, and the strategies still keep the latest one of its scope.

`Planning` does not need pinning: when compaction removes or clears the plan tools' results showing the latest plan, the next request records the plan from its store. Pinning is for durable task state and scratchpads that live *in* the history.

## On-demand capabilities across compaction

Pydantic AI counts an [on-demand capability](../capabilities/on-demand.md) as loaded while its load record is in the history after the latest compaction: the model's `load_capability` exchange, or the [`CapabilityLoadDeltaPart`][pydantic_ai.messages.CapabilityLoadDeltaPart] a [load from code](../capabilities/on-demand.md#loading-from-code) leaves. Removing that record would unload the capability (its tools leave the request and its instructions stop) while the summary may still say it's loaded.

So when a compaction removes a load, whichever capability compacted, Pydantic AI records it again the way a load from code is recorded, right after the compaction's part: a `CapabilityLoadDeltaPart` naming the capability, then the [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart] revealing its tools, if any. This is a framework record of what's loaded, not a `load_capability` call the model never made. The capability stays loaded, its tools stay in the request, and Pydantic AI restates its current instructions in the system voice. Summaries leave out every load record, the model's own exchanges included: the re-recorded records, never the summary, say what is loaded. Only capabilities the run registers as on-demand are recorded. Provider compaction inside a model request is covered too, also in a history rebuilt without `run_id`, such as by a UI adapter.

`ClearToolResults`, `DeduplicateFileReads` and `ClampOversizedMessages` keep every message and its load records, so loads survive them.

## Tool search discoveries across compaction

A tool found through [tool search](../tools-advanced.md#tool-search) stays discovered while its discovery record is in the history after the latest compaction: the model's `search_tools` exchange, the provider's native search result, or a [`ToolReturn.tools`][pydantic_ai.messages.ToolReturn] reveal. When a compaction removes that record, Pydantic AI re-records the discovery as a [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart] naming the tools, where it records capability loads. This is a framework record of what the model was shown, not a search it never made, so a provider's native search result is kept the same way as a local one. The tools stay in the request and the model can call them without searching again. A tool revealed by a capability load is left to that load.

## Keeping user messages (`keep_user_messages`)

User turns carry the most signal per token. `SummarizingCompaction(keep_user_messages=True)` keeps the newest user turns from the summarized prefix verbatim, right after the summary; without it, the summary alone carries what the user asked.

```python
from pydantic_ai_harness import SummarizingCompaction

SummarizingCompaction(keep_messages=20, keep_user_messages=True)
```

In message-count mode, kept turns share the `keep_messages` tail budget, so at most that many kept user and tail messages survive together, except that one tail slot is reserved for the request being answered when kept turns would otherwise take it; retained copies don't grow each cycle. The tail messages the kept turns leave no room for are summarized with the rest of the prefix, and the kept turns are the newest user turns of everything summarized. With a positive `keep_tokens`, the original suffix takes precedence: `keep_messages` caps only the additional older user turns, which don't shrink the retained tail. With `keep_tokens=0`, kept user copies must fit a zero-token budget, and the newest tail message still survives.

Each kept turn is cut to `keep_user_messages_max_chars` (default 20k) with an explicit truncation marker, per part and shared across a multi-part prompt's text items; images, audio, and cache points pass through. A kept copy is recognized by a marker on its text items, never by request metadata, which isn't trusted as provenance, so a turn marked only there is summarized and bounded like any other. Copies kept by releases before 2.60 carry only that request-level marker, as does a copy whose text items had non-dict metadata, so the first compaction after upgrading summarizes them once more and keeps them again.

Harness-added content on the user channel, such as a background tool's result, isn't a user turn: `keep_user_messages` doesn't carry it over from the summarized prefix (including from a turn an earlier compaction kept), and it is summarized as data, not user intent. The unsummarized recent suffix is kept as is, harness content included.

Kept user turns and any receipt become adjacent `ModelRequest`s after the summary. Providers that require one request per turn, such as Bedrock Converse and Gemini, never see that: after the `before_model_request` hooks, Pydantic AI merges adjacent requests into one turn before dispatch, so `keep_user_messages` needs no provider-specific handling.

## Anchored incremental summarization and the cross-model bridge

With `incremental=True` (the default), a prior summary is not re-summarized, since summaries of summaries decay. It is fed back in a `<previous-summary>` block with an *update* instruction: keep still-true details, remove stale ones, merge in new facts, under a fixed structure. With a summary prompt that has a Requirements section, as the default one does, the user's requirements are carried over as they are, with their scope, until the user lifts or replaces one: restating a rule, not mentioning it again, or the work moving on doesn't drop it. `incremental_instruction` appends your own notes to that update instruction, leaving `summary_prompt` and `instructions` as they are. It also applies between chunks when a long history is summarized in chunks, even with `incremental=False`.

!!! note "Behavior change: `incremental=True` is the default"
    Every existing `SummarizingCompaction` user gets a different summary-call prompt from this release on: once a prior summary exists, the summarizer is asked to *update* it under `<previous-summary>` rather than regenerate one, so summaries read differently. Set `incremental=False` to keep regenerating from scratch.

`bridge_prefix=True` prepends a one-line note to the summary only when the summarizer's model family differs from the history's (from its `model_name` and the summarizer config), marking a cross-model handoff so the resuming model builds on the summary rather than assuming it did the work itself. It never fires in the common same-model case, and defaults to `False` because the note is prompt content.

The family is a coarse approximation: drop any `provider:` prefix, then take the token before the first `-` or `/`. That separates `gpt` from `claude` on ordinary ids (`openai:gpt-5.6-luna` -> `gpt`, `google:gemini-3.6-flash` -> `gemini`) but misreads some: `us.anthropic.claude-sonnet-4-5-v1:0` becomes `0`, `ollama/llama3` becomes `ollama`, and a `fallback:` model *string* reads as its last listed model rather than its first (a `FallbackModel` object is read correctly, from its first model). Bridge and receipt attribution are best-effort: a misread family can suppress a bridge note or add one between same-family models, but never changes what compaction keeps or drops.

## Out of scope

These strategies compress or drop context *inside* the window. Moving large tool outputs *out* of it, to a file the agent (or a sub-agent) can query on demand, is the job of [tool output limits](tool-output-limits.md). `SummarizingCompaction`'s summarizer reads tool returns whole unless `tool_return_max_chars` caps them, but the summary it writes is still lossy; prefer tool output limits when a payload must stay queryable in full.

## API reference

The recommended default is `TieredCompaction`; the other strategies below work standalone or as its tiers.

::: pydantic_ai_harness.compaction.TieredCompaction

::: pydantic_ai_harness.compaction.ClampOversizedMessages

::: pydantic_ai_harness.compaction.ClearToolResults

::: pydantic_ai_harness.compaction.DeduplicateFileReads

::: pydantic_ai_harness.compaction.SlidingWindowCompaction

::: pydantic_ai_harness.compaction.SummarizingCompaction

::: pydantic_ai_harness.compaction.InContextCompaction

::: pydantic_ai_harness.compaction.RelevanceCompaction

::: pydantic_ai_harness.compaction.ResetCompaction

::: pydantic_ai_harness.compaction.ResetNotice

::: pydantic_ai_harness.compaction.default_reset_notice

::: pydantic_ai_harness.compaction.CompactOnRequest

::: pydantic_ai_harness.compaction.PruneToolResults

::: pydantic_ai_harness.compaction.WarnNearLimits

::: pydantic_ai_harness.compaction.ReportContextUsage

::: pydantic_ai_harness.compaction.pin

::: pydantic_ai_harness.compaction.PinnedPart

::: pydantic_ai_harness.compaction.PinSource

::: pydantic_ai_harness.compaction.is_pinned

::: pydantic_ai_harness.compaction.reinject_pinned

::: pydantic_ai_harness.compaction.TranscriptHandleProvider
