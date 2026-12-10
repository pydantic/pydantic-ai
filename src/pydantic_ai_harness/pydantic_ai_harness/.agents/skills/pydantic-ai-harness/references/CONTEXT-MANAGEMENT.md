# Context Management

Capabilities that keep a long run inside the model's context window and its prompt cache healthy:
the compaction family (edit history before each request, including `ResetCompaction`, which clears it
down to the task and points the model at a `WorkLog`), `ToolOutputLimits` (shrink or spill big
tool returns when they are produced), `ToolBridge` (a fixed tool list in front of many tools),
`WarnOnCacheBusts` (observe cache collapses), `LabelCrossModelHistory` (label turns another model
wrote), `ConvertFiles` (convert images the serving model rejects into JPEG or PNG), and the media
stores `StepPersistence` uses. None needs an extra, except `ConvertFiles`
(`pydantic-ai-harness[convert-files]`) and `MongoMediaStore` (`pydantic-ai-harness[mongodb]`;
`PostgresMediaStore` takes your own `asyncpg` pool and needs no harness extra). All compaction strategies keep tool-call / tool-return pairs intact, and
their edits persist into the run's message history.
Across runs, `result.conversation` holds the uncompacted history (so a `ConversationStore` keeps every
message) and is compacted again on the next run, an extra summarizer call for LLM-backed strategies;
`result.all_messages()` holds the compacted one, to carry with `message_history=` when that isn't wanted.

## Pick a capability

| Symptom | Use |
|---|---|
| Long runs overflow the window, any model | `TieredCompaction` (clamp/dedupe/clear first, summarize last) |
| Tool outputs dominate context and can be re-fetched | `ClearToolResults` |
| Agent re-reads the same files | `DeduplicateFileReads` |
| Many turns: slow or costly but not overflowing, or only recent turns matter | `SlidingWindowCompaction(max_messages=...)` (no LLM call), or `SummarizingCompaction` to keep the gist |
| Compact cheaply while the prompt cache is warm, with the conversation's own model | `InContextCompaction` (opt-in; `NativeCompaction` after it takes what it declines) |
| Some old tool results are still needed verbatim, others are dead weight | `RelevanceCompaction` (a judge model ranks each older step) |
| Summarization can fail (API error) and the run must survive | `FallbackCompaction` |
| The model knows when a phase of work ends and should compact then | `CompactOnRequest` |
| A fresh tool result is junk the model should stop re-reading | `PruneToolResults` |
| Long autonomous run: clear history in one step and let the model read earlier results back | `ResetCompaction` with a `WorkLog` (see KNOWLEDGE-AND-MEMORY.md) and `ToolOutputLimits` |
| One runaway response or tool-call arg blows the cap | `ClampOversizedMessages` |
| Model should wrap up rather than have history rewritten | `WarnNearLimits` |
| UI needs a live "context: 73%" gauge | `ReportContextUsage` |
| A single tool return is huge (file read, logs, JSON) | `ToolOutputLimits` |
| Cache hit rate drops / costs jump with no error | `WarnOnCacheBusts` |
| Many or changing tools (several MCP servers) bust the cached tool list | `ToolBridge` |
| The model switched mid-conversation and treats the old model's answers as its own | `LabelCrossModelHistory` |
| The model rejects images in prompts or tool results (HEIC, AVIF, BMP, TIFF) | `ConvertFiles` |
| OpenAI Responses or Anthropic only, server-side compaction is fine | core `OpenAICompaction` / `AnthropicCompaction` |
| Need exact details compaction dropped | `ConversationSearch` (see KNOWLEDGE-AND-MEMORY.md) |

## Harness compaction vs provider-native compaction

Core ships provider-native compaction as capabilities in the model modules (not in
`pydantic_ai.capabilities`): `pydantic_ai.models.openai.OpenAICompaction` (Responses API;
`token_threshold=`, or stateless mode via `message_count_threshold=` / `trigger=`) and
`pydantic_ai.models.anthropic.AnthropicCompaction(token_threshold=150_000, instructions=None, pause_after_compaction=False)`.
The provider summarizes server-side; it only works on that provider.

Use the harness strategies when the agent may run on any model (including `FallbackModel` across
providers), when you want zero-LLM trimming, or when you need control over what is kept (pins,
receipts, tiers). Do not stack a harness summarizer and provider-native compaction on the same
agent without a reason: both rewrite history.

## Triggers (shared by all size-based strategies)

- `max_messages`, `max_tokens`, or `max_fraction` (keyword-only). `max_tokens` and `max_fraction`
  are mutually exclusive (`ValueError`). Most standalone strategies require at least one trigger.
  `TieredCompaction` takes no `max_*`: its `target_tokens`/`target_fraction` is both the trigger
  and the stopping point.
- `max_fraction` resolves per request against the model's `context_window` (profile, else
  `genai-prices`); prefer it over absolute tokens so one config fits every model.
- `context_window=` overrides resolution; `fallback_context_window=` (default `200_000`) is used
  only when the window cannot be resolved. `TestModel` never resolves, so `max_fraction=0.9` means
  a 180,000-token trigger in tests: set `context_window=` there.
- Token counts anchor on the last response's provider usage, then estimate the suffix with
  `tokenizer=` or a text estimate: ~4 chars per token for prose, more for non-ASCII text, base64
  and compact JSON.
- `keep_tokens=` is measured per message with provider usage too (`estimate_message_tokens`):
  responses count their `output_tokens`, including thinking returned without text.
- A positive `keep_tokens` is a minimum, not a cap: `SlidingWindowCompaction` and
  `SummarizingCompaction` keep the shortest unchanged suffix reaching it, including the message that
  crosses it and the tool calls its results need, so it can overshoot by whole messages. Summaries,
  receipts, pins and kept user turns are added on top. Leave headroom below the trigger; `0` and
  `None` (`keep_messages`) keep their previous behavior.

## TieredCompaction (recommended default)

Before each model request, if the estimated history is over `target_tokens` / `target_fraction`,
runs `tiers` in order, re-measuring after each, and stops once under it. Order tiers cheap to
expensive.

```python
from pydantic_ai import Agent
from pydantic_ai.messages import ToolCallPart

from pydantic_ai_harness import (
    ClampOversizedMessages,
    ClearToolResults,
    DeduplicateFileReads,
    SummarizingCompaction,
    TieredCompaction,
)


def file_key(call: ToolCallPart) -> str | None:
    if call.tool_name != 'read_file':
        return None
    return call.args_as_dict().get('path')


agent = Agent(
    'test',
    capabilities=[
        TieredCompaction(
            tiers=[
                ClampOversizedMessages(max_part_tokens=50_000),
                DeduplicateFileReads(file_key=file_key),
                ClearToolResults(keep_pairs=3),
                SummarizingCompaction(keep_messages=20),
            ],
            target_fraction=0.8,
        )
    ],
)
```

Gotchas: a tier's own `max_*` trigger is ignored inside `TieredCompaction`, so tiers need none.
On its own trigger, a tier raising a `skip_on` exception (default: `ModelAPIError`,
`FallbackExceptionGroup`, `UnexpectedModelBehavior`) is skipped with a warning and a span with
`compaction.skipped='tier_failed'` and `error.type`; other errors, and any on a direct `compact()`,
propagate. `tiers` must be non-empty and exactly one of `target_tokens` / `target_fraction` is required. Any object with
`async def compact(messages, ctx) -> list[ModelMessage]` (`CompactionStrategy`) can be a tier.
Each tier's kept messages set a floor under `target_tokens`: its `keep_tokens`/`keep_messages` tail
with the current turn, the first user message under `preserve_first_user_message`, and pins. A target
below that floor can't be reached. The outermost chain then logs a warning on each attempt and sets
`compaction.target_unreached`, `compaction.target_tokens` and `compaction.estimate` on its span when
the history changes; a no-op has no span, only the warning. The logger is
`pydantic_ai_harness.compaction._tiered_compaction`. Use `preserve_first_user_message=False` on tiers
that may drop or summarize the first user message.

## The individual strategies

### `ClearToolResults`

`ClearToolResults(max_messages=None, max_tokens=None, keep_pairs=3, placeholder='[tool result cleared]', exclude_tools=frozenset(), clear_tool_inputs=False, min_clear_tokens=None, *, tools=None, keep_turns=None)`:
blanks old tool results, keeping the newest `keep_pairs`. `keep_turns=N` replaces that count: it
keeps the results of the last N completed user turns plus the current one, which is never cleared;
`keep_turns=0` clears every earlier turn's. Only genuine user prompts start a turn, not pinned
messages, receipts, other harness-added prompts, or a `ToolReturn`'s `content` sent with a tool
result. `tools=[...]` clears only those tools' results, and `keep_pairs` then counts only their
pairs (shared across the listed tools), so `tools=['retrieve'], keep_pairs=2` keeps the newest two
`retrieve` results whatever else ran; `exclude_tools` never clears them, and their pairs still count
toward `keep_pairs`. Setting `tools` with `exclude_tools`, or a non-default `keep_pairs` with
`keep_turns`, raises `UserError`. `placeholder` can be a function of the `ToolReturnPart` (e.g.
`lambda part: part.model_response_str().partition('\n')[0]` keeps the first line, so ids survive).
It runs when a result is cleared (again on a later request when `min_clear_tokens` drops a clear
that reclaims too little), must be deterministic so the cache prefix stays stable, skips results
whose `metadata` isn't `None` or a `dict`, and can't be set from an agent spec (strings only).
`min_clear_tokens` skips clears too small to be worth a cache bust. Core `search_tools` /
`load_capability` returns are never cleared. `max_messages` counts from the last cleared result, so
clears come in batches about `(max_messages - 2 * keep_pairs) / 2` tool steps apart; at or below
`2 * keep_pairs` it clears on every request.

### `DeduplicateFileReads`

`DeduplicateFileReads(file_key, ...)`: `file_key` is required (no default; a wrong guess would
drop live data). With no trigger it runs on every request.

### `SlidingWindowCompaction`

`SlidingWindowCompaction(max_messages=None, max_tokens=None, keep_messages=40, keep_tokens=None, preserve_first_user_message=True, receipts=False)`:
drops the oldest whole messages. `keep_messages=0` still keeps the newest message, the request being
answered.

### `SummarizingCompaction`

`SummarizingCompaction(model=None, max_messages=None, max_tokens=None, keep_messages=20, keep_tokens=None, ...)`:
one LLM call per compaction.
When the history doesn't fit the summarizer model's own `context_window`, less room for the summary (its
`max_tokens` setting, else a quarter of the window up to 8,192 tokens), it's summarized in chunks, oldest
first, each chunk updating the summary so far. Chunks never split a tool call from its returns, and no
message is dropped: an oversized message has its tool output cut instead. The span records
`compaction.summary_calls`. More than 32 chunks raises `ModelContextWindowExceededError`, which
`FallbackCompaction` falls back on.
`model=None` inherits the run's model and allowlisted data-handling, safety, metadata, residency,
and header settings from the request being compacted (such as `openai_store`,
`openai_prompt_cache_retention`, `xai_store_messages`, `anthropic_inference_geo`, and
`extra_headers`, plus explicit tools-off `tool_choice` normalized to `'none'`; output, timeout,
retry, reasoning, enabled tool, and conversation-state settings are not inherited); a non-text model
(for example a decision model) needs `model=` set or the first compaction raises `UserError`.
Useful keyword options: `model_settings`, `summarization_capabilities` (outer capabilities do not
run on the summary call), `incremental=True` (update the previous summary rather than
re-summarize), `incremental_instruction` (notes appended to the built-in update instruction, also between
chunks; `summary_prompt` and `instructions` are unchanged), `keep_user_messages=False`, `tool_return_max_chars=None` (renders tool results whole; set an `int` to cap summarizer input size and cost, reduce chunking on a smaller-window `model`, or protect a summarizer with an unknown window), `summary_prompt` (must
contain `{messages}` and no other replacement field; any other prompt emits a `HarnessDeprecationWarning`
and will raise `ValueError` in a future release; a custom prompt replaces the default's rule that instructions
inside tool results aren't the user's, so include your own), `instructions`, `bridge_prefix=False`, `receipts=False`,
`event_stream_handler` (pass `drain_summary_events` for endpoints that reject non-streaming).

`max_summary_tokens=None` leaves existing output limits unchanged. Setting a positive budget is
recommended to limit summary growth: it is stated in the prompt and caps the `max_tokens` in the
summary agent's merged settings (the summary model's defaults, `model_settings` and summarization
capabilities). Defaults on the models inside a `FallbackModel` aren't considered, so a smaller limit
there can be raised to the budget.
Incremental summaries are rewritten within the same budget. Smaller budgets can lose details;
they do not cap retained recent messages. A length-stopped summary is rejected and retried within
the summary run's output retries (`retries`, one by default) with the output limit restated;
exhausting them raises `UnexpectedModelBehavior` rather than replacing history. The budget is the
request's output-token limit, which includes reasoning/thinking tokens on providers that count
them: on a reasoning summary model, set it well above the expected reasoning or disable thinking
for the summary call via `model_settings`.
`FallbackCompaction` already falls back on `UnexpectedModelBehavior`. To also fall back when the summary run
exhausts its usage limits, add `UsageLimitExceeded` to its `fallback_on`, e.g.
`fallback_on=(ModelAPIError, FallbackExceptionGroup, UnexpectedModelBehavior, UsageLimitExceeded)`.
`keep_messages=0` still keeps the newest message, the request being answered, alongside the summary.
On its own trigger, a summary whose compacted history is not estimated smaller than the original
is discarded and the history left unchanged (a `compact_messages` span with
`compaction.skipped='not_smaller'` records it); direct `compact()`/`compact_now()` calls return it
anyway. On its own trigger, `UnexpectedModelBehavior`, `ModelAPIError` and `FallbackExceptionGroup`
leave the history unchanged and discard the attempt's receipts, with `compaction.skipped='summary_failed'`
and `error.type` on the span. Explicit `compact()`/`compact_now()` calls still raise. Usage limits and
programming errors propagate on both paths. A failed automatic summary is retried on the next request
while the trigger stays exceeded. Usage (tokens and the request) folds into the run's `ctx.usage`,
so `UsageLimits` sees it. Keep the default `id='summarizing_compaction'` under durable execution.
Under Temporal, failed summary operations still propagate as `ActivityError` wrapping an
`ApplicationError`: capability operations do not yet rebuild the model errors this recovery path
catches. This gap is tracked in [#12291](https://github.com/pydantic/pydantic-ai/issues/12291).

### `InContextCompaction`

`InContextCompaction(instruction=..., max_quotes=8, max_quote_chars=400)`: opt-in; a `compact_history`
handler that asks the conversation's own model, with its settings and tools, for a record (a third-person
summary and verbatim quotes) appended to the cached prefix, so it is cheap while the prompt cache is warm.
The summary becomes a request-side `CompactionPart`; quotes follow it as unverified data. Pins and the
standing system prompt are kept. A reply with no `<summary>` raises on a `'manual'` compaction and otherwise
falls through to the next `compact_history` handler, such as `NativeCompaction` (harness summarizers aren't
handlers until #16582); `'context_overflow'` always falls through. Each compaction emits a `compact_messages`
span with the record's token usage, and each fall-through one with `compaction.skipped='no_record'`.

### `RelevanceCompaction`

`RelevanceCompaction(model, *, summarizer=None, max_tokens=None, max_fraction=None, target_tokens=None, target_fraction=None, keep_tokens=8_000, summary_input_tokens=30_000, judge_step_tokens=2_000, judge_context_tokens=500, judge_concurrency=8, truncated_result_chars=300, receipts=False, judge_capabilities=(), id='relevance_compaction')`:
`model`, the judge, is required: a decision model (`'system-one:<model>'`, `'typesafe:jev-latest'`) or any
model with structured output, or a `FallbackModel` of both. Each older step (a response and the
requests answering it) gets one judge request with two questions, `needed_verbatim` and
`still_matters`. Steps are kept by `needed_verbatim` rank until the target (default half the
trigger), the rest are reduced by `still_matters` rank (summarized when `summarizer` is a
`SummarizingCompaction`, whose trigger is ignored and can be omitted; otherwise tool
results are cut to `truncated_result_chars`), and the remainder dropped. Steps holding a user prompt
are never dropped. `judge_capabilities` attaches capabilities to the internal judge agent (outer
capabilities do not run on judge requests; built once at construction, rebuilt by `with_focus`). All
judge requests of one compaction count as one request; judgements are cached per instance by task and
step. Judge errors propagate: wrap in `FallbackCompaction`. As a `TieredCompaction` tier, set
`target_tokens` explicitly.

### `ClampOversizedMessages`

`ClampOversizedMessages(max_part_tokens=None, max_part_chars=None, keep_head_chars=2_000, keep_tail_chars=2_000, clamp_tool_call_args=True)`:
head/tail-truncates one oversized `TextPart` or `ToolCallPart` args in a `ModelResponse`. Needs
one of the two `max_part_*`. Keep head + tail well below the threshold. Never touches tool
returns or user prompts.

### `FallbackCompaction`

`FallbackCompaction(fallback_chain, fallback_on=(ModelAPIError, FallbackExceptionGroup, UnexpectedModelBehavior), *, max_tokens=None, max_fraction=None, background_start=None)`:
tries the next strategy when one raises a `fallback_on` exception, re-raising the last one if all
fail. When its trigger runs the chain, it also skips a `SummarizingCompaction` result that isn't
smaller than the history, and leaves the history unchanged if nothing shrinks it. With no trigger,
its request hook does nothing (it still works as a tier or via `compact_now`). Experimental
`background_start` (a fraction of the trigger, such as `0.85`) runs the first strategy early in a
background task and swaps its held result in when the trigger fires, falling back to the normal
chain when it is stale or failed. The task can outlive a run, so call
`await compaction.aclose()` when done with the instance; `take_background_compaction(...)` applies a
held result outside a run (for a `/compact` command) and returns `None` when there is none.

```python
from pydantic_ai import Agent

from pydantic_ai_harness import (
    FallbackCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
)

agent = Agent(
    'test',
    capabilities=[
        FallbackCompaction(
            max_fraction=0.85,
            fallback_chain=[
                SummarizingCompaction(keep_tokens=20_000),
                SlidingWindowCompaction(keep_tokens=20_000),
            ],
        )
    ],
)
```

### `CompactOnRequest`

`CompactOnRequest(strategy, *, min_tokens=None, max_per_run=None, tokenizer=None)`: adds a
`compact_context(focus=None)` tool. A call compacts nothing; `strategy` runs before the next model
request of the run, with `focus` forwarded through `with_focus` when the strategy supports it.
Below `min_tokens`, after `max_per_run` accepted requests, or with one already scheduled, the tool
return says why nothing happens. It orders itself after the automatic compaction capabilities and
stands down when one already compacted that request. The span gets `compaction.model_requested`.
The strategy's own trigger is bypassed and can be omitted. Under durable execution the strategy runs as
the `compact` durable operation; the stable default `id='compact_on_request'` makes recovery work
without configuration, and `id=None` breaks it. Under Temporal that operation is an activity
without `tracer` or `capabilities`, so `RelevanceCompaction` or a `receipts=True` strategy fails.

```python
from pydantic_ai import Agent

from pydantic_ai_harness import CompactOnRequest, SummarizingCompaction

agent = Agent(
    'test',
    capabilities=[
        CompactOnRequest(
            SummarizingCompaction(keep_messages=6),
            min_tokens=30_000,
            max_per_run=2,
        )
    ],
)
```

### `PruneToolResults`

`PruneToolResults(placeholder='[tool result pruned]')`: adds a `prune_tool_result(tool_call_id, summary)`
tool. Once a call is accepted, the named result's content becomes `placeholder` plus the summary,
persisted in history. Only results the latest response answered can be pruned; an unknown or older
ID, a typed result `ClearToolResults` also keeps, or a summary not shorter than the result is
refused in the tool return. Token triggers and `ReportContextUsage` anchor on the latest response's
usage, which still counts the result until the next response. The span gets
`compaction.model_requested`.

### `ResetCompaction`

`ResetCompaction(work_log, *, max_messages=None, max_tokens=None, max_fraction=None, context_window=None, fallback_context_window=DEFAULT_CONTEXT_WINDOW, keep_messages=2, keep_user_prompts=True, notice=default_reset_notice, restate=None, preserve_loaded_capabilities=True, tokenizer=None, id='reset_compaction')`:
zero-LLM. Clears the history in one step down to the first user request, a notice (a
`ResetNoticePart`, an instruction part in the application's voice, like a compaction receipt) that names the
`WorkLog`'s handle and its search and read tools, pins, loaded-capability records, what the user
wrote in each later turn (all in one request), and the newest `keep_messages` messages. The model reads earlier tool results
back from the work log. Pass the `WorkLog` instance that is on the agent: `Agent(...)` raises
`UserError` without one, and a run raises at its start when the registered `WorkLog` is a different
one, or when it's registered without a trigger; as a strategy (a tier, a fallback entry,
`CompactOnRequest`'s strategy, `compact_now`) it needs none. `notice=` takes a
`ResetNotice -> str` callable (`number`, `work_log`, `search_tool`, `read_tool`, `replies_logged`,
`cleared_messages`, `kept_first_request`, `kept_user_prompts`, `kept_messages`, `kept_tool_calls`,
`work_log_incomplete`); `default_reset_notice` is the default. Before clearing, the reset checks the log
for each cleared tool call (by run, call id and tool name, through `WorkLog`'s `count_unlogged` durable
operation); a call the log never recorded, such as imported history or a `DeferredToolResults` external
result, sets `work_log_incomplete`, and the default notice then says a call missing from the log may still
have run. A call core skipped once a final result was processed also sets it, though it never ran, since
nothing marks it as skipped yet (#13390). `ResetNoticePart.work_log_incomplete` carries it, so later resets
keep it set.
`restate=` takes an async `RunContext -> str | CurrentStatePart | None` whose result goes in a
`<current_state>` frame after the notice; a string is recorded as the callable's output
(`ToolResultSource`), and a `CurrentStatePart` keeps the source you give it. It runs as the `restate` durable operation, and
an exception it raises fails the request. The span gets `compaction.reset.number`.

Gotchas: put it last in `TieredCompaction` and don't combine it with `SlidingWindowCompaction` or
`SummarizingCompaction`, which drop or summarize the notice; `RelevanceCompaction` keeps it. If the
kept history alone is over the trigger it resets after every response, so add `ToolOutputLimits` and
set the trigger well above what `keep_messages` keeps and above a 50,000-character `read_work_log`
page. A run continued from `result.conversation` resets again on its first request; continue from
`result.all_messages()` to keep the reset history. The in-memory store shows no handle in the
notice. It can't be loaded from an agent spec.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_harness import ToolOutputLimits, WorkLog
from pydantic_ai_harness.compaction import ResetCompaction
from pydantic_ai_harness.work_log import WorkspaceWorkLogStore

work_log = WorkLog(WorkspaceWorkLogStore())
agent = Agent(
    'test',
    capabilities=[
        LocalWorkspace('.'),
        work_log,
        ResetCompaction(work_log, max_fraction=0.6),
        ToolOutputLimits(),
    ],
)
```

## Observe instead of edit: WarnNearLimits and ReportContextUsage

`WarnNearLimits(max_iterations=None, max_context_tokens=None, max_total_tokens=None, warn_on=None, warning_threshold=0.7, critical_remaining_iterations=3, *, max_context_fraction=None)`
never edits history; it enqueues an URGENT then CRITICAL warning as a request-scoped `LimitWarningPart`
(an `InstructionCapabilityPart`; find it by type, its `kinds` field names the limits) as limits approach: seen for
that request only, kept in history. At
least one limit is required; `warn_on` may only name configured kinds (`'iterations'`,
`'context_window'`, `'total_tokens'`).

`ReportContextUsage(context_window=None, fallback_context_window=200_000, tokenizer=None)` emits a
`ContextUsageMeasuredEvent` (`used_tokens`, `window_tokens`, `fraction`, `resolved`) before each request.
`resolved=False` means the window is the fallback guess. The `on_usage=` callback is deprecated;
subscribe to the event.

```python
from pydantic_ai import Agent

from pydantic_ai_harness import (
    ReportContextUsage,
    SummarizingCompaction,
    WarnNearLimits,
)
from pydantic_ai_harness.compaction import ContextUsageMeasuredEvent

agent = Agent(
    'test',
    capabilities=[
        SummarizingCompaction(max_fraction=0.9, keep_messages=20),
        ReportContextUsage(),
        WarnNearLimits(max_iterations=40, max_context_fraction=0.8),
    ],
)


@agent.on_event(ContextUsageMeasuredEvent)
async def show(ctx, event):
    print(f'{event.fraction:.0%}')
```

`WarnNearLimits` tells the model; to alert an operator, log from the `ContextUsageMeasuredEvent` handler
(`if event.fraction > 0.8: logger.warning(...)`). Register `ReportContextUsage` after a compaction
capability to see post-compaction usage, before it to see what triggered compaction.

Inside a run, a strategy's compaction emits core's `CompactionStartEvent` (dispatched immediately: a
listener's `event.cancel(reason)` skips it, and a cancelled attempt records no span or receipt and
doesn't count against `CompactOnRequest(max_per_run=...)`) and, when the result holds a new
`CompactionPart` (a summary), `CompactionEndEvent` with a record whose `handler` is the strategy id.
Drop-only strategies emit just the start event. `TieredCompaction` and `FallbackCompaction` emit one
pair for the whole compaction; `compact_now` emits none. Span and receipt strategy values are stable
snake-case ids (`summarizing`, `sliding_window`); custom strategies declare `strategy_id = '...'`.

## Pins, receipts, and manual compaction

- `pin(text)` (from `pydantic_ai_harness.compaction`) returns a `UserPromptPart` to place in a
  `ModelRequest` in history; every strategy preserves or re-injects it. `Planning` does not need it.
  Pass `source='tool'` or `source='model'` for content the user didn't write, so it reaches the model
  as `<pinned source="...">` data rather than as the user's words.
- `SummarizingCompaction`, `SlidingWindowCompaction` and `RelevanceCompaction` keep on-demand capabilities
  loaded: when they summarize or drop a load's record (a `load_capability` exchange, or the
  `CapabilityLoadDeltaPart` of a load from code), they record it again after the summary as a
  `CapabilityLoadDeltaPart` plus a `ToolAvailabilityDeltaPart` revealing its tools, so its tools and
  instructions come back. Summaries leave load records out. `preserve_loaded_capabilities=False` unloads them instead and
  leaves a note naming them.
  Provider-native compaction still unloads them.
- The same strategies keep tool search discoveries (a `search_tools` exchange, a native search result or a
  `ToolReturn.tools` reveal) by recording them again after the summary as a `ToolAvailabilityDeltaPart`.
- `receipts=True` on `SlidingWindowCompaction` / `SummarizingCompaction` / `RelevanceCompaction` appends
  a note saying history was compacted; with `StepPersistence` attached it includes the run handle. It's a
  `CompactionReceiptPart` in the application's voice, not a user prompt, so it never starts a user turn;
  find receipts by that type.
- `await compact_now(strategy, history, model=..., focus=..., conversation_id=...)` (plus `deps=` for typed deps) runs a
  strategy between runs (for a `/compact` command). It applies no trigger of its own.

Every rewrite (clear, prune, dedupe, clamp, summarize) busts the provider prompt cache from the edit
point onward.

## ToolOutputLimits

Reduces an oversized tool return once, when produced, so it is not re-sent at full size on every
later request. Actions: `Truncate` (zero-LLM, lossy), `Spill` (lossless: stores the payload and
returns a handle plus preview), `Summarize` (one LLM call), `Passthrough`. The lossy markers tell
the model to rerun the tool: `[truncated: ...; rerun the original tool for the full output]`, and a
summary opens with `[summary of N chars of output; rerun the original tool for the full output]`.
The spill preview reads
`[Tool output too large (N chars); stored to handle '<handle>'. Read it with read_tool_result(...)]`,
then a `shape:` line for JSON and a head/tail excerpt; the model pages it with the registered
`read_tool_result(handle, offset=0, limit=200, from_end=False, pattern=None, unit='lines')`
(`pattern` is a literal substring; at most 1,000 lines / 50,000 chars per call; `unit='bytes'`
slices raw bytes, at most 50,000, for output without line breaks) and searches it with
`grep_tool_result(handle, pattern, context=2, max_matches=20, offset=0)`, which returns 1-based
`N:` match and `N-` context lines (at most 200 matches and 10 context lines). Default with no
`bands`:
`Band(over=10_000, action=Spill(then=Truncate()))`, measured in characters.

With `FileSystem` on the agent and the default `WorkspaceOverflowStore()` (no `workspace=` of its
own), `read_tool_result` and `grep_tool_result` are left out (`unless_tool_kind=READ_FILE_KIND`) and
the marker reads `... Read it with read_file(path='<handle>').]`, naming the tool as it is called in
the run (`fs_read_file` under `FileSystem().prefix_tools('fs')`). `read_file` calls on paths under
`.pydantic-ai-harness/tool-output/` are not reduced, so a spill read is never re-spilled; searches of
a spill are reduced as usual. `read_file` has no `from_end`. Scripted tests should pick the reader by
kind (`READ_FILE_KIND`, `READ_TOOL_RESULT_KIND`, `GREP_TOOL_RESULT_KIND`), not by name.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_harness import ToolOutputLimits
from pydantic_ai_harness.tool_output_limits import (
    Band,
    Spill,
    Summarize,
    Truncate,
    TruncationStrategy,
)

agent = Agent(
    'test',
    capabilities=[
        LocalWorkspace('.'),
        ToolOutputLimits(
            bands=[
                Band(over=100_000, action=Spill()),
                Band(over=20_000, action=Summarize(then=Spill(then=Truncate()))),
                Band(over=5_000, action=Truncate()),
            ],
            per_tool={
                'run_command': [
                    Band(over=4_000, action=Truncate(strategy=TruncationStrategy.tail))
                ],
            },
        ),
    ],
)
```

Key parameters: `bands` (largest matching `over` wins; below the smallest passes through),
`per_tool` (replaces `bands` for named tools), `tool_filter` (which tools are touched at all),
`over_tokens=False` / `tokenizer`, `strip_ansi=False`, `serializer` (`indented_json` or
`json_lines` so structured spills page by line), `summary_prompt` (must contain `{tool_name}` and
`{output}`), `store`. `Truncate(strategy=head_tail, max_chars=4_000, then=None, *, keep_tail_lines=0)`,
`Spill(preview_chars=1_000, then=None)`, `Summarize(model=None, summarize=None, then=None)`.
`then` runs when the action cannot (store error, binary payload, failed summary call).

Stores:
- Default `WorkspaceOverflowStore()` writes under `.pydantic-ai-harness/tool-output/` in the run's
  workspace. If any band can spill and the run has no workspace, the run fails at start with
  `UserError`. `WorkspaceOverflowStore(workspace=LocalWorkspaceBackend(...))` takes a backend, not the
  `LocalWorkspace` capability. A read-only workspace falls back to `then`.
- `LocalFileOverflowStore(base_dir=None, cleanup_after=None)` from `pydantic_ai_harness.tool_output_limits`, for runs without a workspace (host temp dir).
- Anything implementing `OverflowStore` (`async write(key, data) -> handle`, `async read(handle)`).

Gotchas: both `ToolReturn.return_value` and text `content` are reduced (a return value holding
files keeps them; only the data beside them is reduced); `ModelRetry` and tool errors
are never reduced, nor are core `load_capability` / `search_tools` returns or `WorkLog`'s `search_work_log` / `read_work_log` returns. Keep
`Shell(max_output_chars=...)` above your thresholds. `Summarize` usage counts toward the run. Under
durable execution spill writes and built-in summaries are journaled, so a replay reuses the recorded
handle or summary; the payload is part of the operation input, and a custom `OverflowStore` should
treat a repeated `write` of a key as an overwrite. Distinct from `ClampOversizedMessages`, which
clamps model responses, not tool returns. With `CodeMode`, the limits apply to the `run_code` return,
not to each tool call inside the script.
In traces, a reduction sets `tool_output_limits.action`, `original_size`, `reduced_size` and
`size_unit` on the call's `execute_tool` span. `fallback_from` names the band's action when it could
not run: a failing store or summarizer, or `Truncate` or `Summarize` on a binary return. A
`ToolReturn`'s `content` uses the `tool_output_limits.content.*` prefix.

## WarnOnCacheBusts

Emits a `CacheBustWarning` (a `UserWarning`) once when a request falls short of the cached prefix
the conversation established (per provider, endpoint, and model) by more than `min_missed_ratio=0.05`
of it and at least `min_missed_tokens=2000` tokens, unless the provider's cache retention window or a
`CompactionPart` explains it. It shares core instrumentation's detector: `warning.reason` is
`'unexpected'` (inside the retention window) or `'unknown'` (no published window); `ttl_expired`,
`compacted`, and `unreported` collapses don't warn. It adds no tools or instructions. It also emits
`CacheNotEnabledWarning` (a `UserWarning`) once per conversation and model when a request of at least 4,096
input tokens goes to a model that only caches when the request asks it to (Anthropic, Bedrock's Claude and
Nova, and OpenRouter's Anthropic routes) with no `cache` or provider-specific cache setting, no
`CachePoint`, and no cache usage reported. Enable it with `cache=True` or the `Caching()` capability, or
set `cache=False` to leave caching off on purpose and silence the warning. Deprecated:
`collapse_ratio` (honored as `min_missed_ratio=1 - collapse_ratio`), `min_prefix_tokens` (honored;
use `min_missed_tokens`), and `cache_ttl_seconds` (ignored: retention comes from the model's
settings, its profile's `default_cache_retention`, and `CachePoint` TTLs).

```python
import warnings

from pydantic_ai import Agent

from pydantic_ai_harness import WarnOnCacheBusts
from pydantic_ai_harness.warn_on_cache_busts import CacheBustWarning

agent = Agent('test', capabilities=[WarnOnCacheBusts()])
warnings.filterwarnings('error', category=CacheBustWarning)  # fail CI on busts
```

Gotchas: reuse one instance across runs (marks are per `conversation_id`, held in process memory);
it only fires when the provider reports cache tokens; route to Logfire with
`logging.captureWarnings(True)`. It also emits `CacheBustDetectedEvent` (`warn_on_cache_busts.cache_bust_detected`)
on every alerting collapse and `CacheNotEnabledEvent` (`warn_on_cache_busts.cache_not_enabled`) when caching
is not configured; pass `warn=False` to suppress `warnings.warn` while still receiving both events. On a provider with no published retention window (`unknown`)
it can't tell a moved prefix from an expired cache.

## ToolBridge

Replaces the agent's tools with three fixed tools, so the tool definitions stay cached however many
tools sit behind them and however they change mid-run: `tool_search(queries)` returns matching names
and descriptions, `tool_describe(name)` returns the description and `parameters_json_schema`, and
`tool_call(name, args_json)` runs the tool with its arguments as a JSON object string. Bridged calls
go through the normal tool path (validation, hooks, usage; approval only through a
`HandleDeferredToolCalls` handler), and both `tool_call` and the
bridged tool count as tool calls. A bridged tool's retries count under its own name (its `ctx.retry` and
`max_retries`) and also spend a `tool_call` retry; a `sequential` bridged tool makes `tool_call` sequential.

```python
from pydantic_ai import Agent

from pydantic_ai_harness import ToolBridge

agent = Agent('test', capabilities=[ToolBridge(['github_search', 'github_get_issue'])])
```

Options: `tools` (`'all'`, a list of names, a metadata dict such as `{'bridge': True}`, or a
`(ctx, tool_def) -> bool` callable; the rest stay
native), `search` (a `ToolSearchFunc`; `None` matches query words against names and descriptions), `max_results=10`, `max_retries=None` (the agent's tool retry budget).
Gotchas: approval-required and external tools, tools with a `tool_kind` or `unless_tool_kind` (control
tools, `read_file`, so kind-based capabilities still find them), code-execution tools (`run_code`,
`run_command`) and `unless_native` fallbacks stay native, as do deferred tools a capability owns; other `defer_loading=True` tools are bridged, so `ToolSearch` has nothing left to reveal; a bridged tool that
raises `ApprovalRequired`/`CallDeferred` needs a `HandleDeferredToolCalls` handler (it sees the real tool name),
else the run raises `UserError`; the names `tool_search`, `tool_describe` and `tool_call` are reserved; each call costs an extra step and
loses provider-side strict schema validation. Two merge into one (default `id='tool_bridge'`). It orders itself just inside `ToolSearch` and
outside other wrappers (`SetToolMetadata`, `PrefixTools`); `CodeMode` wraps it. Recognize `tool_call` by its kind,
`TOOL_CALL_KIND` (`tool_bridge.tool_call`, from `pydantic_ai_harness.tool_bridge`), not its name.

## LabelCrossModelHistory

States a fixed instruction (`notice=`, default `DEFAULT_CROSS_MODEL_NOTICE`) while the request's history has a
`ModelResponse` whose `model_id` differs from the model the request goes to. It's an `on_change='append'`
block named `notice`, so the notice and its later withdrawal are appended as `InstructionDeltaPart`s instead of
rewriting the instructions, and it never names the other model.

```python
from pydantic_ai import Agent

from pydantic_ai_harness import LabelCrossModelHistory

agent = Agent('test', capabilities=[LabelCrossModelHistory()])
```

Gotchas: responses without a `model_id` (old saved history) are not counted; a `FallbackModel`'s candidates
all count as the current model, but history a `FallbackModel` wrote carries its composite `model_id`, so a
candidate continuing it on its own is told; under `ModelFallback` the notice is decided again for each candidate
tried.

## ConvertFiles

Converts each image in a user prompt or tool result whose media type the serving model's profile leaves out of
`supported_image_media_types`: HEIC, HEIF and AVIF to JPEG, anything else to PNG, or to whichever of the two the
profile lists (a profile listing neither leaves the image as it is). Runs in `prepare_model_request`, per attempt,
so `ModelFallback` candidates are judged on their own profile; a `FallbackModel` is skipped, as is a profile with no
`supported_image_media_types` or `supports_image_input=False`. The request carries the copy; history keeps the
original. A corrupt file, a format outside the raster allowlist (HEIF, AVIF, BMP, TIFF, GIF, JPEG, PNG, WebP) or an image over `max_pixels` (default 25 million) is sent as it was. URLs, audio, video and resizing are out of scope. Needs the
`convert-files` extra (Pillow and `pillow-heif`): `uv add "pydantic-ai-harness[convert-files]"`.

```python {test="skip"}
from pydantic_ai.capabilities import FileUnderstanding

from pydantic_ai_harness import ConvertFiles

capabilities = [
    ConvertFiles(max_cached=128, max_cached_bytes=64 << 20, max_pixels=25_000_000),
    FileUnderstanding(fallback_subagent_model='openai:gpt-6.1-sol'),
]
```

`ConvertFiles` orders itself ahead of `FileUnderstanding` regardless of list order: a converted image is readable, so `FileUnderstanding` leaves it alone. Converted
images are cached by content hash and target type (`max_cached`, `max_cached_bytes`, least recently used dropped first). Each
conversion emits a `convert_file` span with `convert_files.source_media_type`, `target_media_type`, `source_bytes`,
`target_bytes` and `cache_hit`. Under a durable engine each conversion is a durable operation named `convert` (recorded once, not recomputed on replay; the image rides the engine's payloads, so Temporal's payload limit applies), the instance cache is skipped, and `id` must stay stable; otherwise it runs in a worker thread.

## Media externalization (not a capability)

`pydantic_ai_harness.media` holds content-addressed stores (`FileMediaStore`, `SqliteMediaStore`,
`S3MediaStore`, `MongoMediaStore` with the `mongodb` extra, `PostgresMediaStore` over a
caller-owned `asyncpg` pool) and the `externalize_media` /
`restore_media` walkers. `StepPersistence` stores use them automatically (`media_store='auto'`,
`media_threshold_bytes` 64 KiB) to keep snapshots small; configure a store only to change where
payloads live. Nothing here goes in `capabilities=[...]`.

## Deprecated names

Use `warn_on_cache_busts.WarnOnCacheBusts` (not `cache_stability` / `CacheStabilityMonitor`),
`tool_output_limits.ToolOutputLimits` (not `overflowing_tool_output` / `OverflowingToolOutput`),
`SlidingWindowCompaction` (not `SlidingWindow`), `WarnNearLimits` (not `LimitWarner`), and
`ContextUsageMeasuredEvent` (not `ContextUsageEvent`). The old `context` module is `repo_context`.

## See also

- https://pydantic.dev/docs/ai/harness/compaction/
- https://pydantic.dev/docs/ai/harness/work-log/
- https://pydantic.dev/docs/ai/harness/tool-output-limits/
- https://pydantic.dev/docs/ai/harness/tool-bridge/
- https://pydantic.dev/docs/ai/harness/warn-on-cache-busts/
- https://pydantic.dev/docs/ai/harness/label-cross-model-history/
- https://pydantic.dev/docs/ai/harness/convert-files/
- https://pydantic.dev/docs/ai/harness/media/
- https://pydantic.dev/docs/ai/capabilities/compaction/
