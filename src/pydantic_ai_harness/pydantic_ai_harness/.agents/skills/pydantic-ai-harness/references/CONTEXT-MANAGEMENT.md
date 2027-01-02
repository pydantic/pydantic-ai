# Context Management

Capabilities that keep a long run inside the model's context window and its prompt cache healthy:
the compaction family (edit history before each request, including `ResetCompaction`, which clears it
down to the task and points the model at a `WorkLog`), `ToolOutputLimits` (shrink or spill big
tool returns when they are produced), `ToolBridge` (a fixed tool list in front of many tools),
`WarnOnCacheBusts` (observe cache collapses), `LabelCrossModelHistory` (label turns another model
wrote), `ConvertFiles` (convert images the serving model rejects into JPEG or PNG), and the media
stores `StepPersistence` uses. None needs an extra, except `ConvertFiles`
(`pydantic-ai-harness[convert-files]`) and `MongoMediaStore` (`pydantic-ai-harness[mongodb]`;
`PostgresMediaStore` takes your own `asyncpg` pool and needs no harness extra). Compaction strategies decide how
to compact, not when: each is a core `compact_history` handler, and core decides when (see
[When compaction runs](#when-compaction-runs)). All keep tool-call / tool-return pairs intact, and their edits
persist into the run's message history.
Across runs, `result.conversation` holds the uncompacted history (so a `ConversationStore` keeps every
message) and is compacted again on the next run, an extra summarizer call for LLM-backed strategies;
`result.all_messages()` holds the compacted one, to carry with `message_history=` when that isn't wanted.

## Pick a capability

| Symptom | Use |
|---|---|
| Compact as the conversation grows | core `CompactionThreshold(fraction=...)` next to a strategy below |
| Long runs overflow the window, any model | `TieredCompaction` (clamp/dedupe/clear first, summarize last) |
| Tool outputs dominate context and can be re-fetched | `ClearToolResults` |
| Agent re-reads the same files | `DeduplicateFileReads` |
| Many turns: slow or costly but not overflowing, or only recent turns matter | `SlidingWindowCompaction` (no LLM call), or `SummarizingCompaction` to keep the gist |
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

## When compaction runs

Core asks the agent's `compact_history` handlers, in capability order (the first to return a
`CompactionResult` wins; one returning `None` leaves it to the next, and with none the request goes
out uncompacted), when one of these asks, each with a `reason`:

- `CompactionThreshold(fraction=... | tokens=..., context_window=None)` from `pydantic_ai.capabilities`
  estimates the request past its threshold: `'threshold'`. `fraction` resolves against the serving
  model's window, so one config fits every model. On a model with no known window (`TestModel`, a
  `FunctionModel`) it warns once and never compacts, unless `context_window=` or `tokens=` is set.
- `InContextCompaction(model_settings=ModelSettings())` requests `'threshold'` automatically unless
  a `CompactionThreshold` applies to it. Omitting `model_settings` leaves triggering to other capabilities
  or the caller.
- `compact=True` (or `{'reason': ..., 'focus': ...}`) on a run, or `agent.compact_history(messages)`:
  `'manual'`.
- A capability or tool calls `ctx.request_compaction(reason=..., focus=...)`; `CompactOnRequest`'s tool
  uses `'model_requested'`.
- The model rejects a request as over its window: `'context_overflow'` (compacted and retried once).

`capability=` on `CompactionThreshold` or `ctx.request_compaction()` scopes the request to one capability
(the same object the agent was given; a wrapper of it serves too, a strategy held only inside a
`FallbackCompaction`/`TieredCompaction` doesn't count, so name the chain): only it compacts, and with
`fallback=True` the others after it. A scoped `CompactionThreshold` has no default `id`, so it sits
next to an unscoped one. Only `Coder`'s own `ClearToolResults` serves its 70% threshold. A summarizer
next to `Coder` keeps its own threshold even when `ClearToolResults` declines.

The strategies' old trigger fields (`max_messages`, `max_tokens`, `max_fraction`, `context_window`,
`fallback_context_window`) raise a `TypeError` pointing at `CompactionThreshold`; only the sizing
fields named under `TieredCompaction`, `RelevanceCompaction` and `FallbackCompaction` remain.
Migrate `ClearToolResults(max_fraction=0.7)` to `clear = ClearToolResults()` with
`CompactionThreshold(fraction=0.7, capability=clear)`, so only it compacts there, as before.
There is no message-count trigger: replace `max_messages=60` with a `tokens=` or `fraction=` threshold.

- Handler ids, on `CompactionResult.handler` and each `result.compactions[i].handler`:
  `summarizing`, `sliding_window`, `clear_tool_results`, `deduplicate_file_reads`, `relevance`,
  `reset`, `tiered`; `FallbackCompaction` reports the inner strategy's.
- A focus (from `compact=`, `ctx.request_compaction(focus=)`, `CompactOnRequest` or `compact_now`)
  is given particular weight by `SummarizingCompaction` and `RelevanceCompaction`'s judge; the others
  ignore it.
- Summary and judge requests count in `usage.requests` and `request_limit`; their tokens and cost are
  the result's `usage`, which core adds to the run's.
- Token counts anchor on the last response's provider usage, then estimate the suffix with
  `tokenizer=` or a text estimate: ~4 chars per token for prose, more for non-ASCII text, base64
  and compact JSON.
- `keep_tokens=` is measured per message with provider usage too (`estimate_message_tokens`):
  responses count their `output_tokens`, including thinking returned without text.
- A positive `keep_tokens` is a minimum, not a cap: `SlidingWindowCompaction` and
  `SummarizingCompaction` keep the shortest unchanged suffix reaching it, including the message that
  crosses it and the tool calls its results need, so it can overshoot by whole messages. Summaries,
  receipts, pins and kept user turns are added on top. Leave headroom below the threshold; `0` and
  `None` (`keep_messages`) keep their previous behavior.

## Tracing

Each compaction a strategy makes emits a `compact_messages` span with `compaction.strategy` (class name),
`compaction.handler`, `compaction.reason`, `compaction.messages_before`/`_after`,
`compaction.tokens_before`/`_after`, and an event per receipt. An attempt a strategy declines gets a span
with `compaction.skipped` (`summary_failed`, `not_smaller`, `request_limit`) and, for a failure,
`error.type`. `compaction.reason` replaces the removed `compaction.model_requested` (which only
`PruneToolResults` still sets).

## TieredCompaction (recommended default)

`TieredCompaction(tiers, *, target_tokens=None, target_fraction=None, context_window=None, fallback_context_window=200_000, tokenizer=None)`:
when compaction is requested, runs the tiers' `compact_history` in order, re-measuring after each,
and stops once under the target. The target sizes the compaction and triggers nothing: pair it with
`CompactionThreshold`. A `'manual'` or `'model_requested'` compaction runs at least one tier even
when the history fits. Order tiers cheap to expensive.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold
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
    path = call.args_as_dict().get('path')
    return path if isinstance(path, str) else None


agent = Agent(
    'test',
    capabilities=[
        CompactionThreshold(fraction=0.8),
        TieredCompaction(
            tiers=[
                ClampOversizedMessages(max_part_tokens=50_000),
                DeduplicateFileReads(file_key=file_key),
                ClearToolResults(keep_pairs=3),
                SummarizingCompaction(keep_messages=20),
            ],
            target_fraction=0.5,
        ),
    ],
)
```

Gotchas: `tiers` must be non-empty and exactly one of `target_tokens` / `target_fraction` is required.
A tier that declines (returns `None`) passes to the next; there is no `skip_on`: a tier's failure is
its own to handle (a summarizer skips itself on an automatic compaction), and anything a tier raises
propagates. Any capability with a `compact_history` hook can be a tier. The result's usage is the
tiers' summed and its metadata lists the handlers that ran under `'tiers'`.
Each tier's kept messages set a floor under the target: its `keep_tokens`/`keep_messages` tail with
the current turn, `SlidingWindowCompaction`'s first user message, and pins. A target below that floor
can't be reached: the outermost chain then logs a warning and sets `compaction.target_unreached`,
`compaction.target_tokens` and `compaction.estimate` on its span. The logger is
`pydantic_ai_harness.compaction._tiered_compaction`.

## The individual strategies

### `ClearToolResults`

`ClearToolResults(*, keep_pairs=3, placeholder='[tool result cleared]', exclude_tools=frozenset(), clear_tool_inputs=False, min_clear_tokens=None, min_clear_fraction=None, tokenizer=None, tools=None, keep_turns=None)`:
blanks old tool results, keeping the newest `keep_pairs`, and writes a `CompactionPart` note: "N earlier
tool results were cleared to save context. Call the tool again if you need its result." It returns `None`
when nothing is cleared or the clear is under `min_clear_tokens` or `min_clear_fraction`, and never clears the request being answered. `keep_turns=N` replaces that count: it
keeps the results of the last N completed user turns plus the current one, which is never cleared;
`keep_turns=0` clears every earlier turn's. Only genuine user prompts start a turn, not pinned
messages, receipts, other harness-added prompts, or a `ToolReturn`'s `content` sent with a tool
result. `tools=[...]` clears only those tools' results, and `keep_pairs` then counts only their
pairs (shared across the listed tools), so `tools=['retrieve'], keep_pairs=2` keeps the newest two
`retrieve` results whatever else ran; `exclude_tools` never clears them, and their pairs still count
toward `keep_pairs`. Setting `tools` with `exclude_tools`, or a non-default `keep_pairs` with
`keep_turns`, raises `UserError`. `placeholder` can be a function of the `ToolReturnPart` (e.g.
`lambda part: part.model_response_str().partition('\n')[0]` keeps the first line, so ids survive).
It runs when a result is cleared (again on a later request when `min_clear_tokens` or
`min_clear_fraction` drops a clear that reclaims too little), must be deterministic so the cache prefix stays stable, skips results
whose `metadata` isn't `None` or a `dict`, and can't be set from an agent spec (strings only).
`min_clear_tokens` skips clears too small to be worth a cache bust. `min_clear_fraction=0.25` (which `Coder`
sets) applies to every `'threshold'` request. If clearing would reclaim less than a quarter of the
history's estimated tokens, `ClearToolResults` returns `None`. Another capability can then compact if
it's in scope. At `Coder`'s own threshold alone, clearing waits until enough old results accumulate.
Requests with other reasons ignore the fraction. Past
90% of the model's known context window (as `CompactionThreshold` measures it) the fraction never applies
and it clears whatever it can, so the history stays bounded; with a default `CompactionThreshold()` at
85%, a small clear hands over between 85% and 90%. With an unknown window the ceiling is 90% of 200,000 tokens. Core `search_tools` /
`load_capability` returns are never cleared.

### `DeduplicateFileReads`

`DeduplicateFileReads(*, file_key, placeholder='[superseded file read]', tokenizer=None)`: `file_key` is
required (no default; a wrong guess would drop live data). It runs whenever compaction is requested.

### `SlidingWindowCompaction`

`SlidingWindowCompaction(*, keep_messages=40, keep_tokens=None, tokenizer=None, preserve_first_user_message=True, receipts=False)`:
drops the oldest whole messages and writes a `CompactionPart` note, "N earlier messages (~T tokens) were
left out.", sent in the same conversation-summary frame as a summary; with `receipts=True` the note is
the receipt text. `preserve_first_user_message` keeps the first user turn after the note.
`keep_messages=0` still keeps the newest message, the request being answered.

### `SummarizingCompaction`

`SummarizingCompaction(model=None, *, keep_messages=20, keep_tokens=None, ...)`:
one LLM call per compaction. The summary is a `CompactionPart` in its own request right after the standing
system prompt (the compaction boundary for every model), and the kept tail follows it. The summary prompt
asks it to carry the user's original request and standing constraints, so `preserve_first_user_message`
is gone (passing it raises `TypeError`); `keep_user_messages=True` also keeps the newest user turns, after
the summary. A focus is appended to the prompt as "Give particular weight to: ..." (`with_focus()` is gone).
A history whose opening request holds summaries an older release stored as `SystemPromptPart`s keeps
them in the standing prompt (a reset drops them); the new summary is written fresh beside them.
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
retry, reasoning, enabled tool, and conversation-state settings are not inherited, and the
model's own provider-side continuation and provider-native tools are turned off); a non-text model
(for example a decision model) needs `model=` set or the first compaction raises `UserError`.
Useful keyword options: `model_settings`, `summarization_capabilities` (outer capabilities do not
run on the summary call), `retries=1`, `incremental=True` (update the previous summary rather than
re-summarize, carrying the user's requirements over, when the summary prompt has a Requirements section,
until they lift or replace one), `incremental_instruction` (notes appended to the built-in update instruction, also between
chunks; `summary_prompt` and `instructions` are unchanged), `keep_user_messages=False`, `tool_return_max_chars=None` (renders tool results whole; set an `int` to cap summarizer input size and cost, reduce chunking on a smaller-window `model`, or protect a summarizer with an unknown window), `summary_prompt` (must
contain `{messages}` and no other replacement field, or it raises `ValueError`; a custom prompt replaces the default's rule that instructions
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
Failure depends on the reason. A `'manual'` compaction (`compact=`, `compact_history()`, `compact_now()`)
raises a failed summary (`UnexpectedModelBehavior`, `ModelAPIError`, `FallbackExceptionGroup`) and
applies a summary that isn't smaller. Any other reason, `'model_requested'` included, returns `None`, leaving the request to the next
handler (or uncompacted), with `compaction.skipped='summary_failed'` (plus `error.type`) or
`'not_smaller'` on a `compact_messages` span. Usage limits and programming errors always propagate.
On an automatic compaction (any reason but `'manual'` or `'context_overflow'`) it also declines (`compaction.skipped='request_limit'`) when its summary
request plus the request it precedes would leave no request after it under `request_limit`: running out
of room means wrapping up, not summarizing. Keep the default `id='summarizing_compaction'` under durable
execution.
Under Temporal, failed summary operations still propagate as `ActivityError` wrapping an
`ApplicationError`: capability operations do not yet rebuild the model errors this recovery path
catches. This gap is tracked in [#12291](https://github.com/pydantic/pydantic-ai/issues/12291).

### `InContextCompaction`

`InContextCompaction(instruction=..., max_quotes=8, max_quote_chars=400)`: opt-in; a `compact_history`
handler that asks the conversation's own model, with its settings and tools, for a record (a third-person
summary and verbatim quotes) appended to the cached prefix, so it is cheap while the prompt cache is warm.
The summary becomes a request-side `CompactionPart`; quotes follow it as unverified data. Only the standing
system prompt goes ahead of it; pins and the turn being answered follow it. A failed record request or a reply
with no `<summary>` raises on a `'manual'` compaction and otherwise falls through to the next `compact_history`
handler, such as a `SummarizingCompaction` or `NativeCompaction` after it; so does a result that isn't smaller
(applied on `'manual'`). `'context_overflow'` and a turn holding a provider's compaction always fall through.
The record request counts in `usage.requests` and `request_limit`; on any reason but `'manual'`/`'context_overflow'` it
declines (`compaction.skipped='request_limit'`) when it would leave no request after the one it precedes.
Each compaction emits a `compact_messages` span with the record's token usage, and each fall-through one with
`compaction.skipped` (`'no_record'`, `'summary_failed'`, `'not_smaller'` or `'request_limit'`).

Passing `model_settings` gives the record its own `max_tokens` (default 12,000). The automatic trigger
uses the smaller of 85% of the serving window and the window minus that cap and the estimated record
instruction. An explicit threshold for the agent or this strategy wins. Use an explicit token threshold
when the window is unknown, or lower the cap if the reservation would fill the window.

For a temporary preview, pass `event_stream_handler=` on `InContextCompaction`. It receives the
conversation's run context and raw record events separately from the answer. Render text starts and
deltas as plain text, including split tags and quotes. Clear the preview in `finally`, even on
cancellation. A rejected record may have no end event. Use the committed `CompactionPart` for history.
Without a handler the request stays non-streaming. Independently, `model_settings=` overrides the
serving attempt for the record only. With `ModelSettings(tool_choice='none')` and only function tools,
the direct request keeps the serving declarations and choice where possible. It ignores calls and
validates any accompanying summary. With native tools it sends `'none'` to the adapter, which
can affect cache reuse. Only the provider can prevent execution of hosted tools.
For durable streaming, attach the strategy at agent construction with a stable `id` (the default works).

### `RelevanceCompaction`

`RelevanceCompaction(model, *, summarizer=None, target_tokens=None, target_fraction=None, context_window=None, fallback_context_window=200_000, keep_tokens=8_000, summary_input_tokens=30_000, judge_step_tokens=2_000, judge_context_tokens=500, judge_concurrency=8, truncated_result_chars=300, receipts=False, tokenizer=None, judge_capabilities=(), id='relevance_compaction')`:
`model`, the judge, is required: a decision model (`'system-one:<model>'`, `'typesafe:jev-latest'`) or any
model with structured output, or a `FallbackModel` of both. Each older step (a response and the
requests answering it) gets one judge request with two questions, `needed_verbatim` and
`still_matters`. Steps are kept by `needed_verbatim` rank until the target (a size, not a trigger;
default half the window), the rest are reduced by `still_matters` rank (summarized when `summarizer` is a
`SummarizingCompaction`, of which only the summary settings are used; otherwise tool
results are cut to `truncated_result_chars`), and the remainder dropped. Steps holding a user prompt
are never dropped. `judge_capabilities` attaches capabilities to the internal judge agent (outer
capabilities do not run on judge requests; built once at construction). All
judge requests of one compaction count as one request, plus each further
request a judge makes (a retry, say); judgements are cached per instance by task and
step. Failures, `not_smaller` and the `request_limit` decline work as on `SummarizingCompaction`: only a
`'manual'` compaction raises a judge error; wrap in `FallbackCompaction` to fall back there.

### `ClampOversizedMessages`

`ClampOversizedMessages(*, max_part_tokens=None, max_part_chars=None, keep_head_chars=2_000, keep_tail_chars=2_000, clamp_tool_call_args=True, tokenizer=None)`:
head/tail-truncates one oversized `TextPart` or `ToolCallPart` args in a `ModelResponse`. Needs
one of the two `max_part_*`. Keep head + tail well below the threshold. Never touches tool
returns or user prompts. It edits in `process_history`, so what it returns is sent and kept, and it runs
before every `before_model_request`: a request-only injector such as `SystemReminders` is never clamped
into the history, whatever order the two are in.

### `FallbackCompaction`

`FallbackCompaction(fallback_chain, fallback_on=(ModelAPIError, FallbackExceptionGroup, UnexpectedModelBehavior), *, tokenizer=None)`:
when compaction is requested, asks each strategy in turn: the first result wins, one returning `None`
leaves it to the next, and one raising a `fallback_on` exception falls back; the last one is re-raised
if all fail. It reports the winning strategy's handler id. `max_tokens`/`max_fraction`/`context_window`/
`fallback_context_window` and `background_start` raise `TypeError`.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold

from pydantic_ai_harness import (
    FallbackCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
)

agent = Agent(
    'test',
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

### `CompactOnRequest`

`CompactOnRequest(*, min_tokens=None, max_per_run=None, tokenizer=None, id='compact_on_request')`: trigger only.
Adds a `compact_context(focus=None)` tool whose accepted call runs
`ctx.request_compaction(reason='model_requested', focus=focus)`, so the agent's own compaction
handlers compact before the run's next model request (the span's `compaction.reason`). It compacts
nothing itself: register a strategy next to it. `strategy=` and its durable `compact` operation were
removed (passing a strategy raises `TypeError`). The tool answers that compaction is scheduled even when no
capability can compact; core then drops the request with a `UserWarning`. Under durable execution the compaction is the run's
own durable compaction step. Below `min_tokens`, or once `max_per_run` of its requests compacted the
history (one still pending counts; a cancelled, dropped or declined one doesn't), the tool return says
why nothing happens. A request made while another is pending
merges into it, keeping the model's reason and focus.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold

from pydantic_ai_harness import CompactOnRequest, SummarizingCompaction

agent = Agent(
    'test',
    capabilities=[
        CompactionThreshold(fraction=0.8),
        SummarizingCompaction(keep_messages=6),
        CompactOnRequest(min_tokens=30_000, max_per_run=2),
    ],
)
```

### `PruneToolResults`

`PruneToolResults(placeholder='[tool result pruned]')`: adds a `prune_tool_result(tool_call_id, summary)`
tool. Once a call is accepted, the named result's content becomes `placeholder` plus the summary,
persisted in history. Only results the latest response answered can be pruned; an unknown or older
ID, a typed result `ClearToolResults` also keeps, or a summary not shorter than the result is
refused in the tool return. `CompactionThreshold` and `ReportContextUsage` anchor on the latest response's
usage, which still counts the result until the next response. The span gets
`compaction.model_requested`.

### `ResetCompaction`

`ResetCompaction(work_log, *, keep_messages=2, keep_user_prompts=True, notice=default_reset_notice, restate=None, tokenizer=None, id='reset_compaction')`:
zero-LLM. Clears the history in one step down to the first user request, a notice (a
`ResetNoticePart`, an instruction part in the application's voice, like a compaction receipt) that names the
`WorkLog`'s handle and its search and read tools, pins, loaded-capability records, what the user
wrote in each later turn (all in one request), and the newest `keep_messages` messages. The model reads earlier tool results
back from the work log. Its `max_messages` trigger was removed: pair it with `CompactionThreshold`. Except on a
`'manual'` compaction (`'model_requested'` included), it declines (returns `None`) until the model has added a response since the last
reset, so it never resets twice in a row. Pass the `WorkLog` instance that is on the agent: registered on the agent, a run raises
`UserError` at its start when the agent registers a different one (or none) under that `WorkLog`'s id.
`notice=` takes a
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
`<pyai:data kind="reset_compaction.state">` frame after the notice; a string is recorded as the callable's output
(`ToolResultSource`), and a `CurrentStatePart` keeps the source you give it. It runs as the `restate` durable operation, and
an exception it raises fails the request. The span gets `compaction.reset.number`.

Gotchas: put it last in `TieredCompaction` and don't combine it with `SlidingWindowCompaction` or
`SummarizingCompaction`, which drop or summarize the notice; `RelevanceCompaction` keeps it. If the
kept history alone is over the threshold it resets after every response, so add `ToolOutputLimits` and
set the threshold well above what `keep_messages` keeps and above a 50,000-character `read_work_log`
page. A run continued from `result.conversation` resets again on its first request; continue from
`result.all_messages()` to keep the reset history. The in-memory store shows no handle in the
notice. It can't be loaded from an agent spec.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold, LocalWorkspace

from pydantic_ai_harness import ToolOutputLimits, WorkLog
from pydantic_ai_harness.compaction import ResetCompaction
from pydantic_ai_harness.work_log import WorkspaceWorkLogStore

work_log = WorkLog(WorkspaceWorkLogStore())
agent = Agent(
    'test',
    capabilities=[
        LocalWorkspace('.'),
        work_log,
        CompactionThreshold(fraction=0.6),
        ResetCompaction(work_log),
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

`ReportContextUsage(context_window=None, fallback_context_window=200_000, tokenizer=None, measure_after_compaction=False)` emits a
`ContextUsageMeasuredEvent` (`used_tokens`, `window_tokens`, `fraction`, `resolved`) before each request.
`resolved=False` means the window is the fallback guess.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold

from pydantic_ai_harness import (
    ReportContextUsage,
    SummarizingCompaction,
    WarnNearLimits,
)
from pydantic_ai_harness.compaction import ContextUsageMeasuredEvent

agent = Agent(
    'test',
    capabilities=[
        CompactionThreshold(fraction=0.9),
        SummarizingCompaction(keep_messages=20),
        ReportContextUsage(),
        WarnNearLimits(max_iterations=40, max_context_fraction=0.8),
    ],
)


@agent.on_event(ContextUsageMeasuredEvent)
async def show(ctx, event):
    print(f'{event.fraction:.0%}')
```

`WarnNearLimits` tells the model; to alert an operator, log from the `ContextUsageMeasuredEvent` handler
(`if event.fraction > 0.8: logger.warning(...)`). The reading before a request is taken before it's
compacted, so it shows what triggered a compaction; `measure_after_compaction=True` adds a reading of the
compacted history, through a `CompactionEndEvent` listener that makes the run stream every request.

Every strategy compacts from core's compaction step, so core emits `CompactionStartEvent` (dispatched
immediately: a listener's `event.cancel(reason)` skips the compaction and drops the request, with no
span or receipt) and, once a strategy compacted, `CompactionEndEvent` with the record also on
`result.compactions`, whose `handler` is the strategy id. Every strategy leaves a `CompactionPart` (a
summary or a note of what it left out), so each compaction has a pair; one that declines leaves only
the start event. `TieredCompaction` emits one pair (`tiered`); `FallbackCompaction` one pair with the
handler of the strategy it kept. `PruneToolResults` and `ClampOversizedMessages` emit no compaction
events. Span and receipt strategy values are stable snake-case ids (`summarizing`, `sliding_window`).

## Pins, receipts, and manual compaction

- `pin(text)` (from `pydantic_ai_harness.compaction`) returns a `UserPromptPart` to place in a
  `ModelRequest` in history; every strategy preserves or re-injects it. `Planning` does not need it.
  Pass `source='tool'` or `source='model'` for content the user didn't write: `pin()` then returns a
  `PinnedPart` (a data capability part with a `ToolResultSource` or `ModelSource`) that reaches the model
  as `<pinned>` data behind a note, in the application's voice, naming who wrote it, rather than as the
  user's words. Use `is_pinned(part)` to find pins of any kind: a search for `UserPromptPart` alone misses
  these. `is_pinned` also recognizes any capability part whose kind declares `compaction_survival`
  (such as the deprecated `MemorySnapshotPart` earlier releases of `Memory` recorded): the harness strategies
  keep the latest part of each key, chosen by core's rule, and core adds it back after any other compaction,
  provider-native included. A `MemorySnapshotPart` stored without that policy is still kept by the harness
  strategies (the latest one of its scope); core doesn't add it back. `Memory` now states a `MemoryState`, which
  core states again after any compaction, like all keyed state.
- On-demand capability loads and tool search discoveries a compaction drops are recorded again right
  after it by core, whichever handler compacted, as a `CapabilityLoadDeltaPart` plus a
  `ToolAvailabilityDeltaPart`, so their tools and instructions come back. Summaries leave load records out.
- `receipts=True` on `SlidingWindowCompaction` (its note is the receipt text) / `SummarizingCompaction` /
  `RelevanceCompaction` (a receipt follows the summary) says history was compacted; with `StepPersistence`
  attached it includes the run handle. A `CompactionReceiptPart` is in the application's voice, not a user
  prompt, so it never starts a user turn; find receipts by that type.
- To compact between runs (a `/compact` command), prefer `await agent.compact_history(messages, focus=...)`
  on your own agent (or `compact=True` on the next run), which uses its capabilities and returns the
  record. `await compact_now(strategy, messages, *, model, focus=None, deps=None, usage=None, conversation_id=None, tracer=None)`
  is a thin wrapper over `Agent(model, capabilities=[strategy]).compact_history(messages, reason='manual')`;
  it returns `messages` itself when nothing compacted. `tracer=` records the strategy's `compact_messages`
  span on that tracer; the span measures with the strategy's own `tokenizer`.
- `CompactionStrategy` and `SupportsFocus` were removed: implement `compact_history(ctx, request)` and read
  `request.focus`. Importing either raises `ImportError` saying so.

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
`per_tool` (replaces `bands` for named tools), `tools` (which tools are touched at all),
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
In traces, a reduction sets `pydantic_ai.tool_output_limits.action`, `original_size`, `reduced_size` and
`size_unit` on the call's `execute_tool` span. `fallback_from` names the band's action when it could
not run: a failing store or summarizer, or `Truncate` or `Summarize` on a binary return. A
`ToolReturn`'s `content` uses the `pydantic_ai.tool_output_limits.content.*` prefix.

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
set `cache=False` to leave caching off on purpose and silence the warning.
Retention comes from the model's settings, its profile's `default_cache_retention`, and `CachePoint` TTLs.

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
With `defer_loading=True`, its wrapper is skipped until the model loads it: the agent's tools
are offered directly, then move behind the dispatchers on the request after the load (moving the cached prefix once).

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
conversion emits a `convert_file` span with `pydantic_ai.convert_files.source_media_type`, `target_media_type`, `source_bytes`,
`target_bytes`, `cache_hit` and `outcome` (`converted` or `failed`); `error` only with `trace_include_content`. Under a durable engine each conversion is a durable operation named `convert` (recorded once, not recomputed on replay; the image rides the engine's payloads, so Temporal's payload limit applies), the instance cache is skipped, and `id` must stay stable; otherwise it runs in a worker thread.

## Media externalization (not a capability)

`pydantic_ai_harness.media` holds content-addressed stores (`FileMediaStore`, `SqliteMediaStore`,
`S3MediaStore`, `MongoMediaStore` with the `mongodb` extra, `PostgresMediaStore` over a
caller-owned `asyncpg` pool) and the `externalize_media` /
`restore_media` walkers. `StepPersistence` stores use them automatically (`media_store='auto'`,
`media_threshold_bytes` 64 KiB) to keep snapshots small; configure a store only to change where
payloads live. Nothing here goes in `capabilities=[...]`.

## Removed names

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
