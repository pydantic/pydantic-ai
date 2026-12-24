# Message History: Compaction

> How history is made smaller, the one place the framework may rewrite what an earlier request sent, and what it must keep when it does.

**When to read**: Before changing `_compaction_requests.py`, `_compaction_view.py`, `capabilities/compaction.py`, `capabilities/native_compaction.py`, a provider's compaction support (such as `models/openai/_compaction.py`), `CompactionPart`, `post_compaction_window`, or anything in the Harness `compaction/` package.

## How it's built

There are two layers, and they run at different points of a request (see [architecture.md](architecture.md#how-a-request-is-made-from-the-history)).

**Core: the `compact_history` hook** (#11454).

- A compaction is *requested*: by `RunContext.request_compaction(reason, focus)` (from a tool or hook, such as Harness `CompactOnRequest`), by `Agent.compact_history()` (#14827), by the `CompactionThreshold` capability once the history passes a share of the context window (`'threshold'`, #15434), or by core itself when the model rejects an attempt for overflowing its context window (`'context_overflow'`). `CompactionRequests` merges requests made before the next attempt: the most important reason wins (`_COMPACTION_REASON_PRIORITY`), and every focus is kept.
- `_compact_attempt` serves it by calling the capabilities' `compact_history(ctx, CompactionRequest) -> CompactionResult | None`. `NativeCompaction` implements it for providers that compact server-side (OpenAI, Anthropic). A request no capability can serve is dropped with one `UserWarning` per run (`CompactionRequests.drop_unserved`); the history is unchanged.
- The input is a `CompactionView`: the history *as this request shows it* (hooks' substitutions applied, request-only insertions left out), so a compaction never absorbs something this request only added and never sees something it left out. What's committed is the compacted history plus the *persistent originals* of what it kept; what's sent is the compacted history with this request's edits re-applied. Read the module docstring of `_compaction_view.py` before changing either.
- The result carries a `CompactionPart` marking where the compacted history starts. Core emits `CompactionStartEvent` / `CompactionEndEvent` and checks the result whichever capability produced it. A continuation of a suspended response is never compacted: the provider already holds that turn.
- `post_compaction_window` is the history after the latest compaction boundary. Every fold over history (instruction windows, loaded and lowered instructions, state) starts there, and a compaction opens a new instruction window, so the instructions are restated in full after it. The window opens on the request the compaction is sent with, not the next one: `_AttemptCompaction.restore` records the step's prefix again against the compacted messages, and `discard` restores the step's own recording, including for an attempt that fails before it's sent (#18218). The exception is a request whose instruction parts a `before_model_request` or `prepare_model_request` hook changed: it's sent the hook's parts in the step's window, and the new window opens on the next request. A provider's own compaction item carries the instructions in force when it was made, so every request after one restates the current instructions after the turn that follows the item, where a changed instruction can't lose to the stale copy (#15449).

**Harness: the strategies** (`src/pydantic_ai_harness/pydantic_ai_harness/compaction/`). Each is a capability that edits the history in its own `before_model_request` once a trigger is crossed: `SlidingWindowCompaction`, `ClearToolResults`, `DeduplicateFileReads`, `PruneToolResults`, `ClampOversizedMessages`, `SummarizingCompaction`, `RelevanceCompaction`, `ResetCompaction` (with `WorkLog`), `TieredCompaction` and `FallbackCompaction` composing them, plus `CompactOnRequest`, `ReportContextUsage` and `WarnNearLimits`. Their README is the user-facing reference; the summarizer is the last resort because it costs a model call and a cache miss.

## Rules

- **Only on a threshold, with hysteresis.** A compaction moves the cached prefix from its cut on, so it may happen once per crossing, never on every request. A setting that defeats the hysteresis must be documented as rewriting every request and must not be a default (see "History is append-only" in the rules). Source: #10390 (`ClearToolResults` re-cleared every request past the threshold), #14959 (`ResetCompaction` resetting after every response, open).
- **Keep the standing system prompt.** A strategy that drops early messages must keep the agent's `SystemPromptPart`s, whether or not they share a request with a user prompt: core adds system prompts only to an empty history, so a dropped one is gone for the rest of the run, silently. Source: #15941 (fixed by #15945). Guard: `tests/harness/compaction/test_standing_system_prompt.py`.
- **Keep the current request and tool pairing.** The newest request always survives, and a call is never separated from its return: providers reject orphans and core only repairs the edges. Source: #9715, #9719, #10759, #14452 (a reused `tool_call_id` bound to the wrong call).
- **A summary is a `CompactionPart`, never a system prompt or user text.** It's found by type, the newest one is the anchor, and an application's own `CompactionPart` is content, not an anchor. Source: #10573, #11368. Its rendering as framed data below the user is tracked in #14968 (open); don't flag a summary rendered as user text until that lands.
- **Never commit a summary that doesn't shrink the history, or an empty one.** Source: #11649, #9748.
- **What compaction keeps keeps its voice.** Receipts are operator `CompactionReceiptPart`s (#14597); a summarizer reads framework and capability parts as labeled data by their type, never as `user:` turns, and keeps them out of `keep_user_messages` (#10833, #12316). Request-scoped parts are left out of summaries.
- **Run the summarizer as a second model.** Its transcript is a verdict's input, not a copy: it may escape or JSON-encode, and it runs inside `pydantic_ai.framing.second_model_prompt()`. A tool result must not be able to forge a role line in it (#10544, #11583; for judges and reviewers, #16109, fixed by #16111 with `tests/harness/_judge_forgery.py`).
- **Keep what the run still needs.** Deferred capability loads and tool-search discoveries survive a compaction or are restated after it (#11394, #11773, #12270). A loaded capability's instructions and the instructions themselves are restated by the new window. Statements a history processor drops are tracked in #15330 (open).
- **Count what the model actually gets.** Token estimates are conservative (non-ASCII, superseded instruction changes not counted: #13620, `test_superseded_updates_do_not_count`) and a strategy reports a target it can't reach instead of looping (#12650).
- **Durable replay.** The compaction runs in workflow code and replays; durable payloads leave out what a compaction replaced (`test_the_json_codec_leaves_out_what_a_compaction_replaced`). A summarizer nested in `TieredCompaction` under Temporal is #14743 (open).

## In flight

This changes the picture; don't flag code for following today's behavior until it merges.

- #16164: every compaction becomes a marker; the originals stay in the history, so a stored conversation and `all_messages()` are the same history.

## Tests

`tests/test_capability_compaction.py`, `tests/test_compact_history.py`, `tests/test_capability_native_compaction.py`, `tests/models/test_native_compaction.py`, and `tests/harness/compaction/` (`test_compaction.py`, `test_reset_compaction.py`, `test_receipts.py`, `test_capability_loads.py`, `test_tool_discoveries.py`, `test_context_budget.py` and the rest). Every strategy is also in `tests/harness/capability_cases.py`, so `tests/harness/test_history_append_only.py` checks that it moves the prefix only where its `ALLOWED` entry says.
