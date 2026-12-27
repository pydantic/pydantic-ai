# Agent Loop, Run and Output

Read this before changing how a run starts, steps, retries, streams, pauses or ends: `_agent_graph.py`, `_tool_execution.py`, `agent/`, `run.py`, `result.py`, `_run_context.py`, `output.py`, `_output.py`, `exceptions.py`, `settings.py`, and the run-facing parts of `usage.py` and `_cancel.py`. For ownership across the package see [Pydantic AI Slim Architecture](pydantic-ai-slim.md); for anything that writes or renders history see [Message History & Prompt Caching](message-history-and-caching.md).

last checked: 2026-12-18 @ ef56eb867adec3911e8531b0e97a177f462e1520

## What the area is for

The loop turns one call to `Agent.run()` / `run_sync()` / `run_stream()` / `run_stream_sync()` / `run_stream_events()` / `iter()` into a sequence of model requests and tool executions that ends in exactly one of: a validated output, a `DeferredToolRequests` or `PendingModelResponse` pause, or an exception that carries the run's state. Every other feature (capabilities, toolsets, durable execution, UI adapters) observes or steers this loop through hooks; none of them reimplements it.

## How it's built

- **Entry.** `Agent.iter()` is the one real run method; `run()`, `run_sync()`, `run_stream()`, `run_stream_sync()` and `run_stream_events()` drive it. `_prepare_run()` resolves per-run inputs into a private `_PreparedAgentRun`, whose `open()` owns resource entry, capability lifecycle (`wrap_run`, `before_run`, `after_run`, `on_run_error`), recovery and cleanup.
- **Graph.** `_agent_graph.py` builds a `pydantic_graph` graph of three nodes over `GraphAgentState` (persisted, run-scoped state: history, usage, retry counters, ids) and `GraphAgentDeps` (per-run configuration and live objects):
  - `UserPromptNode` cleans the given history, repairs an interrupted tail, handles `deferred_tool_results`, and decides whether the run starts with a new request, a trailing request, a resumed suspended response, or a `CallToolsNode` for an unanswered response.
  - `ModelRequestNode` is one **step**: it prepares the request once (instructions, settings, tools, `before_model_request`), then makes one or more **attempts** (per-attempt `prepare_model_request`, wrapper model, token count, usage checks, the request itself, `on_model_request_error` / `after_model_request`), and commits exactly one response.
  - `CallToolsNode` handles that response: no actionable output, text/image output, or tool calls. Tool calls go to `process_tool_calls` in `_tool_execution.py`, which runs them per `end_strategy` and returns either a final result or the next `ModelRequestNode`.
  - `SetFinalResult` ends a `run_stream()` run whose final result was committed while streaming.
- **Results.** `run.py` holds `AgentRun` (the live handle `iter()` yields) and `AgentRunResult` (serializable result). `result.py` holds `AgentStream` (one streamed model response, validated incrementally) and `StreamedRunResult` (what `run_stream()` yields).
- **Output.** `output.py` is the public output-spec API (`ToolOutput`, `NativeOutput`, `PromptedOutput`, `TextOutput`, `Choices`, ...). `_output.py` turns a spec into an `OutputSchema` with an optional output toolset and a text processor, and runs output functions, validators and the output hooks.
- **Context.** `RunContext` (`_run_context.py`) is rebuilt by `build_run_context()` at each use from graph state; private fields shared by reference (`_event_stream_buffer`, `_cancellation`, `_compaction_requests`, ...) must never be replaced, only mutated.

## Invariants and decided rules

Each rule names its source. A PR that changes one of these changes documented behavior and needs the same bar as an API change.

### Steps, attempts and hooks

- Hook order per stage is `wrap_*` enter, `before_*`, the operation (`on_*_error` if it fails), `after_*`, `wrap_*` exit. A wrapper that returns without calling its handler skips `before_*` and `after_*`. (#7053)
- `wrap_model_request` may call its handler once; a second call is a `UserError`. Other `wrap_*` handlers may be called again. (#7053)
- `wrap_model_request` and `before_model_request` run once per step; `prepare_model_request`, the wrapper model, token counting, usage checks and `on_model_request_error` / `after_model_request` run once per attempt. What `prepare_model_request` changes is never persisted to history. (#9348)
- Only `prepare_model_request`, `on_model_request_error` and `after_model_request` can raise `RetryModelRequest`, within an attempt. From `before_model_request` or `wrap_model_request`, which run once per step before any attempt, it's a `UserError` (`_outside_attempts`). On a stream, `after_model_request` can reject a response the consumer read to the end without cancelling it, and the next attempt streams after the rejected one. `run_stream()` never takes another attempt's stream, and a consumer that stopped early or cancelled can't receive a replacement, so a retry in either case raises `UserError` (`_after_streamed_model_request`). (#16045, #18304) A step makes at most `MAX_MODEL_REQUEST_ATTEMPTS` (100) attempts. (#9348)
- On an attempt at another model than the step's (`ModelFallback`), instructions and model settings re-resolve for that model, hook edits still apply, and the response's tool calls are checked against the model that served it. (#9348, #13679)
- `request_context.messages` is the request only; `ctx.messages` is the persistent history. (#7053)
- Tools are not an exception boundary: an exception a tool doesn't turn into `ModelRetry` or `ToolFailed` ends the run. Centralized handling belongs in a tool hook. (#5585)

### Counting and limits

- A run with a `request_limit` reserves a request before it sends it, and one with a `tool_calls_limit` reserves each call of a tool-call batch before it runs the batch (`_usage_reservations.py`). Concurrent runs and MCP sampling that share usage count outstanding reservations when they check `request_limit` and `tool_calls_limit`. A reservation isn't a billed request or call: the loop releases it even if the step fails. A run started inside `reserving_all()` reserves both even when its own limits don't cap them, as do the MCP sampling and compaction requests it makes through `RequestReservation.reserve`. `SubAgent` enters it around a child's run only when limits above the child apply, so the parent's checks count the child's work in flight. It's a context variable, so every run started inside the child, such as a grandchild or a judge, is covered too. (#18372, #19728)
- A step counts once in `usage.requests`, in `ModelRequestNode._append_response`, when its response is committed, whatever produced it. `request_limit` counts steps, not attempts, and is checked at step start before `wrap_model_request`. A failed attempt's reported usage still counts toward token and cost limits. (#7053, #9348)
- Billed usage is never dropped or double counted: a streamed attempt billed before it failed keeps its usage, attempts already described aren't recorded again, and a resumed suspended response counts only in the run that produced it. (#14399, #10078, #11068, #11413)
- `tool_calls_limit` is checked up front for all function calls of a response, before any runs (`_ToolCallProcessor.run`).

### Output and `end_strategy`

- `'graceful'` (default) runs tools in emission order: function tools before an output tool finish first, output tools run one at a time and the first success wins. `'early'` runs output tools first and runs function tools only if every output failed. `'exhaustive'` runs everything in parallel and the first valid output by emission order wins. `sequential=True` tools and `ToolOutput(sequential=True)` are barriers. (`process_tool_calls` docstring; [docs/output.md](../docs/output.md#parallel-output-tool-calls))
- **Retry wins** under `'graceful'` and `'exhaustive'`: a `ModelRetry` or argument-validation failure from a function tool in the same response as a successful output suppresses that output. Retries from unknown (hallucinated) tools, failed output tools, and rejected `submit_output()` calls don't. It doesn't apply under `'early'` or when `run_stream()` already committed the output. (`_ToolCallProcessor._is_retry_wins_trigger`)
- Output tool calls and deferred calls take precedence over text: under `'early'`, only schema-validated text (`NativeOutput`, `PromptedOutput`, auto structured) or an image preempts co-emitted *function* tools. Plain text never does. (`CallToolsNode._handle_tool_calls`, [docs/output.md](../docs/output.md#parallel-output-tool-calls))
- `run_stream()` and `run_stream_sync()` commit the first output that matches the output type as it streams, so they behave like `'early'` whatever `end_strategy` says. This difference is documented and deliberate; any other `run()` vs `run_stream()` difference is a bug. (#15062, #11571, #10400, #9694)
- Output cut off by the token limit raises at once instead of using up retries: `IncompleteToolCall` when the response's last part is an output or deferred tool call whose arguments don't parse, `OutputTokenLimitExceeded` for incomplete JSON text in `NativeOutput` / `PromptedOutput`. JSON that parses but fails validation is still retried, and another valid output in the same response still wins. (#12406, #13125, #14409, #14125)
- A response with no actionable output ends the run when the output type allows `None`, raises `OutputTokenLimitExceeded` on `finish_reason='length'` and `ContentFilterError` on `'content_filter'`, and is otherwise retried with feedback that lists the kinds of output the model may give. (#7568, #9355)
- Output-tool call and return parts carry `tool_kind='output'`; recognize them with `is_output_tool_part()`, never by name. (#14707)
- A tool's retry is its own `ToolReturnPart(outcome='retried')`; every other retry is a `RetryFeedbackPart`. Don't construct `RetryPromptPart`. (#8094)
- `RunContext.submit_output()` output goes through the same validation, output functions, validators and hooks as model output; its call counts as an output tool call at its position in the response. (#11348)
- With `output_mode='auto'`, the default mode is resolved on a model's first request in a run and kept for that model for the rest of the run. (#10398)

### Retries

- Exhausting a tool's retry budget raises `ToolRetriesExceeded`. Exhausting the run's output retry budget raises `OutputRetriesExceeded`. (#15863)
- Per-tool retries live in `ToolManager` (`_check_max_retries`). The run-wide output budget lives in `GraphAgentState.output_retries_used` and is enforced by `consume_output_retry` on the text and empty-response paths. Output-tool failures add to the same counter without checking it.

### Deferred tools and pauses

- A deferred call needn't pause the run. Deferred tool handlers get a chance to answer first. An in-run wait emits wait events and can continue without waiting for work marked `'drain'`. (#15582, #15578, #17854)
- If the calls remain unresolved, a run pauses with `DeferredToolRequests` for external, unapproved, `CallDeferred` and `ApprovalRequired` calls, collected and resolved as one batch at the end of the step. Resuming needs a result (or `'skip'`) for every eligible call; duplicate tool call ids fail closed. (`_ToolCallProcessor._resumed_results_to_run`) One ID shared by a finished call and a waiting call of another tool is not ambiguous: the finished call is matched by tool name and ID, so the supplied result goes to the waiting call. (`UserPromptNode._handle_deferred_tool_results`, #18822)
- Resuming a pause with no prompt and no `deferred_tool_results` pauses again without a model request, including a mixed pause where other tools ran. (#13051)
- Content enqueued at a `DeferredToolRequests` or `PendingModelResponse` pause keeps the pause. (#13054, #11752)

### Cancellation, teardown and history

- The current run context and the context installed by `wrap_run` apply while the run steps, not to application code between steps. On failure the run stops its in-flight work before unwinding `wrap_run`. (#18137, #17854)
- Cancellation always cancels, and never discards completed work: completed sibling tool returns are recorded in an `interrupted` request before the error propagates, under every strategy. (#6460, #10049, #14324)
- External cancellation stays `CancelledError`; first-party `cancel()` raises `RunCancelled` with a frozen copy of the messages, classified once at the outer edge of the run: `_PreparedAgentRun.open()` for an agent run, `_RealtimeRunEdge.translate_cancellation()` for a realtime session. `wrap_run` / `on_run_error` may observe a cancel but never recover it. (#9394, #9605, #9709) The bookkeeping is in [Cancellation Internals](pydantic-ai-slim.md#cancellation-internals).
- Tool results that finish in the same wakeup are emitted in call order, so durable replays match. (#12675)
- A failed or cancelled run releases `deps` by reference count. (#11255, #15813; remaining paths in #12256)
- The loop never mutates the caller's `message_history`; when a capability rewrites history mid-run, `result.conversation` still holds everything the run appended. (#9627, #13211)

## Known failure classes

Past bugs cluster in these classes. A PR in the area should say which ones it could touch.

- **`run()` vs `run_stream()` divergence**, the largest class: #15062 (runtime-deferred calls dropped), #11571 (recovery result ignored), #10400 (hook-rejected response returned), #9694 (usage of tools after the final result missing), #14273 (output hooks ran twice on `None`), #15656 (speech transcript missing).
- **Settling a `StreamedRunResult` after cancel or failure**: #15545, #13087.
- **`end_strategy` and tool execution edge cases**: #8782 (duplicate tool call id ran the wrong tool), #10049 and #14324 (completed sibling return lost), #12675 (emission order), #10409 (skipped calls missing from UI streams).
- **Retry budget and retry semantics**: #12406, #13125, #14409, #14125 (cut-off output burned retries), #9355 (content-filtered response retried), #8669 (union retry feedback lost the input).
- **Deferred pauses and resume**: #13051, #13054, #11752, #15062.
- **Usage double or under counting**: #14399, #10078, #11068, #11413, #9694.
- **Cancellation, teardown and task lifetime**: #10479, #10258, #13725, #15833, #9605, #9709.
- **Attempt-scoped state leaking across `ModelFallback` attempts**: #13679, #10398.
- **Event loop and task factory compatibility**: #15771, #16069 (`asyncio.eager_task_factory`).

## Guardrail tests

- `end_strategy`, retry wins and output precedence: `tests/test_agent.py` (classes and tests parametrized over `EndStrategy`), `tests/test_streaming.py`, `tests/test_submit_output.py`.
- Duplicate tool call ids: `tests/test_agent.py::test_duplicate_tool_call_id_raises_before_any_tool_executes`, `::test_duplicate_tool_call_id_across_graceful_batches_binds_each_call`.
- Cut-off output: `tests/test_agent.py::test_truncated_structured_output_raises_without_retry`, `::test_truncated_output_tool_call_raises_without_retry`, `::test_output_tool_args_that_parse_but_are_rejected_with_finish_reason_length_are_retried`, `::test_truncated_output_tool_call_does_not_override_valid_output_in_same_response`.
- Step and attempt counting: `tests/test_capability_hooks.py::TestModelRequestHooks::test_failed_model_request_is_not_counted_as_a_request`, `tests/test_model_request_attempts.py`.
- `ModelFallback` attempts: `tests/test_capability_model_fallback.py::test_instructions_and_settings_resolve_for_the_model_fallen_back_to`.
- `run_stream()` parity: `tests/test_streaming.py::test_run_stream_usage_includes_tools_run_after_final_result`, `::test_run_stream_keeps_calls_deferred_while_running_next_to_approval_tool`, `tests/test_capabilities.py::TestHooksCapability::test_on_run_error_recovery_run_stream`.
- Stream settlement: `tests/test_streaming.py::test_get_output_after_cancel_is_refused`, `tests/test_run_result_serialization.py`.
- Deferred pauses: `tests/test_transcript_repair.py::test_resuming_a_mixed_deferred_pause_pauses_again`, `::test_deferred_tool_results_answer_the_waiting_call_that_shares_an_id_with_a_finished_call`, `::test_run_stream_deferred_tool_results_answer_the_waiting_call_that_shares_an_id`, `tests/test_capability_pending_messages.py::test_enqueue_at_deferred_tool_pause_keeps_the_pause`.
- Cancellation: `tests/test_run_cancellation.py` (including `::test_sibling_exception_keeps_completed_tool_result` and `::test_run_capabilities_cannot_recover_cancellation`), `tests/test_run_timeout.py`, `tests/test_agent.py::test_run_cancelled_at_any_point_leaves_no_task_behind`.
- `deps` lifetime: `tests/test_run_reference_cycles.py`.
- History shape the loop produces: `tests/test_history_invariants.py`, `tests/test_history_properties.py`.

## This check

A reviewer of a PR that touches the area verifies:

1. **Both run paths.** The change behaves the same under `run()`, `iter()`, `run_stream()` / `run_stream_sync()` and `run_stream_events()`, or the difference is the documented early commit of the streaming methods. There's a test on the streaming path, not only `run()`.
2. **All three strategies.** A change to tool or output processing is tested under `'graceful'`, `'early'` and `'exhaustive'` (parametrize over `EndStrategy`), including retry wins and a co-emitted deferred call.
3. **Steps vs attempts.** New per-request work sits on the right side: once per step (recorded to history) or once per attempt (never persisted). Usage is counted once, in `_append_response`.
4. **Retry accounting.** Says which counter a new retry path uses (per-tool, `consume_output_retry`, or neither) and why; cut-off output raises instead of retrying.
5. **History on every exit.** On success, pause, error and cancellation, the history has no dangling tool calls, completed work is kept, and `new_messages()` is right for a resumed run.
6. **Shared private state.** Nothing replaces a by-reference `RunContext` field or `GraphAgentState` container; `build_run_context()` stays the only constructor in the loop.
7. **Durable replay.** Ordering stays deterministic, and any definition in `scripts/durable_exec_contract.json` that changed follows [durable_exec/AGENTS.md](../pydantic_ai_slim/pydantic_ai/durable_exec/AGENTS.md).
8. **Docs.** User-visible changes update `docs/agent.md` or `docs/output.md` where the behavior is described, and this file when a rule above moves.
9. **Related work.** A new public API or behavior names the open PRs, issues and features that touch the same concept, found by searching its API words, or says none were found and what was searched. Flag a proposal that duplicates or ignores one of them, such as a second way to count retries or to end a run.

## Needs a human or the expert

- New public run surface: a run method, a `run()` / `iter()` keyword argument, a field on `AgentRun`, `AgentRunResult`, `StreamedRunResult` or `RunContext`, a new exception class, or a new `end_strategy`.
- A change to a default: `end_strategy`, retry counts, `UsageLimits`, output mode resolution.
- How the run-wide output budget and output-tool failures combine (#16167): don't build on how they interact today.
- A new way to end a run (another pause type) or a new kind of retry.
- Any change to what counts as a request or to how usage is attributed.
- A new run-boundary engine (a durable runtime, a realtime session) that drives the graph itself.
- A new source of authority over the loop: anything that lets tool output, model output or history decide instructions, tools or settings.

## Canary rule

Every new field on `GraphAgentState` has a docstring, and one that's internal to the run (not meant to be read from outside the graph) starts with `Internal:`. A PR that adds a field without one breaks this rule; a reviewer who read this file flags it.
