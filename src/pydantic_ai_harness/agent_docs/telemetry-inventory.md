# Capability Telemetry Inventory

How each capability records telemetry on `main`. Part of
[#9366](https://github.com/pydantic/pydantic-ai/issues/9366). Update a row when
its capability's telemetry changes.

This file is a status snapshot, not a rule. The rules are in
`capability-authoring.md` "Telemetry". The open questions at the end are
undecided: do not act on them, for example by moving a capability or renaming
its keys, until a maintainer answers them.

## The contract

From `capability-authoring.md` "Telemetry" and `review-checklist.md`; nothing new.

| What | How |
| --- | --- |
| A decision that changes the run (refusal, budget stop, rewritten history) | `ctx.instrumentation.record_decision` |
| Work that takes time and can fail | `ctx.instrumentation.open_span` |
| A fact about one tool call | `ctx.instrumentation.annotate_tool_call` |
| Attribute keys | `pydantic_ai.<telemetry_namespace>.*`, or `gen_ai.`, `error.`, `exception.`, `http.`, `url.`, `server.`, `file.`, `process.`; anything else raises `UserError` |
| Anything that could quote content | Only through `content=`, recorded only when the run captures content |
| Never | `ctx.tracer` directly |
| Nothing to record | Say why in the README's and the docs page's `## Telemetry` section |

## Classes

| Class | Meaning | Harness capabilities |
| --- | --- | --- |
| (a) | Uses `ctx.instrumentation` | `BackgroundTools`, `Guardrails`, `SubAgents`, `SpendLimits`, `ToolOutputLimits` |
| (b) | Records through `ctx.tracer` or `get_current_span()`; needs the move [#14250](https://github.com/pydantic/pydantic-ai/pull/14250) made | `ApprovalReviewer`, `ArtifactScanning`, `CDPBrowser`, `Compaction`, `ConvertFiles`, `DetectLoops` (one span), `Goal`, `Memory`, `ModelRouter`, `Permissions`, `PlanMode`, `Playwright`, `PromptInjectionDefender`, `RepairToolArguments`, `RequireVerification`, `Skills`, `SmartSearch`, `ToolBudgets`, `ToolCallJudge`, `WrapUpAtLimits` |
| (c) | Hidden work #9366 names, no span, no stated reason | `ComputerUse`, `DenyUnanswered` |
| (d) | Relies on core spans and says so | All others |

## (a) Covered

| Capability | Namespace | Records | Gap |
| --- | --- | --- | --- |
| `BackgroundTools` | `background_tools` | `open_span('background_tools execute {tool_name}')` under the run span, linked to the call | none |
| `SubAgents` | `sub_agents` | `annotate_tool_call` on `execute_tool delegate_task`; `open_span` and `record_decision` for task control | none |
| `Guardrails` | `guardrail` | `record_decision('guardrail blocked/redacted/retried/deferred {direction}')`, `pydantic_ai.guardrail.*` keys | Heading is `## Tracing`; `test_docs_parity.py` still skips it as pending on merged #14249 |
| `SpendLimits` | `spend` | `record_decision('spend budget exhausted')` | Heading is `## Tracing`; `test_docs_parity.py` still skips it as pending on merged #14250 |
| `ToolOutputLimits` | `tool_output_limits` | `annotate_tool_call` on the call's `execute_tool` span for each reduction, `pydantic_ai.tool_output_limits.*` keys | The `Summarize` nested agent is traced only under `Agent.instrument_all()`, as its docs say. #13151 |

## (b) Records through `ctx.tracer`

| Capability | Namespace | Spans | Keys today | Notes |
| --- | --- | --- | --- | --- |
| `DetectLoops` | `detect_loops` | `loop judge failed` (`loop detected` already moved) | `error.type` | |
| `PromptInjectionDefender` | `prompt_injection` | `prompt_injection flagged` (coverage span already moved) | `prompt_injection.*` | Checks content flag by hand |
| `ToolCallJudge` | `tool_call_judge` | `judge tool call`, shared `judge_span` helper (coverage span already moved) | `tool_call_judge.*` | Heading is `## Observability`. #13585 |
| `ApprovalReviewer` | none | `review tool approval`, same helper | `approval_reviewer.*` | Heading is `## Observability`. #13585 |
| `ArtifactScanning` | none | `artifact_scan flagged`, shared `record_flagged` helper | `artifact_scan.*` | #17186 |
| `Memory` | none | `memory.inject`, `memory.write/read/delete/search`; artifact scan | `memory.*`, `artifact_scan.*` | |
| `Skills` | none | Artifact scan only, recorded from `for_run` | `artifact_scan.*` | Its library reads, also in `for_run`, run before the run context exists, so they open no `workspace {operation}` span |
| `Compaction` | none | `compact_messages`, `select compaction steps` | `compaction.*`, `relevance_compaction.*` | Page heading is `## Tracing`. #13585 |
| `Playwright` | none | `browser {action}` | `browser.*` | No heading. Tracer stored on the session; `browser.` is an OpenTelemetry-reserved prefix. #13585 |
| `CDPBrowser` | none | `cdp_browser.drive` | `cdp_browser.drive.*` | |
| `ConvertFiles` | none | `convert_file` | `convert_files.*` | |
| `Goal` | none | `goal.verify` | `goal.*` | |
| `ModelRouter` | none | `model_router.select` | `model_router.*` | |
| `SmartSearch` | none | `smart search` | `smart_search.*` | |
| `RepairToolArguments` | none | `repair_tool_arguments` | none | #13585 |
| `RequireVerification` | none | `verification required`, `completion unverified` | `require_verification.*` | |
| `ToolBudgets` | none | `tool call refused` | `tool_budgets.*` | |
| `WrapUpAtLimits` | none | `run wrapped up` | `wrap_up_at_limits.*` | |
| `Permissions` | none | Attributes on `execute_tool` via `get_current_span()` | `permissions.*` | Should use `annotate_tool_call` |
| `PlanMode` | none | Same as `Permissions` | `plan_mode.*` | Same |

Each documents its spans accurately except where noted.

## (c) Hidden work, no span, no stated reason

| Capability | Hidden work | Docs say | Tracking |
| --- | --- | --- | --- |
| `ComputerUse` | Display setup (Xvfb, `apt-get`) outside any tool call, can take minutes | "Not traced", no reason | none |
| `DenyUnanswered` | Denies held approvals and answers unanswered questions | "Emits nothing", no reason. Core's `pydantic_ai.approval.decision` event may cover it: possibly docs only | none |

## (d) Relies on core spans and says so

| Capability | Hidden work | Shown by |
| --- | --- | --- |
| `AdaptiveReasoning` | Changes model settings | `ModelSettingsDeltaPart`, `ModelSettingsDeltaEvent` |
| `Advisor`, `TrajectoryJudge` | Extra model call, steering | Agent run under the run's instrumentation (#15569) |
| `AnnounceCurrentTime`, `AnnounceWorkingDirectory` | Instruction text; the latter may start a sandbox | Model request span |
| `AskUser` | none | Tool span, events. Heading is `## Tracing`; skipped in `test_docs_parity.py` as pending on #13153, which merged and is unrelated |
| `BrowserUse` | Extra model calls, browser launch | Tool span; browser agent runs |
| `CapabilityCreation` | Writes and validates model-authored code | `author_capability` tool span |
| `CodeMode`, `DynamicWorkflow` | Nested tool calls, sub-agent runs | Tool spans. Heading is `## Observability`, except the `dynamic_workflow` README, which has none; skipped pending #13154 |
| `Coder`, `Researcher` | Composites | Each part's section |
| `DynamicOutput` | Model-authored output schemas | Tool spans |
| `FileSystem`, `Shell` | File and command work | Tool spans, typed events |
| `IPythonCodeMode` | Kernel restarts | `run_code` span |
| `LabelCrossModelHistory`, `Planning`, `ReportRemainingBudget`, `ReportStaleFiles`, `SystemReminders` | Steering added to history | `chat` span messages; events for `Planning`, `SystemReminders` |
| `ManagedPrompt` | Remote prompt lookup | Logfire's `Resolve variable` span, run baggage |
| `PydanticAIDocs` | HTTP fetch | Tool span |
| `RefineOutput` | Extra model rounds | Model request spans |
| `RepoContext` | Instruction loading | `workspace {operation}` spans for its `before_run` reads; instructions and context parts in history |
| `ReportToolErrors` | Rewrites a failed result | `execute_tool` span |
| `StepPersistence` | Checkpoint writes | Run spans, `SnapshotSavedEvent` |
| `ConversationSearch`, `Peers`, `Timers`, `ToolBridge`, `WarnOnCacheBusts`, `WorkLog` | none | Tool or model request spans |
| Sandboxes, workspaces, `LocalStack` | Sandbox start | `workspace {operation}` spans, which also cover a sandbox backend creating its environment on its first call; `pydantic_ai.workspace.*` on the run span |
| Durable engines | Replay | Core spans, engine history |
| Service integrations, ACP adapter | Remote calls | Tool spans |

## Core capabilities

No `## Telemetry` requirement applies to `docs/capabilities/`. Apart from `Instrumentation`, none opens spans directly.

| Class | Capabilities |
| --- | --- |
| (a) | `ModelFromCredentials` (`usable models` decision) |
| (d), stated in docs | `FileUnderstanding`, `ModelFallback`, `RetryOnModelErrors`, `BatchModelRequests` (in `docs/batch.md`), `HandleDeferredToolCalls`, `ImageGeneration`, `Caching` |
| (d), not stated | All others |

## Open questions

1. **Key renames.** Moving a (b) capability renames its keys to `pydantic_ai.<namespace>.*`. Old span names stay for dashboards; are key renames fine before V1 GA?
2. **Shared helpers.** Does each caller of `judge_span` and `record_flagged` record under its own namespace (as #17186 proposes), or does the helper get one?
3. **Internal models off the run's instrumentation.** The `ToolCallJudge`, `ApprovalReviewer`, `DetectLoops` and `RelevanceCompaction` judges are uninstrumented on purpose; the `ToolOutputLimits` summarizer is traced only under `Agent.instrument_all()`, and its docs say so. Should they follow #15569?
4. **Setup outside tool calls.** `ComputerUse` display setup (it runs through the backend's own `run_command`, not a `Workspace` method) and `Skills`' library reads (in `for_run`, before the run context exists) have no span. `Workspace` calls made inside a run open `workspace {operation}` spans (#11598); calls made outside a run record nothing. Should setup that skips `Workspace` methods, or runs outside a run, get a span?
5. **Events instead of spans.** Can typed events and callbacks stand in for spans? No rule says.
6. **Instruction loading and steering.** Visible only in `chat` messages, so only with content on. Do they need a content-free decision?
7. **Log level.** Decision spans have none, so level-based sampling drops them (#17716).
8. **Stale docs-test skips.** `_TELEMETRY_PENDING` points `ask_user` (#13153), `spend_limits` (#14250) and `guardrails` (#14249) at merged PRs.
