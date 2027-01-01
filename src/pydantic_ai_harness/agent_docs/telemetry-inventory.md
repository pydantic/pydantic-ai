# Capability Telemetry Inventory

How each capability records telemetry on `main`. Part of
[#9366](https://github.com/pydantic/pydantic-ai/issues/9366). Update a row when
its capability's telemetry changes.

This file is a status snapshot, not a rule. The rules are in
`capability-authoring.md` "Telemetry". The open questions at the end are
undecided: do not act on them until a maintainer answers them.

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
| (a) | Uses `ctx.instrumentation` | `ArtifactScanning`, `BackgroundTools`, `CDPBrowser`, `ComputerUse`, `ConvertFiles`, `DenyUnanswered`, `DetectLoops`, `Freehand`, `Goal`, `Guardrails`, `Memory`, `ModelRouter`, `Permissions`, `PlanMode`, `PromptInjectionDefender`, `RequireVerification`, `Skills`, `SmartSearch`, `SpendLimits`, `SubAgents`, `ToolBudgets`, `ToolOutputLimits`, `WrapUpAtLimits` |
| (b) | Records through `ctx.tracer`; [#13585](https://github.com/pydantic/pydantic-ai/pull/13585) moves all five to (a) | `ApprovalReviewer`, `Compaction`, `Playwright`, `RepairToolArguments`, `ToolCallJudge` |
| (c) | Hidden work #9366 names, no span, no stated reason | None |
| (d) | Relies on core spans and says so | All others |

## (a) Covered

Keys are `pydantic_ai.<namespace>.*`, plus `gen_ai.tool.*` where a span names a tool call.

| Capability | Namespace | Records | Gap |
| --- | --- | --- | --- |
| `ArtifactScanning` | The caller's: `memory` or `skills` | `record_decision('artifact_scan flagged')`, `pydantic_ai.<namespace>.artifact_scan.*` keys | none |
| `BackgroundTools` | `background_tools` | `open_span('background_tools execute {tool_name}')` under the run span, linked to the call | none |
| `CDPBrowser` | `cdp_browser` | `open_span('cdp_browser.drive')` | none |
| `ComputerUse` | `computer_use` | `open_span('computer_use display start')` | none |
| `ConvertFiles` | `convert_files` | `open_span('convert_file')` | none |
| `DenyUnanswered` | `deny_unanswered` | `record_decision('deny_unanswered answered deferred calls')` | none |
| `DetectLoops` | `detect_loops` | `record_decision('loop detected')`, `record_decision('loop judge failed')` | Judge not traced: question 1 |
| `Freehand` | `freehand` | `record_decision('freehand transcript edited')`, `'freehand transcript edit rejected'`, `'freehand transcript reverted'` | none |
| `Goal` | `goal` | `open_span('goal.verify')` | none |
| `Guardrails` | `guardrail` | `record_decision('guardrail blocked/redacted/retried/deferred {direction}')` | none |
| `Memory` | `memory` | `open_span('memory.inject')`, `open_span('memory.write/read/delete/search')`; artifact scan | none |
| `ModelRouter` | `model_router` | `open_span('model_router.select')` | none |
| `Permissions` | `permissions` | `annotate_tool_call` on the call's `execute_tool` span | none |
| `PlanMode` | `plan_mode` | `annotate_tool_call` on the call's `execute_tool` span | none |
| `PromptInjectionDefender` | `prompt_injection` | `record_decision('prompt_injection flagged')`, `record_decision('prompt_injection coverage')` | none |
| `RequireVerification` | `require_verification` | `record_decision('verification required')`, `record_decision('completion unverified')` | none |
| `Skills` | `skills` | Artifact scan only | Library reads not traced: question 2 |
| `SmartSearch` | `smart_search` | `open_span('smart search')` | none |
| `SpendLimits` | `spend` | `record_decision('spend budget exhausted')` | none |
| `SubAgents` | `sub_agents` | `annotate_tool_call` on `execute_tool delegate_task`; `open_span` and `record_decision` for task control | none |
| `ToolBudgets` | `tool_budgets` | `record_decision('tool call refused')` | none |
| `ToolOutputLimits` | `tool_output_limits` | `annotate_tool_call` on the call's `execute_tool` span for each reduction | `Summarize` agent traced only under `Agent.instrument_all()`: question 1 |
| `WrapUpAtLimits` | `wrap_up_at_limits` | `record_decision('run wrapped up')` | none |

## (b) Records through `ctx.tracer`

| Capability | Namespace | Spans | Keys today | Notes |
| --- | --- | --- | --- | --- |
| `ApprovalReviewer` | none | `review tool approval`, shared `judge_span` helper | `approval_reviewer.*` | Heading is `## Observability` |
| `Compaction` | none | `compact_messages`, `select compaction steps` | `compaction.*`, `relevance_compaction.*` | Heading is `## Tracing` |
| `Playwright` | none | `browser {action}` | `browser.*` | No heading. Tracer stored on the session; `browser.` is an OpenTelemetry-reserved prefix |
| `RepairToolArguments` | none | `repair_tool_arguments` | none | |
| `ToolCallJudge` | `tool_call_judge` | `judge tool call`, same helper (coverage span already moved) | `tool_call_judge.*` | Heading is `## Observability` |

## (d) Relies on core spans and says so

| Capability | Hidden work | Shown by |
| --- | --- | --- |
| `AdaptiveReasoning` | Changes model settings | `ModelSettingsDeltaPart`, `ModelSettingsDeltaEvent` |
| `Advisor`, `TrajectoryJudge` | Extra model call, steering | Agent run under the run's instrumentation (#15569) |
| `AnnounceCurrentTime`, `AnnounceWorkingDirectory` | Instruction text; the latter may start a sandbox | Model request span |
| `AskUser` | none | Tool span, events |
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
| Sandboxes, workspaces | Sandbox start | `workspace {operation}` spans, and `workspace create` or `workspace attach` for the start (not `Agent37Sandbox`, nor `SSHWorkspace` and `BubblewrapWorkspace`, which create no environment); `pydantic_ai.workspace.*` on the run span |
| `LocalStack` | Container start | Tool spans; its docs say the start needs no span |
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

1. **Internal models off the run's instrumentation.** The `ToolCallJudge`, `ApprovalReviewer`, `DetectLoops` and `RelevanceCompaction` judges are uninstrumented on purpose; the `ToolOutputLimits` summarizer is traced only under `Agent.instrument_all()`, and its docs say so. Should they follow #15569?
2. **`Skills`' library reads.** They run in `for_run`, before the run context exists, so they open no `workspace {operation}` span; `RepoContext`'s `before_run` reads do. Is that acceptable?
3. **Events instead of spans.** Can typed events and callbacks stand in for spans? No rule says.
4. **Instruction loading and steering.** Visible only in `chat` messages, so only with content on. Do they need a content-free decision?
5. **Log level.** Decision spans have none, so level-based sampling drops them (#17716).
