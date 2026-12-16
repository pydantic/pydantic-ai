# Capability Telemetry Inventory

What each capability adds to a run's trace on `main`, measured against the
contract below. Part of [#9366](https://github.com/pydantic/pydantic-ai/issues/9366).
Use it to pick the next telemetry change and to check a capability's
`## Telemetry` section against its code. Update the row when a capability's
telemetry changes.

## The contract

This restates what `capability-authoring.md` "Telemetry" and
`review-checklist.md` already require; it adds no rule of its own. A capability
records what core's spans can't show through `ctx.instrumentation`, from a hook
or a tool, never from `ctx.tracer` directly. A decision that changes the run's
course (a refusal, a budget stop, a rewritten history) is a
`record_decision`. Work that takes time and can fail is an `open_span`. A fact
about one tool call is an `annotate_tool_call` on its `execute_tool` span. The
capability declares `telemetry_namespace`, and every attribute key starts with
`pydantic_ai.<namespace>.` or a standard OpenTelemetry namespace (`gen_ai.`,
`error.`, `exception.`, `http.`, `url.`, `server.`, `file.`, `process.`); the
helpers raise `UserError` on any other key. Anything that could quote content
goes only through `content=`, which is recorded only when the run captures
content. Emitting nothing is a valid answer when core's spans already show the
work, and the README and the `docs/harness/` page each say so, with the reason,
in a `## Telemetry` section.

## Classes

- **(a) Covered**: records through `ctx.instrumentation` under its
  `telemetry_namespace`, and its docs match.
- **(b) Records through `ctx.tracer`**: has spans or span attributes, but opens
  them on `ctx.tracer` (or writes to `get_current_span()`), with keys outside
  `pydantic_ai.<namespace>.`. Needs the move that
  [#14250](https://github.com/pydantic/pydantic-ai/pull/14250) made for
  `DetectLoops` and `SpendLimits`.
- **(c) Hidden work, no span, no stated reason**: does work #9366 calls out
  (model-visible transformations, extra model calls, remote fetches,
  authored-code writes, instruction loading, steering) that no span records,
  and its docs don't say why.
- **(d) Relies on core spans and says so**: its `## Telemetry` section says
  which core spans, events or message history show the work.

Status as of the merge of #14250. [#14249](https://github.com/pydantic/pydantic-ai/pull/14249)
(`Guardrails`) is still open, so `Guardrails` is listed in (b).

## Summary

| Class | Harness capabilities |
| --- | --- |
| (a) | `BackgroundTools`, `SubAgents`, `SpendLimits` |
| (b) | `ApprovalReviewer`, `ArtifactScanning` (through `Memory` and `Skills`), `CDPBrowser`, `Compaction`, `ConvertFiles`, `DetectLoops` (one span left), `Goal`, `Guardrails`, `Memory`, `ModelRouter`, `Permissions`, `PlanMode`, `Playwright`, `PromptInjectionDefender`, `RepairToolArguments`, `RequireVerification`, `Skills`, `SmartSearch`, `ToolBudgets`, `ToolCallJudge`, `WrapUpAtLimits` |
| (c) | `ToolOutputLimits`, `ComputerUse` (display setup), `DenyUnanswered` |
| (d) | every other capability, listed below |

In core, `ModelFromCredentials` is (a); no core capability is (b) or (c).

## (a) Covered

| Capability | `telemetry_namespace` | What it records | Docs vs code |
| --- | --- | --- | --- |
| `BackgroundTools` | `background_tools` | `open_span('background_tools execute {tool_name}')` under the run span, linked to the call's `execute_tool` span; `pydantic_ai.background_tools.outcome` | Match. |
| `SubAgents` | `sub_agents` | `annotate_tool_call` on `execute_tool delegate_task` (`pydantic_ai.sub_agents.outcome`, `agent_name`); `open_span` and `record_decision` for task control | Match. |
| `SpendLimits` | `spend` | `record_decision('spend budget exhausted')` with `pydantic_ai.spend.*`; scope only as content | Code matches `docs/harness/spend.md`, but neither the README nor the page has a `## Telemetry` heading. `test_docs_parity.py` still skips it as pending on #14250, which has merged. |

## (b) Records through `ctx.tracer`

Each of these documents its spans; the gap is how they are recorded and named.
"Keys" are the attribute prefixes in use today.

| Capability | Namespace | Spans and where | Keys | Docs vs code, and tracking |
| --- | --- | --- | --- | --- |
| `Guardrails` | none | `guardrail blocked/redacted/deferred {direction}`, `ctx.tracer.start_span` in `guardrails/_shared.py` | `guardrail.*` | No `## Telemetry` heading; the page's tracing paragraph matches `main` (an output `retry` records no span). Moved by #14249 (open). |
| `DetectLoops` | `detect_loops` | `loop detected` is a `record_decision`; `loop judge failed` is still `ctx.tracer.start_span` in `detect_loops/_detectors.py` | `error.type` | Both documented. Only the judge-failure span is left. |
| `PromptInjectionDefender` | `prompt_injection` | `prompt_injection coverage` is a `record_decision`; `prompt_injection flagged` is `ctx.tracer.start_span` | `prompt_injection.*` | Match. The flagged span checks `trace_include_content` by hand. |
| `ToolCallJudge` | `tool_call_judge` | `tool_call_judge coverage` is a `record_decision`; `judge tool call` comes from the shared `judge_span` helper in `_judge.py`, on `ctx.tracer` | `tool_call_judge.*` | Spans described on the page, no `## Telemetry` heading (pending on #13585). Internal judge agent not instrumented, stated as deliberate. |
| `ApprovalReviewer` | none | `review tool approval`, same `judge_span` helper | `approval_reviewer.*` | As `ToolCallJudge`; pending on #13585. |
| `ArtifactScanning` | none | `artifact_scan flagged`, `record_flagged(ctx.tracer, ...)` in `artifact_scanning/_scanner.py` | `artifact_scan.*` | Match. Moving it under the `skills` and `memory` namespaces is #17186. |
| `Memory` | none | `memory.inject`, `memory.write/read/delete/search` via `ctx.tracer.start_as_current_span`, plus artifact scan spans | `memory.*` | Match. Span names predate the naming rule and stay. |
| `Skills` | none | Artifact scan spans only, recorded from `for_run` | `artifact_scan.*` | Match. Reading skill libraries at run start is stated as not traced. The authoring guide already lists the `for_run` recording as a follow-up. |
| `Compaction` | none | `compact_messages` (`compaction/_handler.py`, `_shared.py`) and `select compaction steps` (`_relevance_compaction.py`) on `ctx.tracer`; `compact_now` takes `tracer=` as a standalone helper | `compaction.*`, `gen_ai.conversation.compacted` | Page has `## Tracing`, not `## Telemetry` (pending on #13585). |
| `Playwright` | none | `browser {action}` via a tracer stored on the browser session in `wrap_run` | `browser.*` | No `## Telemetry` heading (pending on #13585). Storing the tracer on the session and the `browser.` prefix (an OpenTelemetry registry root) both conflict with the authoring guide. |
| `CDPBrowser` | none | `cdp_browser.drive` via `self.ctx.tracer` | `cdp_browser.drive.*` | Match. Driver model runs nest inside it. |
| `ConvertFiles` | none | `convert_file` via `ctx.tracer` | `convert_files.*` | Match (the README says "through `ctx.tracer`"). |
| `Goal` | none | `goal.verify` via `ctx.tracer` | `goal.*` | Match. |
| `ModelRouter` | none | `model_router.select` via `run_ctx.tracer`; the router run uses the parent's instrumentation | `model_router.*` | Match. |
| `SmartSearch` | none | `smart search` via `ctx.tracer`; judge runs use the parent's instrumentation | `smart_search.*` | Match. |
| `RepairToolArguments` | none | `repair_tool_arguments` via `ctx.tracer` | none | Match. Pending on #13585. |
| `RequireVerification` | none | `verification required`, `completion unverified` via `ctx.tracer.start_span` | `require_verification.*` | Match. |
| `ToolBudgets` | none | `tool call refused` via `ctx.tracer.start_span` | `tool_budgets.*` | Match. |
| `WrapUpAtLimits` | none | `run wrapped up` via `ctx.tracer.start_span` | `wrap_up_at_limits.*` | Match. |
| `Permissions` | none | Attributes on the `execute_tool` span through `get_current_span()`, guarded by a `NoOpTracer` check | `permissions.*` | Match. `annotate_tool_call` is the replacement the guide names. |
| `PlanMode` | none | Same pattern as `Permissions` | `plan_mode.*` | Match. |

## (c) Hidden work with no span and no stated reason

| Capability | Hidden work | What the docs say | Tracking |
| --- | --- | --- | --- |
| `ToolOutputLimits` | `Truncate`, `Spill` and `Summarize` rewrite the result the model sees. `Summarize` runs an internal `tool_output_limits` agent that is not given the run's instrumentation, unlike the internal agents #15569 moved. | No `## Telemetry` section in the README or page; the page only says the `read_tool_result` tools add no spans. | #13151 (open) |
| `ComputerUse` | First use starts Xvfb and can run `apt-get`, which can take minutes, outside any tool call. | States it is not traced, with no reason. The authoring guide asks for a child span around slow setup. | none |
| `DenyUnanswered` | Denies held approvals and answers unanswered `AskUser` questions, which changes how the run ends. | "Emits nothing into telemetry", with no reason. Core records approval decisions as `pydantic_ai.approval.decision` events, so this may be a docs-only fix. | none |

## (d) Relies on core spans and says so

| Capability | Work #9366 calls out | What the section relies on |
| --- | --- | --- |
| `AdaptiveReasoning` | Changes model settings | `ModelSettingsDeltaPart` in history, `ModelSettingsDeltaEvent` |
| `Advisor` | Extra model call | Agent run `advisor` under the run's instrumentation (#15569) |
| `AnnounceCurrentTime`, `AnnounceWorkingDirectory` | Instruction text; the latter may start a sandbox before the first request | Model request span |
| `AskUser` | none | `execute_tool` span and its events. The page has `## Tracing`, not `## Telemetry`; `test_docs_parity.py` skips it as pending on #13153, which merged and is a `SubAgents` change. |
| `BrowserUse` | Extra model calls, browser launch | `browse_web` tool span; browser agent runs follow the run's instrumentation without `llm` |
| `CapabilityCreation` | Authored-code writes and in-process validation | `author_capability` tool span |
| `CodeMode`, `DynamicWorkflow` | Nested tool calls, sub-agent runs | `run_code` and `run_workflow` tool spans; no `## Telemetry` heading yet (pending on #13154) |
| `Coder`, `Researcher` | Composites | Point at each part's section |
| `ConversationSearch`, `WorkLog`, `Timers`, `Peers`, `ToolBridge` | none beyond tool calls | Core tool spans |
| `DynamicOutput` | Model-authored output schemas | Tool spans and the output tool span |
| `FileSystem`, `Shell` | File and command work | Tool spans plus typed events; `Shell` states background command progress after the call is not traced |
| `IPythonCodeMode` | Kernel restarts | `run_code` span |
| `LabelCrossModelHistory`, `Planning`, `ReportRemainingBudget`, `ReportStaleFiles`, `SystemReminders` | Steering added to history | `chat` span messages; `Planning` and `SystemReminders` also emit events; `SystemReminders`' `LLMReminder` runs under the run's instrumentation |
| `ManagedPrompt` (`logfire`) | Remote prompt resolution | Logfire's own `Resolve variable` span and run baggage |
| `PydanticAIDocs` | Remote HTTP fetch | Inside the `read_pyai_docs` tool span |
| `RefineOutput` | Extra model rounds | Ordinary model request spans |
| `RepoContext` | Instruction loading | Loaded files appear in instructions and context parts; reads not traced separately |
| `ReportToolErrors` | Rewrites a failed result | `execute_tool` span |
| `StepPersistence` | Checkpoint writes | Core run spans and `SnapshotSavedEvent` |
| `TrajectoryJudge` | Extra model call, steering | Agent run `trajectory_judge` under the run's instrumentation, `on_verdict` |
| `WarnOnCacheBusts` | none | Model request span usage, Python warnings |
| Sandboxes and workspaces (`BedrockAgentCoreSandbox`, `BoxdSandbox`, `BoxLiteSandbox`, `BubblewrappedWorkspace`, `DaytonaSandbox`, `DockerContainer`, `E2BSandbox`, `KubernetesSandbox`, `ModalSandbox`, `OpenSandbox`, `RenderSandbox`, `SmolSandbox`, `SpritesSandbox`, `SSHWorkspace`, `LocalStack`) | Sandbox start | `pydantic_ai.workspace.*` on the run span; operations inside tool spans |
| Durable engines (`AbsurdDurability`, `AWSLambdaDurability`, `AzureDurableTaskDurability`, `DBOSDurability`, `PGTaskDurability`, `PrefectDurability`, `RenderWorkflows`, `TemporalDurability`) | Replay | Core spans plus the engine's own history |
| Integrations (`DayAI`, `ExaSearch`, `FirecrawlSearch`, `GitHub`, `GoogleWorkspace`, `Grain`, `KeenableSearch`, `Linear`, `LogfireMCP`, `Macroscope`, `Notion`, `Ordinal`, `Pixeltable`, `PostHog`, `Pylon`, `Slack`, `StackOne`, `YouSearch`), ACP adapter | Remote calls | Inside their tool spans |

## Core capabilities

Core capability pages under `docs/capabilities/` have no `## Telemetry`
requirement. By the code: `ModelFromCredentials` (namespace `usable_models`)
records a `usable models` decision through `ctx.instrumentation`, class (a). Apart from
`Instrumentation`, which owns the run's tracer, no core capability opens spans. These state how core shows their
work, class (d): `FileUnderstanding` (describing runs under the run's
instrumentation), `ModelFallback` and `RetryOnModelErrors` (failed attempts on
the model request span), `BatchModelRequests` (the `batch` spans of the batch
model, in `docs/batch.md`), `HandleDeferredToolCalls` (`pydantic_ai.approval.*`
on `execute_tool`), `ImageGeneration`, and `Caching`. `CompactionThreshold`
requests compaction, and the strategy's `compact_messages` span records it as
`compaction.reason='threshold'`. The rest (`Thinking`, `SelectModel`,
`ResolveModelId`, `PrepareTools`, `PrefixTools`, `SetToolMetadata`,
`IncludeToolReturnSchemas`, `ProcessHistory`, `ProcessEventStream`,
`ReinjectSystemPrompt`, `ModelInstructions`, `NativeCompaction`, `MCP`,
`Toolset`, `ThreadExecutor`, `WebSearch`, `WebFetch`, `XSearch`, `NativeTool`,
`LocalWorkspace`, `WindowsWorkspace`, `RaiseContentFilterError`) show their
effect on core's model request or tool spans and their pages don't say so.

## Open questions

These are not settled by the code or the docs today.

1. **Renaming attribute keys.** Moving a (b) capability onto `ctx.instrumentation`
   renames its keys to `pydantic_ai.<namespace>.*`, as #14250 did. The guide keeps
   old span names because dashboards filter on them, but says nothing about old
   attribute keys. Is a rename fine for every (b) capability before V1 GA?
2. **Shared span helpers.** `judge_span` serves `ToolCallJudge` and
   `ApprovalReviewer`, and `record_flagged` serves `Memory` and `Skills`. Does each
   caller record under its own namespace (the direction #17186 takes for artifact
   scanning), or does the helper get one?
3. **Internal agents not on the run's instrumentation.** #15569 put Advisor,
   TrajectoryJudge, SystemReminders, SmartSearch and FileUnderstanding under the
   run. The `ToolCallJudge`, `ApprovalReviewer`, `DetectLoops` and
   `RelevanceCompaction` judges stay uninstrumented on purpose, since their
   prompts quote tool arguments or the conversation. The `ToolOutputLimits`
   summarizer gets neither treatment. Should it, and should the judges, follow
   #15569, which records content only when the run allows it?
4. **Setup outside any tool call.** `ComputerUse` display setup, sandbox start
   from `AnnounceWorkingDirectory`, and run-start reads by `Skills` and
   `RepoContext` sit only in the run span. The guide asks for a child span around
   slow setup. Does #11598 (`workspace {operation}` spans in core) cover the
   workspace part, leaving only `ComputerUse`?
5. **Events or spans.** #9366 asks whether typed `CapabilityEvent`s (Planning,
   SystemReminders, FileSystem, Shell) and callbacks (`on_verdict`,
   `on_detection`) can stand in for spans. The docs treat them as an addition to
   spans, not a replacement, but no rule says so.
6. **Instruction loading and steering.** #9366 names `RepoContext` instruction
   loading and injected steering. Today they are (d): the text is in the `chat`
   span's messages, but only when the run captures content. Is that enough, or
   do they need a content-free decision (which files, how many characters)?
7. **Log level.** #17716 reports that decision spans carry no log level, so
   level-based tail sampling drops traces where a guard or judge acted.
8. **Stale entries in the docs allowlist.** `_TELEMETRY_PENDING` in
   `tests/harness/test_docs_parity.py` points `ask_user` at #13153 and
   `spend_limits` at #14250, both merged, and both capabilities still lack the
   heading.
