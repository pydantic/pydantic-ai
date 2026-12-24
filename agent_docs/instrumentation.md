# Instrumentation

Read this before changing what a run exports to OpenTelemetry: `_instrumentation.py`, `_telemetry.py`, `capabilities/instrumentation.py`, `models/instrumented.py`, `_otel_messages.py`, `_durable_replay.py`, `_usage_attribution.py`, `_cache_health.py`, the tracing fields of `_run_context.py`, `RequestUsage.opentelemetry_attributes()` in `usage.py`, `telemetry_namespace` in `capabilities/abstract.py`, and the siblings that follow the same rules: `embeddings/instrumented.py`, `images/instrumented.py`, `realtime/_instrumentation.py`, the content-policy parts of `durable_exec/_base.py` and `durable_exec/_run_context.py`, and the workspace spans in `workspaces/workspace.py`. The `PR Review Checks` telemetry check triggers on the core of these files, and on `durable_exec/` and `workspaces/workspace.py` only when the diff touches telemetry tokens (its `paths` and `token_paths` in `.github/scripts/pr_review_checks.py`). User docs: [docs/logfire.md](../docs/logfire.md), [docs/capabilities/instrumentation.md](../docs/capabilities/instrumentation.md), [docs/capabilities/custom.md#tracing](../docs/capabilities/custom.md#tracing), [docs/realtime/observability.md](../docs/realtime/observability.md). For the loop the spans describe see [Agent Loop, Run and Output](agent-loop.md); for harness capability spans see `src/pydantic_ai_harness/AGENTS.md` ("Telemetry").

last checked: 2026-12-18 @ ef56eb867adec3911e8531b0e97a177f462e1520

## What the area is for

A run's trace says what the run did, in OpenTelemetry GenAI semantic conventions where they exist: which agent ran, which requests it made to which model with which messages, which tools it called with which arguments and results, what that cost, and why it failed. Users read it in Logfire or any OTel backend. The trace observes the run; it never changes what the run does, and with content off it carries no prompt, tool or model text at all.

## How it's built

- **Turning it on.** `Instrumentation` is a capability (`capabilities/instrumentation.py`, `id='instrumentation'`, ordered outermost). Users add it to `capabilities=`, set `agent.instrument`, or call `Agent.instrument_all()` (an implicit one per run); `logfire.instrument_pydantic_ai()` calls the latter. An explicit capability wins, and `RunContext.tracer`, `trace_include_content` and `instrumentation_version` follow the one that actually instruments the run (#8706). `InstrumentedModel` (`models/instrumented.py`) still wraps a model directly (the Logfire SDK uses it, #5427); it shares the `chat` span builder.
- **Span tree.**
  - `wrap_run` opens `invoke_agent {agent_name}` (v2: `agent run`), sets baggage (`gen_ai.agent.name`, `gen_ai.agent.call.id`, `gen_ai.conversation.id`) that child spans copy, binds the run span, and credits usage through `_usage_attribution`. At the end it records the messages, `pydantic_ai.new_message_index`, system instructions, the final result (content only), run metadata and `gen_ai.aggregated_usage.*`.
  - `wrap_model_request` opens `chat {model}` through `open_model_request_span` (`_instrumentation.py`), the one builder `InstrumentedModel.request` / `request_stream` also use (#5429). Request attributes are written at the model-call boundary, so they describe the request after every hook ran.
  - `wrap_tool_execute` opens `execute_tool {tool}` (v2: `running tool`) and binds it for `annotate_tool_call`; `wrap_output_process` opens one only when an output function runs; `on_tool_validate_error` opens an error `execute_tool` span with `pydantic_ai.tool.failure_stage='validation'`.
  - A call a tool or hook makes on the run's workspace opens `workspace {operation}` in `_traced` (`workspaces/workspace.py`), on the tracer of `get_current_run_context()` through `open_core_span` (`_telemetry.py`). It decorates each `Workspace` operation, and `Workspace.__init_subclass__` applies it to every coroutine override a subclass defines, so the outermost layer the caller reached opens the span, before a wrapper's override runs. `_IN_TRACED_CALL` keeps the calls it makes in turn (inner layers, a `move`'s checks, a sandbox's `cwd` check and probes) from opening more. Paths and the command are content, taken from the outermost call's arguments, so a command a wrapper rewrites (bubblewrap puts `env` values in its argv) is never recorded, and `env` never is. `DurableWorkspace` opts out with `_traces_own_calls = False`: its calls are traced in the durable unit that runs them.
  - A realtime session owns its own spans (`realtime/_instrumentation.py`); `wrap_run` does nothing there.
- **Versions.** `InstrumentationSettings.version` is `2`-`6`, default `DEFAULT_INSTRUMENTATION_VERSION = 5` (`_instrumentation.py`); 2-4 warn as deprecated, 6 is opt-in. Version 1 and the event mode were removed in V2 ([docs/migration.md](../docs/migration.md)): messages are span attributes only. `InstrumentationNames.for_version` holds the per-version span and attribute names.
- **Content.** `include_content` (prompts, completions, tool arguments and results, instructions, exception messages, status descriptions) and `include_binary_content` (default `True` both), plus `include_model_request_parameters`, `include_message_history` and `span_metadata_keys`. A `ContentPolicy` in `include_content_ctx`, tagged with the span it belongs to, carries the decision to every place that writes content.
- **Capability spans.** `RunContext.instrumentation` returns a `RunInstrumentation` (`_telemetry.py`): `open_span` (with `parent=` and `link_tool_call=`, and `SpanReference` for `run_span` / `tool_call_span`, #17187), `record_decision`, `annotate_tool_call`. Every span is stamped with `pydantic_ai.capability.id` and `.namespace`, and keys are checked against the capability's `telemetry_namespace` (#13150).
- **Durable engines.** Every span goes through `_durable_replay`'s `start_as_current_span`, so replayed work isn't exported twice (#12756); a durable unit records content only if the run and the worker both allow it (#14312).

## Invariants and decided rules

Each rule names its source. A PR that changes one changes documented behavior and needs the same bar as an API change.

### Content

- `include_content=False` is a promise about the whole exported trace: span names, attributes, events and status descriptions, not a list of attributes. The content sweep enforces it channel by channel (`tests/test_instrumentation_content_redaction.py`, #8419, #8428).
- Every parameter of a run or realtime entry point is classified in the sweep's `ENTRY_POINT_PARAMETERS` (swept, not exported, exported by design, or not content); a new parameter fails until classified (#13972).
- With content off, an exception records only `exception.type` and `exception.escaped`, and the ERROR status gets no description. Core spans open with `record_exception=False` and record errors through `record_exception` / `set_error_status` (#8403, #8408, #8419).
- Names, ids, counts, sizes and outcomes are always recorded; message text, tool arguments and results, paths and anything the model wrote are recorded only with `include_content` (#11547). Recorded whatever `include_content` says, by decision: provider request ids (#15512), `pydantic_ai.approval.answered_by` (#15968), `span_metadata_keys` values (#15969).
- The content policy fails closed: a policy for another span, a missing one or a stale one means no content (`span_include_content`, `open_request_policy`, #8428). Restores use a plain `set`, not `reset(token)`, because a span can end in another `Context` (#6572).
- `include_binary_content=False` holds at every serialization sink through `redact_binary_content`, keeping media type and metadata; it doesn't reach inside user-defined types (#7131, #15306, #14043; `InstrumentationSettings` docstring).
- Withheld tools never appear in `gen_ai.tool.definitions` (`build_tool_definitions`); URL-derived MCP server ids are masked, explicit ids are kept (`mcp_telemetry_url_ids`).
- Each OTel text part records its part's provenance as flat keys (`_ProvenanceTextPart` in `messages.py`, kept out of `_otel_messages.py`): state, data capability part, system prompt and compaction keys, recorded whatever `include_content` says, except `state_key`, which can be a path, `source_author`, which can be a model-chosen sub-agent name, and `compaction_metadata_keys`, which a client can set (#19928). The `capability_id` of a statement or data part from a capability the run lacks is withheld on the run span and on a `chat` span that records the stored history, such as `FallbackModel`'s (`unowned_part_capability_ids`).
- Incoming baggage can't set `pydantic_ai.root_conversation_id` (#14664). A span attribute labels telemetry; it doesn't prove who produced it ([THREAT_MODEL.md](../THREAT_MODEL.md), "Telemetry and secrets").

### Names, values and versions

- A changed value on telemetry already emitted ships behind a new, non-default version; additive changes go to every version; the default version moves only at a major (#7582, following #4661 and #4219; `TODO(v3)` in `models/instrumented.py`).
- A renamed attribute keeps the old name, marked deprecated, until a major (#15453).
- A `gen_ai.*` name is used only once it's in a released semantic-conventions package (#16194 added `gen_ai.usage.reasoning.output_tokens` from 0.66b2 and deferred `gen_ai.request.reasoning.level`, #6559). `_otel_*.py` modules implement only spec-defined features ([pydantic_ai/AGENTS.md](../pydantic_ai_slim/pydantic_ai/AGENTS.md)).
- What semconv doesn't name goes under `pydantic_ai.` (or stays one of the legacy bare keys). A capability's keys must start with its namespace or a standard OTel prefix, else `UserError`; third-party namespaces can't claim `pydantic_ai` or an OTel registry root (`_check_keys`, `RESERVED_NAMESPACE_ROOTS`, #13150).
- Prefer an attribute on an existing span over a new span; add a span only for uncovered work that takes time, and an event only when neither fits (#11547).
- Usage is never double counted: `gen_ai.usage.details.*` never repeats a first-class count (#6244) and keeps zeros (#6796); reasoning tokens are part of output tokens (#16194); the run span reports the run's own usage, not the caller's `usage=` or a delegate's (#8417, #8456, #8689), under `gen_ai.aggregated_usage.*` by default (#4277).
- Every `logfire.json_schema` property a span declares is set, unless exempted in `SPAN_SCHEMA_EXEMPTIONS` (#8295; the `tests/span_schema.py` plugin runs on every test).

### Errors and control flow

- Deferrals, approvals, skips, `RetryModelRequest` and a durable engine's suspension (an error in its `control_flow_error_types`) are control flow, not errors: the span status stays unset (#4661 from version 5; `pydantic_ai.control_flow` on `ctx.instrumentation` spans, #13150; #18786 at every version, on the tool, agent-run, model-request and `ctx.instrumentation` spans). `ModelRetry` and `ToolFailed` are errors. Except in the cases tracked in #19624 (AWS Lambda streamed teardown) and #19701 (a nested run with no durability capability of its own).
- Validation failures are observe-only: the validation span opens only after every other capability declined to recover, the same error is re-raised, and a recovered validation emits no span (#6601).
- A failed `FallbackModel` request's span names the model that failed, not the `fallback:` wrapper (#7018).

### Behavior and lifecycle

- Instrumentation never changes a run's outcome: hooks re-raise the original exception, `record_exception` returns early on a non-recording span so a bad `__str__` can't replace the error, and a failure inside the telemetry itself must not crash the run (#16271).
- Nothing is serialized for a span that isn't recording; only names and metric inputs are computed (#13813).
- Framework code never mutates a history message in place after it may have been serialized: the per-run `MessageJsonCache` relies on it, and a user's in-place mutation warns `MessageHistoryMutatedWarning` (#6635).
- `RunContext.instrumentation` is for capabilities: a context that isn't a capability's own raises `UserError`, so application code uses `logfire.span` or its own tracer (#13150). `annotate_tool_call` writes only to the bound `execute_tool` span of the same run and tool call (#13150, #17187).
- Don't record from `for_run`: tracing settings aren't final there (`RunInstrumentation` docstring, #8706).

### Reading a run trace

- Check what the run actually used. `pydantic_ai.capabilities` and `pydantic_ai.toolsets` on the agent span include dynamically resolved classes. Test a dynamic factory whose result differs from its registration (#11495).
- With content enabled, compare `gen_ai.system_instructions` to the model's instruction order. Each text part has a corresponding entry in `pydantic_ai.instructions` at the same index. Joining the text before testing can hide incorrect attribution (#16182).
- Parse `pydantic_ai.all_messages` as an array of OpenTelemetry messages with `role` and `parts`, not as `all_messages_json()` output. Test `tool_call.arguments` as both an object and a JSON string: the provider determines which one the span contains (#14659).

## Known failure classes

Past bugs cluster in these classes. A PR in the area should say which ones it could touch.

- **Content leaking with `include_content=False`**, the largest class: #2206, #7357, #8403, #8408, #8419, #8428, #11668, #14294, #14312, #16185.
- **Binary content leaking with `include_binary_content=False`**: #1739, #7131, #7273, #15306, #14043.
- **Usage and cost counted twice or wrong**: #6244, #6796, #13025, #8417, #8456, #8689, #9389, #12756, #4277, #14664.
- **Wrong or missing attributes on streaming and error paths**: #1147, #3170, #15203, #15209, #14608, #5487, #1740, #3131, #10911, #11772, #15547.
- **Error vs. control-flow status**: #4661, #6601, #7018, #18786.
- **Context lost across tasks, streams and durable engines**: #6572, #8428, #3224, #2545, #1527, #8706, #10199, #5422, #12756, #7006, #9698.
- **Serialization cost**: #6635, #6073, #13813, #16778, #16271.
- **Declared but never exported**: #8295.

## Guardrail tests

- Content sweep: `tests/test_instrumentation_content_redaction.py` (`::test_no_content_reaches_telemetry_on_a_successful_run` and its siblings for history, tool failures, provider errors, fallback refresh, unserializable request parameters, realtime and the `ctx` helpers), `::test_every_entry_point_parameter_is_classified`, `::test_a_content_policy_from_another_span_is_not_trusted`, `::test_only_url_derived_mcp_ids_are_masked`.
- Exceptions follow content: `tests/test_logfire.py::test_exception_events_honor_include_content`, `::test_model_request_exception_events_honor_include_content`, `tests/realtime/test_instrumentation.py::test_error_events_honor_include_content`.
- Binary content: `tests/test_include_binary_content.py`.
- Versions: `tests/models/test_instrumented.py::test_instrumentation_settings_warns_for_deprecated_versions`, `::test_instrumentation_settings_rejects_removed_version`, `::test_request_part_renders_as_classified`, `::test_response_part_renders_as_classified`.
- Control flow and validation: `tests/test_logfire.py::test_deferral_call_deferred_v5`, `::test_deferral_model_retry_still_errors_v5`, `::test_tool_argument_validation_failure_emits_span`, `::test_recovered_tool_validation_emits_no_error_span`; `tests/test_telemetry.py::test_a_deferral_skip_or_retry_is_not_an_error`, `::test_a_cancellation_is_not_an_error`; durable suspension: `tests/harness/pgtask/test_pgtask.py::TestDurableSleep::test_a_suspending_attempt_is_not_an_error`, `tests/harness/pgtask/test_pgtask.py::TestDurableSleep::test_the_chat_span_of_a_polling_wait_is_not_an_error`, `tests/harness/pgtask/test_pgtask.py::TestDurableSleep::test_the_chat_span_of_a_streamed_polling_wait_is_not_an_error`, `tests/harness/pgtask/test_pgtask.py::TestDurableSleep::test_the_chat_span_of_a_streamed_retry_after_wait_is_not_an_error`, `tests/harness/pgtask/test_pgtask.py::TestDurableSleep::test_a_capability_span_around_a_suspending_tool_is_not_an_error`, `tests/harness/absurd/test_absurd.py::TestDurableSleep::test_a_suspending_attempt_is_not_an_error`, `tests/harness/absurd/test_absurd.py::TestDurableSleep::test_the_chat_span_of_a_streamed_polling_wait_is_not_an_error`, `tests/harness/aws_lambda/test_aws_lambda.py::TestReplayTelemetry::test_a_suspending_attempt_is_not_an_error`.
- Usage: `tests/test_logfire.py::test_run_span_reports_the_runs_own_usage_not_the_conversations`, `::test_run_span_excludes_an_uninstrumented_delegates_usage`, `::test_root_conversation_id_ignores_incoming_baggage`; `tests/test_usage_attribution.py`.
- Capability spans: `tests/test_telemetry.py` (`::test_application_code_gets_a_user_error`, `::test_a_key_outside_the_namespace_raises`, `::test_content_is_left_out_without_include_content`).
- Durable: `tests/durable_exec/temporal/test_durability_tools.py::test_a_tool_activity_records_content_only_if_the_worker_allows_it`, `tests/durable_exec/test_replay_telemetry.py`.
- Cost and lifecycle: `tests/test_logfire.py::test_model_request_attributes_are_not_serialized_when_span_is_not_recording`, `::test_history_mutation_in_errored_run_does_not_displace_the_run_error`.
- Span schema: the `tests/span_schema.py` plugin, and `tests/test_span_schema.py::test_a_declared_property_the_span_leaves_out_fails_its_test`.
- A refactor of the area leaves spans unchanged, checked with `tests/refactor_capture.py` ([tests/AGENTS.md](../tests/AGENTS.md)).

## This check

A reviewer of a PR that touches the area verifies:

1. **Content.** Every new attribute, event or status description that can quote run data (messages, tool arguments or results, instructions, settings, paths, errors) is gated on the span's content policy, and the content sweep covers the new channel. Anything recorded regardless of content is an id, count, size, name or outcome, and the PR says why.
2. **Names.** New keys are released semconv names (the PR cites the semconv version) or start with `pydantic_ai.`; no new bare key. A rename keeps the old key, deprecated.
3. **Versions.** A change to a value already emitted is behind a new, non-default version, with a test per version that differs.
4. **Errors.** Control flow (deferral, approval, skip, retry request, cancellation, a durable engine's suspension) leaves the status unset; real errors record only the exception type with content off.
5. **Behavior.** With a recording tracer, a `NoOpTracer` and no instrumentation, the run returns the same result and raises the same error. Nothing is serialized for a span that isn't recording.
6. **Usage.** New usage or cost attributes don't double count across the run span and its `chat` spans, or across a delegate's run.
7. **All paths.** The change holds for `run()`, `run_stream()`, `InstrumentedModel` without an agent, realtime sessions and durable units, or the PR says which it doesn't apply to and why.
8. **Snapshots.** Span snapshots changed only where the PR meant them to; an unrelated snapshot change is a bug.
9. **Docs.** User-visible attributes are documented in [docs/logfire.md](../docs/logfire.md); this file changes when a rule above moves.
10. **Related work.** A new attribute, span or flag names the open PRs and issues that touch the same concept, found by searching its attribute words, or says none were found and what was searched. Flag a proposal that duplicates one, such as a second attribute for the same fact.

## Needs a human or the expert

- A new namespace or root under `pydantic_ai.*`, a non-semconv key under `gen_ai.*` (like `gen_ai.aggregated_usage.*`), or a new bare key. Which namespace new non-semconv attributes default to is an open question (#16898).
- Adopting a semconv name not yet released, or retiring an emitted attribute.
- A default `version` bump, a new version, or removing old ones. [docs/version-policy.md](../docs/version-policy.md) allows changing span attributes in a minor release, while practice (#7582) waits for a major: a maintainer settles which governs.
- A new content flag on `InstrumentationSettings`, or recording something new regardless of `include_content` (an identity, a governance attribute, instruction provenance).
- Changing what counts as an error on core spans.
- A new span type in core, or a new public `RunInstrumentation` method or argument.
- Anything that touches [THREAT_MODEL.md](../THREAT_MODEL.md) "Telemetry and secrets": a new export channel, a baggage-derived attribute, credentials in telemetry.

## Canary rule

Every attribute key a PR adds in the area's files starts with `gen_ai.` (a released semconv name, version cited in the PR), `pydantic_ai.`, or a standard OpenTelemetry prefix (`error.`, `exception.`, `server.`, `url.`, `http.`, `user.`); `logfire.` keys are only Logfire's own. A PR that adds a new bare key breaks this rule; a reviewer who read this file flags it.
