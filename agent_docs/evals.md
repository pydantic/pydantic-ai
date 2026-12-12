# Pydantic Evals

Read this before changing `pydantic_evals/`, `docs/evals.md`, `docs/evals/` or `tests/evals/`. Read it too before you rename a span, a span attribute or a `gen_ai.*` attribute in `pydantic_ai` instrumentation, or change `pydantic_ai/_spec.py`: evals reads both. For the graph runner see [Pydantic Graph](graph.md).

last checked: 2026-12-10 @ 345d481e29f343dc7f6900030d234345a0011cf2

## What the area is for

`pydantic-evals` scores a task, any sync or async function, against cases. It has two modes that share one `Evaluator` type:

- **Offline:** `Dataset.evaluate()` runs every case, runs the evaluators, and returns an `EvaluationReport`. Each run is one experiment in Logfire.
- **Online:** the `evaluate()` decorator in `online.py` and the `OnlineEvaluation` capability in `online_capability.py` sample live calls and run evaluators in the background.

Logfire is the hosted backend for both. It reads what this package emits through OpenTelemetry, so the emitted names are a wire format.

## How it's built

- **`dataset.py`** holds `Case`, `Dataset`, the run loop (`_run_task_and_evaluators`, `_run_task`) and the file format (`from_file`, `to_file`, `model_json_schema_with_evaluators`).
- **`evaluators/`** holds the `Evaluator` base (`evaluator.py`, `_base.py`), the runner (`_run_evaluator.py`), and the built-ins: `common.py` (including `LLMJudge`, `StructuredJudge` and `GEval`), `agentic.py`, `report_common.py`. The `judge_*` helpers are in `llm_as_a_judge.py`. `DEFAULT_EVALUATORS` and `DEFAULT_REPORT_EVALUATORS` are the registries a dataset file loads from.
- **The spec loader is shared.** `EvaluatorSpec` is `pydantic_ai._spec.NamedSpec`. `build_registry`, `load_from_registry` and `build_schema_types` in `pydantic_ai/_spec.py` also load `AgentSpec`. A change there changes dataset files.
- **`otel/`** captures the spans a task emits into a `SpanTree`, through an in-memory exporter keyed by context. Without `opentelemetry-sdk` or a compatible tracer provider, `EvaluatorContext.span_tree` raises `SpanTreeRecordingError`.
- **`_task_run.py`** holds the current `TaskRun` in a `ContextVar`, where `set_eval_attribute` and `increment_eval_metric` (`dataset.py`) record, and derives `requests`, `cost` and token metrics from the task's spans.
- **`_otel_emit.py`** emits online results as `gen_ai.evaluation.result` log events. **`_ci_provenance.py`** adds `vcs.*` and `cicd.*` attributes to the experiment span.
- **`_online.py`** is the dispatch core both online entry points share: sampling, sinks, concurrency limits, background tasks and threads.
- **`reporting/`** renders reports with Rich and computes averages and diffs.
- **Judges are agents.** Each judge helper in `llm_as_a_judge.py` runs a module-level `Agent`. The model is the evaluator's `model`, else the process-wide default set by `set_default_judge_model()`.

## Invariants and decided rules

Each rule names its source. A PR that changes one changes documented behavior and needs the bar of an API change.

### Telemetry is a wire format

- Offline spans use the instrumentation scope `pydantic-evals` and these span names: `evaluate {name}`, `case: {case_name}`, `execute {task}`, `evaluator: {evaluator_name}`, `report_evaluator: {evaluator_name}`. Existing Logfire queries filter on span names, so change only the message template, as the `_span_name=` argument in `run_evaluator` does. (#10290, [docs/evals/how-to/logfire-integration.md](../docs/evals/how-to/logfire-integration.md#span-reference))
- The version policy lets these attributes change in a minor release. A PR that renames, removes or retypes one still updates the docs that list it in the same PR. ([docs/version-policy.md](../docs/version-policy.md))
- Online results are `gen_ai.evaluation.result` events. A `bool` is `score.value` 1.0 or 0.0 with `score.label` `pass` or `fail`; `logfire.scorer.score_type` tells the three result types apart. Logfire's hosted scorers write the same names, so one query reads both. (#10293)
- Baggage never overrides an event attribute. Keys under `gen_ai.evaluation.`, `logfire.scorer.` and `error.type` are dropped, and each record is emitted with baggage cleared from its context. (#14076, #14293)
- CI provenance never runs `git`, never raises, and runs only when the experiment span is recording, in a worker thread. On `pull_request_target` it drops the head commit and branch. (#10294)
- Evals reads `pydantic_ai` spans by name: `gen_ai.request.model`, `gen_ai.operation.name == 'chat'`, `gen_ai.usage.*`, `gen_ai.usage.details.*`, `operation.cost`, `gen_ai.tool.name`, the tool span names of instrumentation v2 and v3+, the tool arguments (`gen_ai.tool.call.arguments`, `tool_arguments` in v2), `logfire.msg` and the v2 span name for output functions, and `pydantic_ai.tool.deferral.name`. `_task_run.extract_span_tree_metrics` and `evaluators/agentic.py` hold these as string literals on purpose, to work across instrumentation versions. Keep the old names readable when you add a new one. (comment above `_GEN_AI_TOOL_NAME_ATTR` in `evaluators/agentic.py`)

### Dataset files

- `to_file()` never writes a file that `from_file()` cannot load. When an evaluator cannot be saved unambiguously, `to_file()` raises. (#10425, #8529)
- The writer, the loader and the JSON schema agree on every form of every built-in evaluator. `tests/evals/test_spec_conformance.py` enforces it, with the exceptions it lists in `KNOWN_UNWRITABLE` (#13979). (#13982, #13332, #13423)
- An evaluator class is a `@dataclass`. Its `init=False` fields stay out of files and schemas. Keyword-only parameters are saved by name. (#13355, #13332)
- A function evaluator is an instance of `FunctionEvaluator`, saved under the function's name. Only a plain `def` can be saved. (#10292, #10425)
- No evaluator runs code from a dataset file. The `Python` evaluator was removed for that reason, and YAML loads with `yaml.safe_load`. (#2808)
- An entry that never loaded, or loaded a mistyped value, may stop validating against the schema without a compatibility label. A file that loaded keeps loading. (#13453)

### Run semantics

- A task exception or a lifecycle `setup` or `prepare_context` exception makes a `ReportCaseFailure`. An evaluator exception makes an `EvaluatorFailure` on the case and does not fail the case. A `teardown` exception propagates out of `evaluate()` inside an `ExceptionGroup`. (`_run_task_and_evaluators`)
- `task_timeout` bounds each attempt of the task only, inside `retry_task`. A `TimeoutError` the task raises itself passes through unchanged. (#10291)
- Any awaitable an `evaluate` method returns is awaited, not only a coroutine. (#13441)
- With `repeat`, each run is its own case named `name [i/n]` and carries `source_case_name`. (`Dataset._build_tasks_to_run`)

### Judges

- The default judge model is the `_default_model` string in `llm_as_a_judge.py`.
- A judge model whose profile sets `supports_text_output=False` returns a verdict without a reason from `LLMJudge` and `GEval`. `judge_output`, `judge_input_output`, `judge_input_output_expected`, `judge_output_expected` and `judge_g_eval` raise `UserError` for it; `judge_questions` runs on it. (#8480, #8529)
- When judged content already contains a section tag, the prompt numbers its own tags. (#15695)
- Typed questions and classification go through `StructuredJudge`. (#8529)

### Online evaluation

- Every `OnlineEvaluation` capability on an agent evaluates the run, not only the outermost. (#11663)
- Under durable execution the evaluators are dispatched once per run, inside one `@durable_operation`, and the capability needs an explicit `id`. (#11577)

### Package boundary

- `pydantic-evals` requires `pydantic-ai-slim` at the same version and `opentelemetry-api>=1.37.0`. `opentelemetry-sdk`, `logfire` and `sniffio` are optional: guard their imports. (#15772, #9620)

## Known failure classes

A PR in the area says which of these it could touch.

- **Dataset file round trips break** (writer, loader and schema disagree, or one fails on a valid file), the largest class: #13332, #13355, #13423, #13453, #13494, #14773, #12780, #11254, #8317.
- **Online dispatch and event emission:** #11577, #11663, #14076, #14293, #15772.
- **Numeric edge cases in reports and metrics** (inf, NaN, sign, empty reports): #8852, #7497, #13372.
- **User content read as structure:** #9544 (Rich markup), #15695 (judge section tags).
- **Evaluators that need a span tree or metrics:** #7070, #16361.
- **Pathological JSON in tool arguments and span attributes:** #13952, #14422, #15671.
- **Awaitables and event loops:** #13441, #12540.

## Guardrail tests

- Spec forms, schema and loader: `tests/evals/test_spec_conformance.py`, `tests/evals/test_keyword_only_serialization.py`, `tests/evals/test_evaluator_spec.py`.
- File round trips: `tests/evals/test_dataset.py::test_serialization_to_yaml`, `::test_serialization_to_json`, `::test_from_file_roundtrip_with_utf8_bom`, `::test_to_file_roundtrip_duration_evaluators`.
- Experiment and case spans: `tests/evals/test_dataset.py::test_evaluate_async_logfire`, `::test_genai_attribute_collection`, `::test_task_timeout_recorded_on_spans`.
- CI provenance: `tests/evals/test_experiment_provenance.py`.
- Online events and baggage: `tests/evals/test_otel_emit.py`.
- Online dispatch: `tests/evals/test_online.py`, `tests/evals/test_online_capability.py`.
- Lifecycle and timeouts: `tests/evals/test_dataset.py::test_lifecycle_teardown_exception_propagates`, `::test_lifecycle_setup_failure_produces_case_failure_and_calls_teardown`, `::test_task_timeout_applies_to_each_retry_attempt`.
- Judges: `tests/evals/test_llm_as_a_judge.py`, and `tests/evals/test_typesafe_judges.py` with its cassettes.
- Span tree and agentic evaluators: `tests/evals/test_otel.py`, `tests/evals/test_agentic_evaluators.py`, `tests/evals/test_span_based_docs_examples.py`.

No test fails when `pydantic_ai` instrumentation renames an attribute that evals reads, unless an evals test runs a real instrumented agent over it. Check that rule by reading the diff.

## This check

A reviewer of a PR that touches the area verifies:

1. **Emitted names.** No span name, scope, event name or attribute that `dataset.py`, `evaluators/_run_evaluator.py`, `_ci_provenance.py` or `_otel_emit.py` emits changed, or the PR updates [the span reference](../docs/evals/how-to/logfire-integration.md#span-reference), the [CI provenance](../docs/evals/how-to/logfire-integration.md#ci-provenance) table or [the event reference](../docs/evals/online-evaluation.md#default-otel-event-emission).
2. **Read names.** A PR that changes `pydantic_ai` instrumentation keeps every attribute and span name listed under "Telemetry is a wire format" readable by `extract_span_tree_metrics` and `evaluators/agentic.py`.
3. **Round trip.** A new or changed evaluator parameter loads from every form the schema publishes, saves back to the same form, and passes `tests/evals/test_spec_conformance.py`, which covers every class in the two registries. A new built-in evaluator is in `DEFAULT_EVALUATORS` or `DEFAULT_REPORT_EVALUATORS`, in `evaluators/__init__.py`, and in `docs/evals/evaluators/`.
4. **No code from files.** Nothing new evaluates, imports or formats a string taken from a dataset file.
5. **Failure routing.** A new failure lands where the rules above say: case failure, evaluator failure, or raised. It is recorded on the span the span reference names.
6. **Both modes.** A change to `Evaluator`, `EvaluatorContext` or `run_evaluator` works under `Dataset.evaluate()` and under online evaluation, where there may be no span tree, no expected output and no case name.
7. **No SDK.** New code under `otel/` or code that touches spans still imports with only `opentelemetry-api` installed.
8. **Concurrency.** Cases run concurrently in one task group. New per-case state lives in the case's own objects or a `ContextVar`, not in a module global. Background online work is tracked so `wait_for_evaluations()` sees it.
9. **Durable online evaluation.** A change to `OnlineEvaluation` keeps one dispatch per durable run, and follows [durable_exec/AGENTS.md](../pydantic_ai_slim/pydantic_ai/durable_exec/AGENTS.md) when a definition in `scripts/durable_exec_contract.json` changes.
10. **Numbers.** New report math handles an empty report, a single case, NaN, inf and a zero denominator, with a test for each it can meet.
11. **Judge prompts and models.** A judge prompt change keeps text content from closing or reopening a section: the tag numbering in `_section_tag_suffix` still covers every string in the input, output and expected-output sections. No model name changes as a side effect.
12. **Docs.** A user-visible change updates the page under `docs/evals/`, and this file when a rule above moves.
13. **Related work.** A PR that adds or changes public API names the open PRs, issues and features that touch the same concept, found by searching its API words, or says none were found and where it searched. Flag a proposal that adds a second way to do what an existing evaluator, report method, Logfire hosted scorer or open PR already does.

## Needs a human

- New public API: a new evaluator, a new `Dataset.evaluate()` keyword, a new field on `EvaluationReport`, `ReportCase` or `EvaluatorContext`, a new entry point such as a pytest plugin.
- Any change to the default judge model or to a judge's default prompt.
- A new emitted attribute namespace, a new event name, or a change to how a result maps to `score.value` and `score.label`.
- A new dataset file form, or a change that stops a loadable file from loading.
- A new runtime dependency or a raised floor.
- Anything that sets up Logfire or a tracer provider for the user.
- A change to sampling defaults or to what online evaluation records from a run.

## Canary rule

In `_otel_emit.py`, every fixed attribute name an event writes is a module constant named `_ATTR_*`. A PR that writes an attribute there with an inline string literal breaks this rule; a reviewer who read this file flags it.
