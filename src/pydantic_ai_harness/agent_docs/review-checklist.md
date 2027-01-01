# Review Checklist

Use this before opening a PR or reviewing a capability change.
Verify that the PR links an issue.

## Product Fit

- The capability has a clear user or dogfooding need.
- The behavior belongs in harness, not Pydantic AI core.
- The public API is small and named around user concepts.
- The capability composes with relevant existing capabilities.

## Implementation

- Public exports are intentional.
- Every public capability class is lazily re-exported from the top-level
  `pydantic_ai_harness` package (`__all__` + `TYPE_CHECKING` + `__getattr__`;
  ACP/experimental excepted) — see `capability-authoring.md` "Capability
  Submodules And Exports".
- Private helpers stay private.
- Types are precise; new public signatures do not use `Any`.
- No casts are used to paper over type design.
- The implementation uses Pydantic AI hooks/toolsets instead of duplicating core
  runtime behavior.
- Multi-tenancy: one user's run can't see or use another user's data, credentials or state. See "Multi-tenancy and
  per-run scoping" in `src/pydantic_ai_harness/AGENTS.md` for each rule.
  - Options that can differ by user, tenant or conversation accept a `RunContext` callable, and a `None`, `""` or
    unexpected result fails closed.
  - Tenant identity comes from `ctx.deps`, not from model tool arguments or `ctx.conversation_id` alone.
  - Handles the model supplies are re-authorized on every call.
  - Cross-run state sits behind a protocol the user can back with a persistent store, accessed via
    `@durable_operation`. An in-memory default is fine; a process-local registry the user can't replace is not.
  - I/O goes through a `@durable_operation`, `ctx.workspace`, or the `get_tools()` and tool calls of an owned
    `MCPToolset` or `DynamicToolset`. It never happens in `__init__`, `for_run` or a `DynamicToolset` factory, or
    directly in a hook, an instruction function or a `FunctionToolset` tool.
- The change states what it emits to OpenTelemetry. A decision point an operator
  needs (a refusal, a budget stop, a rewritten history) carries a span from
  `ctx.instrumentation.record_decision` or `ctx.instrumentation.open_span`, not from
  `ctx.tracer` directly; emitting nothing is documented with its reason. See
  `capability-authoring.md` "Telemetry".
- The capability's README and its `docs/harness/` page each have a `## Telemetry`
  section that lists its spans, span attributes (and which are recorded only with
  `include_content`), decisions, `execute_tool` attributes, events and callbacks,
  and extra model or network calls, or says that it adds nothing and why. The
  section matches the code on `main`: it does not promise signals that do not
  exist. `tests/harness/test_docs_parity.py` fails a capability without the
  heading.
- Capability ordering is justified when present.
- Dependency changes are required, linked to an issue, and made through `uv`.
- A capability that adds heavy CI machinery (a Docker image, an external service
  with a secret, a large system binary, live network calls) scopes its expensive
  job to its own paths and keeps the aggregate check green when that job is
  skipped. See `capability-authoring.md` "CI And Dependency Footprint".

## Conformance

- The capability's `CASES` entry passes every area in
  [Capability Conformance](../../../agent_docs/capability-conformance.md), or
  carries an exemption with a reason you checked. A description saying the
  capability handles an area doesn't count.

## Executable Boundaries

Apply these checks when a change invokes a command/parser, process/container,
or network service, or changes CI:

- Trace user or model input through every transformation to the downstream
  parser. Verify guards against the syntax that parser accepts, including
  aliases, abbreviations, normalization, separators, and repeated options.
- Trace each created resource through readiness, use, and cleanup. Failed
  cleanup is reported, and tracked identity remains recoverable until cleanup
  succeeds.
- Trace each configurable address, endpoint, path, or credential with a
  non-default sentinel through provisioning, readiness, invocation, and
  teardown.
- Measure limits on the final value the caller receives, including framing,
  truncation markers, envelopes, and metadata.
- For each CI secret or write permission, trace event/ref -> checked-out code ->
  credential -> executable step. PR-controlled code must not receive repository
  or environment secrets; step-level scoping does not create that boundary.
  Check trusted and fork PR outcomes, including the aggregate required check.
- Starting from each conditional job's executed command, ensure its path filter
  includes the task-runner or script entry point and every dependency,
  configuration, image, and workflow input that can change execution.

Passing coverage alone is not evidence that these contracts hold. For
downstream-parser and external-runtime claims, run a focused reproduction and
retain the command and result as review evidence.

## Stale Or Pre-Merge PRs

Run these checks when adopting, rebasing, or re-reviewing a PR that was opened
well before now, or that is stacked on another open PR.

- Each Pydantic AI PR the change is stacked on has merged. Link it and its merge
  state.
- The touched surface has not drifted: re-check the capability, hook, and toolset
  signatures it depends on against current main, not against the state at fork
  time.
- Behavior the PR worked around because a primitive was missing is reconsidered
  if that primitive now exists in core.
- A flood of pyright or import errors right after merging main or rebasing is
  usually uninstalled extras, not a real regression. Re-sync with `make install`
  before treating the merge as broken; errors that name third-party types
  (`modal`, `openai`, ...) as unknown in files the PR did not touch are the tell.

## Issue References

Run these checks when a change adds a link to an open issue in a docs page, a
README, or source code.

- Comment on that issue in the same PR. A link from shipped text to an issue is
  one-directional: a reader who opens the issue later sees no sign that a
  released artifact documents it as forthcoming or depends on what it describes.
- State in the comment what now references the issue, and which constraint that
  reference imposes on whoever implements it. A bare backlink is not enough. The
  constraint is the part that reader would otherwise reconstruct from the docs
  page.
- Closing an issue in the same PR does not remove the requirement. The docs page
  outlives the close, and the qualifiers it carries are often recorded nowhere
  else.

## Tests

- Tests cover the public `Agent(..., capabilities=[...])` path where possible.
- Every `Agent` the capability constructs internally passes `name=` (the
  capability's snake_case name) and a test asserts it on the run span. See
  `capability-authoring.md` "Internal Agents Carry The Capability's Name".
- Lower-level tests cover lifecycle, schemas, retries, and metadata when needed.
- Error paths and important option combinations are covered.
- For a stateful capability, or one that overrides `for_run`, require a public
  `Agent` durability-composition test for every supported wrapper or an
  explicit, tested incompatibility. Mocked lifecycle tests alone do not
  establish state continuity across activity, process, or replay boundaries.
- For a capability with options that vary per run, a test runs one shared `Agent`
  concurrently across tenants (`asyncio.gather`).
- Relevant protocol-shaped output is snapshotted.
- **Harness cassettes are re-recorded on composition change.** When a packaged
  harness has a recorded end-to-end integration test that runs it against a real
  task (e.g. `tests/harness/researcher/test_researcher_integration.py`), any
  change to that harness's composition, defaults, or instructions
  re-records the cassette in the same PR
  (`uv run --env-file .env --no-sync pytest -p no:cacheprovider <test> --record-mode=rewrite`) —
  a green replay of a stale cassette proves nothing about the new definition.
- Run the local verification commands in `src/pydantic_ai_harness/AGENTS.md` before handoff.

## Docs

Read and apply [Docs Conventions](docs-conventions.md) before checking capability documentation.
That guide owns README/page/skill parity, runnable examples, page conventions, and blown-out harness compositions.

This is the last documentation gate before merge. Run the `docs-parity-reviewer`
skill (`.agents/skills/docs-parity-reviewer/SKILL.md`) on the change as the final
review step; treat its blocking findings as merge blockers.
