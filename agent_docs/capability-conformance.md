# Capability Conformance

> What every capability, in Pydantic AI core and Pydantic AI Harness, must satisfy before it ships

**When to check**: Whenever you add a capability, change what an existing one contributes (tools, tool hooks, instructions, parts it enqueues, a workspace), or review a PR that does

A capability is conformant when its entry in `CASES` (`tests/capability_cases.py` for core, `tests/harness/capability_cases.py` for Pydantic AI Harness) passes every contract of each area below, or carries an exemption with a reason a reviewer can check. `test_every_capability_has_a_case` fails until a new capability has an entry, so every area reaches it without anyone listing it. A box is ticked by a passing contract or a reasoned `Exempt`, never by prose: a PR description or a comment saying a capability "handles" an area doesn't count.

Each area says what it requires and how the suite checks it. Contracts are `Contract(applies, exempt)` entries in `CONTRACTS`, run by `tests/harness/test_capability_contracts.py` or by the module an area names; an exempt case must still break its contract, so fixing the capability fails the suite until the exemption is removed. Link an exemption that records a bug to the issue that tracks it.

The contracts are numbered C0, C1, … as this checklist assigns them, not in the order they land, and an area with contracts of its own numbers them under its letter, as Durable execution's D1. C1–C5 are planned and work toward [#13118](https://github.com/pydantic/pydantic-ai/issues/13118): no capability content below `'operator'` reaches the model in system voice.

## Coverage

**Requirements**

- A capability that contributes a toolset, a wrapper toolset or a tool hook (`before_tool_validate` through `on_tool_execute_error`) declares `calls`: tool calls that run its tools offline. Every contract that runs a capability's tools applies only to a case with `calls`, so without them those contracts pass vacuously. Write them in the package's public `CALLS` (`pydantic_ai.capabilities.conformance` or `pydantic_ai_harness.conformance`), which third-party durable engines run, and refer to them from the case with `Calls.of(CALLS[name])`; only calls that need a stand-in from the tests are written in `CASES`.
- A capability whose tools can't run offline carries an exemption saying why, such as `'needs a sandbox backend: …'`. A case that could have `calls` but doesn't yet is exempt with a reason that starts with `PENDING_CALLS`.

**How it's tested**

- `DECLARES_CALLS` (C0) builds every buildable public case and checks it: `test_a_capability_that_runs_with_tools_declares_calls`. A capability made of others is checked through its parts.
- `test_pending_calls_backfill` pins how many cases are still pending. A PR that writes a case's `calls` removes its exemption and lowers the count; a new capability doesn't add a pending one.
- For a capability whose hooks run around other tools' calls, `with_echo` builds it beside an `echo` tool, and `ECHO` calls it. A capability other tools run through, such as `CodeMode` or `ToolBridge`, routes a call to `echo` through its own tools.
- A case whose calls launch a Python interpreter, such as `IPythonCodeMode`'s kernel, says why in its case's `launches_python`, which marks the tests that run them `subprocess`.

## Prompt cache

**Requirements**

- Every request a capability sends repeats the earlier one as a prefix: it appends to history and never rewrites what an earlier request sent, its instructions are addressable, and the same history projects to the same bytes. The rules are in [Message History & Prompt Caching](message-history-and-caching.md).
- Two of a capability on one agent mean what its `combine` policy says, and stating one configuration twice reaches the model the same as stating it once. The capability decides that policy explicitly: a default `id` when two are one configuration (fixed tool names, or one run-wide policy), so they merge, and none when they compose; see [Deciding What Two Of It Mean](../src/pydantic_ai_harness/agent_docs/capability-authoring.md#deciding-what-two-of-it-mean).

**How it's tested**

- `tests/test_history_append_only.py` and `tests/harness/test_history_append_only.py` run every buildable case through a scripted conversation on each provider adapter. A capability that keeps state the conversation should change gets a `SCENARIOS` entry; a prefix move that is a bug goes in `KNOWN`, linked to its issue, and one that is documented behavior (compaction, a request-only tail) goes in `ALLOWED`, which pins how far it may move. A case whose `calls` rewrite history by design sets `moves_cache_prefix` (on the test-side `Calls`, until #14376 lands and it moves to `CapabilityCase`).
- `DEFAULT_ID_MATCHES_COMBINE` checks every case's class, the unbuildable and private ones included: under `Combines` or `Narrows` it declares a default `id`, under `Anonymous`, `Collides` or `Rejected` none, and a new policy fails until it is classified: `test_a_default_id_matches_the_combine_policy`.
- `tests/test_capability_combine.py` and its Harness twin check that each case combines the way its `combine` policy says; `COMBINE_FIXED_POINT` checks that a configuration stated twice is stated once.

## Voice and authority

**Requirements**

- Every model-visible text a capability produces carries its source: a tool's output is `ToolResultSource`, another model's text `ModelSource`, a workspace file `WorkspaceSource`.
- Below `'operator'`, it never renders as a system or developer message, and never authors a `ModelResponse`.
- Text a capability reads from a source below `'operator'` (a workspace file, a skill, an MCP server's instructions or tool descriptions, a model-written sub-agent definition) never reaches the instructions, a system or user part, or a tool definition: only tool output, or a framed data part naming its source.
- Authority only goes down: a part reaches the model with the lower of its source's and its kind's authority, never raised.
- The attribution is the same on every route the content takes: a native tool call, Code Mode, IPython Code Mode, `ToolBridge`, `BackgroundTools`, a sub-agent, a durable engine, and a round trip through `ModelMessagesTypeAdapter` or a UI protocol.

The rules behind these are in [Message History & Prompt Caching](message-history-and-caching.md), "Trust tiers map to channels, and nothing is ever promoted".

**How it's tested**

- C0 (above) makes these contracts reach every capability that runs tools.
- C1, route matrix (planned): each case's `calls` run at `with_authority('none')` through every route, and the typed history must match the native route's source, authority and frame.
- C2, sink check (planned): `Model.prepare_messages` asserts no part below `'operator'` renders as system or developer, and no capability below `'operator'` authors a `ModelResponse`.
- C3, role-site guard (planned): every site that builds a system or developer part is in an allowlist with its reason.
- C4, transformation registry (planned): every function that returns `list[ModelMessage]` is registered, and sources survive each one.
- C5, attribution on spans (planned): OpenTelemetry message parts keep each capability part's source.
- C6, instruction sources: `test_instruction_source_authority.py`'s canary test puts a marker in each instruction source (`Skills`, `RepoContext`'s working-directory, ancestor and nested files, `Memory`, MCP server instructions and tool descriptions, `SubAgents` `create_agent` instructions) at `'none'` and at `'operator'`, and checks the marker appears only in tool output or framed data at `'none'` and where it does today at `'operator'`. A source that breaks this is a strict xfail linked to its fix (MCP: [#13117](https://github.com/pydantic/pydantic-ai/issues/13117); `SubAgents` `create_agent`: [#12433](https://github.com/pydantic/pydantic-ai/issues/12433)).

## Durable execution

**Requirements**

- Every request a tool makes goes through a `@durable_operation` or a workspace call (`ctx.workspace`). DBOS runs a function tool in workflow code, so a request made any other way is made again on every recovery.
- Every toolset a capability builds has an `id`, and is built once, when the agent is: Temporal, Prefect, AWS Lambda and Absurd run each function tool in a unit named after it, and refuse an agent with an id-less toolset or a run that adds one. A capability with `@durable_operation`s and no default `id` needs one given (`ToolGuardrail(id=...)`), and its case gives one.
- Code that runs in the workflow is deterministic: hooks, instructions, `prepare_tools`, a toolset factory, and a tool marked `ToolDefinition.durable=False`, which runs outside its unit. It reads clocks, randomness and I/O only through a `@durable_operation`, and a workflow-side tool must not block.
- A capability added per run only adds hooks, instructions or settings: one that contributes an executing toolset, declares a `@durable_operation`, or chooses or wraps the model must be on the agent when it's built ([#13124](https://github.com/pydantic/pydantic-ai/pull/13124)).
- The names of the units a capability's calls record (its id, its operation names, its toolset ids) don't change between releases, as an in-flight workflow replays by them. A change that renames one says how in-flight runs recover.
- A capability doesn't check which engine it runs under. When it needs an engine fact, such as whether the engine runs function tools in workflow code, it reads the engine's `DurabilityEngineSpec`, so a new engine gets the right answer, refusal included, without a branch in the capability. A fact the spec doesn't have yet is an engine gap to raise with the durable owner.

The engine-side rules (what crosses a durable boundary, workspace routing, workflow-side determinism) are in `pydantic_ai_slim/pydantic_ai/durable_exec/AGENTS.md`, and the core definitions the engines depend on are listed in `scripts/durable_exec_contract.json`. This section covers what a capability must do; those cover what the engines and core must keep.

**How it's tested**

- `DurableEngineSuite` (`pydantic_ai.durable_exec.conformance`) is the public suite every durable engine runs, shaped like `WorkspaceBackendSuite`: a subclass provides an `engine` fixture implementing `DurableEngine` (`durability()`, `run(agent, prompt)`, `recover(run, after=None)`), and the suite runs one test per cell, a case's calls (`test_case`) or a scenario (`test_scenario`). It runs the agent under the engine, recovers the run, and checks the cell's declared level.
  - `TestDBOS` (`tests/harness/test_durable_tool_io.py`) runs it under DBOS: a run is a workflow, and recovery forks it from after its last step and from the middle of its record.
  - `TestTemporal` (`tests/harness/test_durable_temporal_replay.py`) runs it under Temporal, on one dev server per class and a worker per run. Recovery replays the history with a `Replayer`, which must succeed without a request. Temporal can't resume from part of a history, so `can_fork_mid_run` is `False`.
  - `TestPrefect` (`tests/harness/test_durable_prefect.py`) runs it under Prefect, on the session's test server: a run is a flow run that waits after its first attempt, and recovery lets it fail so Prefect retries it. A task that ran again instead of returning its recorded result is reported with the suffix ` (ran again)`. Prefect retries a whole flow run, so `can_fork_mid_run` is `False`.
  - `TestAWSLambda` (`tests/harness/test_durable_aws_lambda.py`) runs it under AWS Lambda, on the in-process `FakeDurableContext`: a run is a `run_durable` invocation, and recovery invokes the handler again with the recorded checkpoints, which it serves without running their steps, all of them or only the first `k`, so `can_fork_mid_run` is `True`. A step whose body ran instead of returning its checkpoint is reported with the suffix ` (ran again)`.
  - `TestAbsurd` (`tests/harness/test_durable_absurd.py`) runs it under Absurd, on a real Absurd schema in PostgreSQL (`ABSURD_TEST_DATABASE_URL`; the test skips without it, and fails when it is unreachable under `ABSURD_REQUIRE_LIVE`): a run is a task whose first attempt fails after the agent finishes, and recovery is the task's retry, which Absurd claims and runs again from the checkpoints stored in Postgres, all of them or, with the later ones deleted as a crash would leave them, only the first `k`, so `can_fork_mid_run` is `True`. A step whose body ran instead of returning its checkpoint is reported with the suffix ` (ran again)`.
  - All five feed it, through `BuiltInEngineSuite` (`tests/harness/_durable_cases.py`), every public case with `calls` and every scenario `SCENARIO_RUNS` scripts, and count the requests the cases' stand-ins make.
- **Where `Calls` lives.** The public `Calls` (`made`, `build`, `follow_ups`) and `SCENARIO_RUNS` are in `pydantic_ai.capabilities.conformance`, and the Harness cases' `CALLS` in `pydantic_ai_harness.conformance`, beside `HarnessDurableEngineSuite`; `DurableEngineSuite` reads its cases from there, so a third-party engine needs nothing from `tests/`. A public case's `CASES` entry refers to them with `Calls.of(CALLS[name])` rather than defining its calls again, which `test_the_cases_refer_to_the_public_calls` checks. A case whose calls need a stand-in from the tests (`hosted_server`, `_counting_clients`) defines them in `CASES` and only the built-in engines run it, until its stand-in goes public: `test_test_only_cases_only_shrink` pins that list. The test-only fields stay on the test side: `durable_steps` and `launches_python` on `CapabilityCase`, and `moves_cache_prefix` on the test `Calls` subclass until #14376 lands.
- Each engine declares its support as plain data in its own package, `_conformance.py` in `pydantic_ai/durable_exec/<engine>/` or `pydantic_ai_harness/<engine>/`: `SUPPORT`, keyed by case or scenario name, and `RECOVERY`. An engine with a suite lists only the cells that aren't `supported`; one still in `PENDING_ENGINES` lists every cell measured elsewhere, `supported` ones included (today `BackgroundTools`' two scenarios), and the docs show its other cells as untested. The engine's subclass points at them, `ENGINE_SUPPORT_MODULES` (`tests/capability_cases.py`) lists them, and `scripts/durable_exec_support.py --write` renders them into `docs/durable_execution/compatibility.md`, which `test_the_compatibility_page_is_current` keeps current. A cell the table doesn't list is `supported`, and asserted. A third-party subclass can set `unlisted = 'pending'` to report a failing unlisted cell as an expected failure.
  - `supported`: the run returns the answer and makes each counted request once. Recovery returns the same output, records the same units, observes the same events and enqueued messages, and makes no counted request again. Recovery from part of the record keeps the units before the cut. When `expected_units` names them, the case's units are its `CapabilityCase.durable_steps` for the engine (`DurableSteps(dbos=..., temporal=...)`, names without the agent prefix, the run's own model requests left out but counted: one per call, one per follow-up `Calls.follow_ups` counts, and one to answer). A case whose capability listens for events streams its requests, so `DurableSteps.streams` picks the streamed request's unit (`model.request_stream`, `model_request_stream`), which `model_request_unit` gives the suite. A case whose tools do no I/O lists nothing for DBOS, which is checked too. `DurableSteps.requests` lists the requests its stand-ins count, each made once, which `expected_requests` gives the suite: a stand-in that stops making one fails the cell, instead of passing with nothing to repeat. When a name changes, the failure prints the new list: update the case, with a compatibility note if a recorded name changed.
  - `limited`: the same, and the cell's `check` asserts the limit on the run; `reason` is the docs caveat, and `issue` tracks full support, which the docs badge links.
  - `refused`: the engine raises a `UserError` matching `match` before the refused operation records anything. A refusal at build or run start records no unit. A refusal inside a unit (`ctx.emit`, `ctx.enqueue` in an activity or step) comes after the run's model requests are recorded. Its unit must record no result: `EngineRun.units` holds only the units whose result the engine recorded (Temporal: completed activities; DBOS: steps without an error), and `EngineRun.failed` the ones that raised, of which a refused run may have only that one, and not also among `units`. The units before it must be unaffected: recovering the record records the same units and failed unit, refuses again, and makes no counted request again.
  - `broken`: the engine runs it and gets it wrong. `match` is a regex of the symptom, searched for in what the run raised and in each check it fails, and `issue` tracks the bug. Once the bug is fixed the symptom is gone and the cell fails, saying to update it.
  - `untested` is only for the docs table of engines that don't run the suite yet; the suite fails a cell declared `untested`.
  - `Recovery('restart', reason, issue)` declares an engine that restarts a run instead of replaying it (Render). The suite then checks each cell that would assert recovery equality as limited: a recovery makes each counted request exactly once more, returns the same output, and observes the same events and enqueued messages, once each. The docs show those cells as limited, linking the declaration's issue.
- `DURABLE_DBOS`, `DURABLE_TEMPORAL`, `DURABLE_PREFECT`, `DURABLE_AWS_LAMBDA` and `DURABLE_ABSURD` (D1) exempt exactly the cases their engine's table marks `refused` or `broken`; they read the table on first use, as it imports the engine's SDK.
- `tests/harness/test_engine_support.py` checks the tables: every cell names a public case with `calls` or a scenario, `test_every_durability_capability_is_an_engine` fails until a new engine's durability capability is in `ENGINE_CAPABILITIES`, and `test_every_durability_capability_has_a_suite` fails until it has a suite or is in `PENDING_ENGINES`, which may only shrink. `test_measured_cells_only_go_up` pins how many cases each engine's suite measures: an engine that joins raises its count, and none lowers it.
- A case whose calls launch a Python interpreter (`CapabilityCase.launches_python`) marks its tests `subprocess`, as `conditional`, since an engine may refuse it first (`IPythonCodeMode` is refused at run start under both engines, #14494).
- Scenarios, keyed `<owner>.<scenario>` (`Scenario` in `tests/capability_cases.py`), are runs beyond one call per response, such as `BackgroundTools.survives_approval_wait`. The suite runs the ones the public `SCENARIO_RUNS` scripts: `ctx.emit` and `ctx.enqueue` from a function tool, from inside a durable unit, and from a hook. A recorder in workflow code notes the custom and capability events and enqueued messages the run observes; the run must observe each scenario's list once, and its recovery the same, with nothing lost or added. A scenario's unit names aren't pinned the way a case's `durable_steps` are: its recovery must record the same units as its run. A capability's own tests run its other scenarios.
- A case that can't run under an engine is a `refused` or `broken` cell, with the reason: never a skip. A case whose optional dependency (`requires`) isn't installed is skipped: `BrowserUse`'s is installed only by its own CI job, which doesn't run these suites yet.
- The Harness engines are next, one per PR, each lowering `PENDING_ENGINES`.

## Workspaces and sandboxes

To be written. Planned scope: the workspace authority table is generated from `CASES` (every case that reads workspace files) rather than listed by hand, and every `WorkspaceBackend` class runs `WorkspaceBackendSuite`.
