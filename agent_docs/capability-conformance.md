# Capability Conformance

> What every capability, in Pydantic AI core and Pydantic AI Harness, must satisfy before it ships

**When to check**: Whenever you add a capability, change what an existing one contributes (tools, tool hooks, instructions, parts it enqueues, a workspace), or review a PR that does

A capability is conformant when its entry in `CASES` (`tests/capability_cases.py` for core, `tests/harness/capability_cases.py` for Pydantic AI Harness) passes every contract of each area below, or carries an exemption with a reason a reviewer can check. `test_every_capability_has_a_case` fails until a new capability has an entry, so every area reaches it without anyone listing it. A box is ticked by a passing contract or a reasoned `Exempt`, never by prose: a PR description or a comment saying a capability "handles" an area doesn't count.

Each area says what it requires and how the suite checks it. Contracts are `Contract(applies, exempt)` entries in `CONTRACTS`, run by `tests/harness/test_capability_contracts.py` or by the module an area names; an exempt case must still break its contract, so fixing the capability fails the suite until the exemption is removed. Link an exemption that records a bug to the issue that tracks it.

The contracts are numbered C0, C1, … as this checklist assigns them, not in the order they land, and an area with contracts of its own numbers them under its letter, as Durable execution's D1. C1–C5 work toward [#13118](https://github.com/pydantic/pydantic-ai/issues/13118): no capability content below `'operator'` reaches the model in system voice. Those marked "planned" have not landed yet.

## Coverage

**Requirements**

- A capability that contributes a toolset, a wrapper toolset or a tool hook (`before_tool_validate` through `on_tool_execute_error`) declares `calls`: tool calls that run its tools offline. Every contract that runs a capability's tools applies only to a case with `calls`, so without them those contracts pass vacuously.
- A capability whose tools can't run offline carries an exemption saying why, such as `'needs a sandbox backend: …'`. A case that could have `calls` but doesn't yet is exempt with a reason that starts with `PENDING_CALLS`.

**How it's tested**

- `DECLARES_CALLS` (C0) builds every buildable public case and checks it: `test_a_capability_that_runs_with_tools_declares_calls`. A capability made of others is checked through its parts.
- `test_pending_calls_backfill` pins how many cases are still pending. A PR that writes a case's `calls`, or gives a case a reasoned exemption of its own (such as a route other tools run through, which C1 covers), removes its pending exemption and lowers the count; no PR raises it, so a new capability doesn't add a pending one.
- For a capability whose hooks run around other tools' calls, `with_echo` builds it beside an `echo` tool, and `ECHO` calls it. A capability other tools run through, such as `CodeMode` or `ToolBridge`, routes a call to `echo` through its own tools.
- A case whose calls launch a Python interpreter, such as `IPythonCodeMode`'s kernel, says why in `Calls.launches_python`, which marks the tests that run them `subprocess` (conditionally, as an engine or route may refuse the case before the process starts).

## Prompt cache

**Requirements**

- Every request a capability sends repeats the earlier one as a prefix: it appends to history and never rewrites what an earlier request sent, its instructions are addressable, and the same history projects to the same bytes. The rules are in [Message History & Prompt Caching](message-history-and-caching.md).
- Two of a capability on one agent mean what its `combine` policy says, and stating one configuration twice reaches the model the same as stating it once. The capability decides that policy explicitly: a default `id` when two are one configuration (fixed tool names, or one run-wide policy), so they merge, and none when they compose; see [Deciding What Two Of It Mean](../src/pydantic_ai_harness/agent_docs/capability-authoring.md#deciding-what-two-of-it-mean).

**How it's tested**

- `tests/test_history_append_only.py` and `tests/harness/test_history_append_only.py` run every buildable case through a scripted conversation on each provider adapter. A capability that keeps state the conversation should change gets a `SCENARIOS` entry; a prefix move that is a bug goes in `KNOWN`, linked to its issue, and one that is documented behavior (compaction, a request-only tail) goes in `ALLOWED`, which pins how far it may move. A case whose `calls` rewrite history by design sets `moves_cache_prefix`.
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
- C1, route matrix: `test_calls_reach_the_model_the_same_on_every_route` in `tests/harness/test_capability_routes.py` (with its IPython twin) runs each case's `calls` at `with_authority('none')` natively and through Code Mode, IPython Code Mode, `ToolBridge`, `BackgroundTools`, a sub-agent, a prepare hook that rebuilds each tool definition, a `ModelMessagesTypeAdapter` round trip, and a Vercel AI and an AG-UI run that keep the history on the server. The same tools must run, and every part the calls add besides each call's own result must match the native route's type, source, capability id, authority, frame and scope, and for the probes its content too. `PROBES` there add calls that return `ToolReturn.content`, call `ctx.enqueue`, and enqueue a request-scoped instruction, so every route has a part to compare, and a route that turns a request-scoped part into a lasting one fails. A route that breaks this for a case is in `KNOWN`, a strict `xfail` linked to its fix; one that doesn't apply is skipped with its reason. The durable routes (Temporal, DBOS) are D1's. To add a route, add it to `Route` and give `_through` the way to run calls on it.
- C2, sink check (`SINK`): `Model.prepare_messages` checks every request a test prepares (`tests/conftest.py` turns the check on; applications never run it): once the text the application wrote at `'operator'` is taken out of each system message, none may hold text of 20 or more characters from a request part below `'operator'`, as `effective_authority` reads it, or from the model's own text or thinking. `SINK` runs each case's `calls` with the capability lowered to `with_authority('none')`, so there is lowered text to find, and checks that the history holds no system message (its agent has no system prompt, and the request check takes every system message in the history for the application's) and that every `ModelResponse` in it is one the model returned. `tests/test_system_voice_sink.py` runs a history with lowered text in every channel through each way of placing system messages.
  - Its wire half: `test_capability_parts_reach_each_provider_in_their_voice` in `tests/harness/test_capability_voice_wire.py` sends each case's history, and the same history after a `ModelMessagesTypeAdapter` round trip, through every provider model's own message mapping, captured offline by `tests/provider_capture.py`, and checks that each line of each capability part's text reaches the model in a voice no higher than its `effective_authority`: the system or developer voice, including tool definitions, needs `'operator'`, the unframed user turn `'user'` or above, framed data and tool results take any authority, and no request part may reach the assistant's turn. Every line must reach the model somewhere; later lines under 12 characters, like `}`, are skipped because they also turn up in unrelated text. Frames split across pieces, `pyai:` frames and `<system>` frames with attributes are read as the model gets them. A provider that breaks this for a case is in that module's `KNOWN`.
- C3, role-site guard (planned): every site that builds a system or developer part is in an allowlist with its reason.
- C4, transformation registry (planned): every function that returns `list[ModelMessage]` is registered, and sources survive each one.
- C5, attribution on spans (planned): OpenTelemetry message parts keep each capability part's source.
- C6, instruction sources: `test_instruction_source_authority.py`'s canary test puts a marker in each instruction source (`Skills`, `RepoContext`'s working-directory, ancestor and nested files, `Memory`, MCP server instructions and tool descriptions, `SubAgents` `create_agent` instructions) at `'none'` and at `'operator'`, and checks the marker appears only in tool output or framed data at `'none'` and where it does today at `'operator'`. A source that breaks this is a strict xfail linked to its fix (MCP: [#13117](https://github.com/pydantic/pydantic-ai/issues/13117); `SubAgents` `create_agent`: [#12433](https://github.com/pydantic/pydantic-ai/issues/12433)).

## Durable execution

**Requirements**

- Every request a tool makes goes through a `@durable_operation` or a workspace call (`ctx.workspace`). DBOS runs a function tool in workflow code, so a request made any other way is made again on every recovery.
- Every toolset a capability exposes has a stable `id`, the capability's own by default; a toolset the user supplies keeps the id the user gave it. Temporal and Prefect run each function tool in a unit named after it, and refuse an agent with an id-less toolset.
- Every toolset a capability builds is built once, when the agent is: Temporal and Prefect refuse a run that adds one. A capability with `@durable_operation`s and no default `id` needs one given (`ToolGuardrail(id=...)`), and its case gives one.
- Code that runs in the workflow is deterministic: hooks, instructions, `prepare_tools`, a toolset factory, and a tool marked `ToolDefinition.durable=False`, which runs outside its unit. It reads clocks, randomness and I/O only through a `@durable_operation`, and a workflow-side tool must not block.
- A capability added per run only adds hooks, instructions or settings: one that contributes an executing toolset, declares a `@durable_operation`, or chooses or wraps the model must be on the agent when it's built ([#13124](https://github.com/pydantic/pydantic-ai/pull/13124)).
- A capability that can't survive replay at all (a live browser, connection or process) overrides `durable_unsupported_reason`, deciding from its own options and the `DurabilityEngineSpec` fields, never `engine_name`, rather than refusing from `for_agent` or `before_run`: the agent then refuses it at construction, for a run that adds it inside the container, and under the deprecated wrapper agents.
- The names of the units a capability's calls record (its id, its operation names, its toolset ids) don't change between releases, as an in-flight workflow replays by them. A change that renames one says how in-flight runs recover.
- A capability doesn't check which engine it runs under. When it needs an engine fact, such as whether the engine runs function tools in workflow code, it reads the engine's `DurabilityEngineSpec`, so a new engine gets the right answer, refusal included, without a branch in the capability. A fact the spec doesn't have yet is an engine gap to raise with the durable owner.

The engine-side rules (what crosses a durable boundary, workspace routing, workflow-side determinism) are in `pydantic_ai_slim/pydantic_ai/durable_exec/AGENTS.md`, and the core definitions the engines depend on are listed in `scripts/durable_exec_contract.json`. This section covers what a capability must do; those cover what the engines and core must keep.

**How it's tested**

- D1, durable per case: every case with `calls` runs them, one per response, under each engine, and the units the run records must be the ones its `Calls.durable_steps` lists (`DurableSteps(dbos=..., temporal=...)`, names without the agent prefix, the run's own model requests left out, streamed ones included). A case whose capability listens for events, such as `RepoContext`, makes its run stream, so it sets `DurableSteps(streams=True)`: the run records its requests under the streamed request's unit name, which is persisted like any other. A case whose tools do no I/O lists nothing for DBOS, which is checked too. Its `requests` lists the requests its stand-ins count, each made once, so a stand-in that stops making one fails the DBOS suite. When a name changes, the failure prints the new list: update the case, with a compatibility note if a recorded name changed.
  - `DURABLE_DBOS`: `tests/harness/test_durable_tool_io.py` runs the calls in a DBOS workflow, forks it from after its last step, as recovery does, and checks that no request the stand-ins count is made again.
  - `DURABLE_TEMPORAL`: `tests/harness/test_durable_temporal_replay.py` runs them in a Temporal workflow, on one dev server per module, and replays the recorded history with a `Replayer`, which must succeed without a request. An agent Temporal refuses breaks it, so a case Temporal refuses or gets wrong has a `refused` or `broken` cell, with its issue.
- `TOOLSET_ID`: `test_every_toolset_has_an_id` builds each case with its defaults and checks every leaf toolset it builds has an `id` that was chosen, as Temporal reads it (an MCP server's hostname-derived id isn't one). A capability that builds no toolset of its own passes, and can't be exempt. An exemption is for a toolset the user supplies or one wrapped from another capability, or for a gap, linked to its fix.
- Recorded release histories ([#14510](https://github.com/pydantic/pydantic-ai/issues/14510)): `tests/harness/durable_histories/temporal/<release>/<case>.json` holds the Temporal history a release recorded for a case's calls, and `tests/harness/test_durable_history_replay.py` replays each on the current code, with no dev server. `durable_steps` pins what the current code records; this catches what a workflow in flight across an upgrade replays, including a result whose shape changed. A failure means that release's in-flight workflows fail after upgrading: gate the change (`workflow.patched`), or, if it ships as a breaking sequence change, say so in the release notes and, until #14510's waivers land, delete that release's file for the case in the same PR. Never re-record an old release's file to make it pass, and keep a case that has histories: the test fails when one is removed.
  - After each release, record its histories from a checkout of its tag, with its own environment, into `main`'s corpus: `git worktree add --detach /tmp/release v2.X.Y && cd /tmp/release && uv run python -m tests.harness.record_durable_histories --out <main checkout>/tests/harness/durable_histories/temporal/v2.X.Y`. It runs every public case with `calls` whose optional dependency is installed, on one local dev server, and prints the ones Temporal refuses or that fail; `--case` limits it to some. Delete a release's directory once it is more than 30 days old.
  - A tag older than the recorder has no `record_durable_histories.py`: copy it, `_temporal_cases.py`, `_durable_cases.py` and `_contracts.py` from `main` into the tag's `tests/harness/`, drop what those import that the tag lacks, and run it with the tag's packages first on `PYTHONPATH`.
  - Histories record where a case was built, so the recorder and the test both build each case in `/tmp/pydantic-ai-durable-histories/<case>`, and the test runs only on Linux. Two runs on one machine at once, from two worktrees or the recorder beside the test, share that directory, so run them one at a time.
- `ENGINE_SUPPORT` (in `tests/capability_cases.py`) is the engine x case table: what each engine in `ENGINES` does with each case's calls, as a `Support` cell. A cell it doesn't list is `supported` under the engines a suite runs every case under (`SUITE_ENGINES`: DBOS and Temporal) and `untested` under the others. `Support` is shared, so W1 can key the same type by workspace backend.
  - `supported`: the engine's suite runs the calls and checks what the engine records.
  - `limited`: the same, and `reason` names the limit.
  - `refused`: `raises` is a regex of what the engine raises, and the suite fails once the engine stops raising it.
  - `broken`: the engine runs the calls and gets them wrong. It carries the `issue` that tracks the bug, and the suite fails once the bug no longer reproduces.
  - `untested`: no suite runs the calls under the engine yet; it carries the `issue` that tracks adding one. `test_measured_cells_only_go_up` pins how many cells each engine runs a suite for: a PR may raise the count, never lower it, so no measured coverage is lost; a new case's `untested` cells stay tracked through their issue.
  - A cell is the only place a case's support is written down: `DURABLE_DBOS` and `DURABLE_TEMPORAL` exempt exactly the cases their engine's column marks `refused` or `broken`, and `test_every_durability_capability_is_an_engine` fails until a new engine's durability capability is in `ENGINE_CAPABILITIES`.
- `SCENARIO_SUPPORT` (also in `tests/capability_cases.py`) holds scenarios a capability, or `RunContext`, must handle under every engine beyond D1's one-call-per-response run, keyed `<owner>.<scenario>`, such as `BackgroundTools.survives_approval_wait`. Every scenario has a `Support` cell for every engine: `supported`, `limited`, `refused` or `untested`, never `broken`, as nothing would check that the bug still reproduces. A scenario's `refused` cell refuses partway through the run, so unlike D1's build-time refusals, what ran before the refusal is recorded. Scenarios never feed D1's exemptions.
  - A capability's own tests run its scenarios, under every engine.
  - The D1 suites run the scenarios `SCENARIO_RUNS` scripts: `ctx.emit` and `ctx.enqueue` from a function tool, from inside a durable unit, and from a hook. A `ScenarioRecorder` notes the custom and capability events and enqueued messages the run observes, in workflow code. The run must observe each scenario's list once, and its recovery (DBOS) or replay (Temporal) must observe the same, with nothing lost or added. These suites only handle a `supported` cell: a scenario that DBOS or Temporal refuses fails with what the engine raised, and one it limits fails on its cell, until its check is designed.
- A case that can't run under an engine is exempt from that engine's contract, with the reason: an exemption, never a skip. As in every contract, a case whose optional dependency (`requires`) isn't installed is skipped: `BrowserUse`'s is installed only by its own CI job, which runs these suites for it.
- Prefect and the Harness engines are next; until then, `test_prefect_wraps_every_toolset_temporal_does` checks Prefect accepts every case Temporal runs.

## Workspaces and sandboxes

To be written. Planned scope: the workspace authority table is generated from `CASES` (every case that reads workspace files) rather than listed by hand, and every `WorkspaceBackend` class runs `WorkspaceBackendSuite`.
