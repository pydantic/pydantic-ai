# durable_exec/ Guidelines

Durable execution integrations are first-class compatibility targets. The built-in engines are Temporal, DBOS,
Prefect and Hatchet in this package, and Absurd, AWS Lambda, Azure Durable Task, pgtask and Render Workflows in
Pydantic AI Harness.

last checked: 2026-12-18 @ ef56eb867adec3911e8531b0e97a177f462e1520

- Treat these engines, and third-party ones like Restate, as compatibility checks for core agent semantics, not peripheral adapters.
- Preserve run context, dependencies, message history, retries, model/profile selection, and toolset lifecycle across durable boundaries.
- Avoid hidden ordering assumptions, non-serializable state, and runtime-only closures unless the durable wrapper explicitly owns them.
- Prefer generic capabilities/toolsets/models extension points over engine-specific escape hatches.
- When changing graph/tool/output/streaming/MCP behavior, check whether durable wrappers need matching updates and add workflow-level tests where external runtime behavior matters.
- Sync stream (`run_stream_sync`) inherits via `self.run_stream`; missing wrapper override is intentional — workflows are async and SyncStreamBridge rejects a running event loop.

## Building a new durable execution engine

Build new integrations on the public `pydantic_ai.durable_exec` surface. Subclass
`BaseDurabilityCapability` for the agent-facing capability and provide a `DurableOperationBackend`
from `get_durable_operation_backend`. Do not copy the model, toolset, event, or capability-operation
collection machinery into the integration. Check the engine with the conformance suite, as
[Checking an engine](#checking-an-engine) says: a built-in engine isn't done until it runs it.

Choose the backend tier from the engine SDK's execution model:

- Subclass `CallableOperationBackend` when the SDK accepts an async callback at invocation time.
  Implement `execute` to run that callback in one named durable unit. The base owns parameter and
  result transport, cache identity, naming, and config resolution.
- Subclass `RegisteredOperationBackend` when handlers must be registered before a worker starts.
  Implement `register` to return the bound caller and all SDK registration handles. Expose those
  registrations from the engine capability without rebuilding or reordering them. The base binds
  the five model operations during agent assembly, so `registrations()` is complete before worker
  start; pass the collected registrations to the engine SDK when creating the worker.

If user code can open its own durable unit around tool code in the same process (a DBOS step via
`DBOS.step_id`, a Prefect task via `TaskRunContext`), override `in_durable_unit` to detect it, as the
DBOS and Prefect capabilities do. `RunContext.submit_output()` refuses inside a unit, because replaying
the unit's recorded result wouldn't submit the output again; a unit the capability can't see would
lose the submission on recovery.

`BaseDurabilityCapability.wrap_run` installs the engine's `external_event_waiter()` for the run.
Every built-in engine except Render Workflows provides a waiter. On Azure Durable Task, use `AskUser`
or give `HandleDeferredToolCalls` an `id` so the handler runs as a durable operation. The orchestrator
can't run a plain callable. Render Workflows refuses a mid-run approval wait because retrying the task
starts it over rather than resuming at the wait.

When durable units can run in another process (Temporal activities, Render child tasks), give the
backend a `ParameterTransports` subclass that moves the public `*Params` types across the boundary,
and serialize and rebuild their `RunContext` with `DurableRunContext` (subclass it for
engine-specific wording or extra fields). Do not copy its field lists, guards or workspace
restoration into the integration.

Set the public `engine_spec` once using `DurabilityEngineSpec`. Declare the engine name, durable
unit noun, durable container noun, codec, unsupported runtime toolset kinds, wrapped toolset kinds,
toolset lifecycles, tool-call result upgrade policy, discovery policy, sequential tool policy,
tool config key, cancellation-token policy, the errors it cancels, suspends or fails a diverged replay
with (`cancellation_error_types`, `control_flow_error_types`, `nondeterminism_error_types`), how a
codec failure becomes terminal (`serialization_failure`), and whether container code replays and runs on a loop
other threads can wake (`replays_orchestrator_code`, `thread_wakeable_loop`) deliberately. Use `IDENTITY_CODEC`
when the engine SDK serializes Python values itself. Use `JSON_CODEC` when the integration must
reduce values to JSON-compatible payloads before journaling them.

Capabilities adapt to the engine through `RunContext.durability`, a `RunDurability` that answers from
those fields while the container runs the code and is neutral elsewhere: `active`, `replays_code`
(`replays_orchestrator_code`), `thread_wakeable_loop`, `suspends_by_ending_run` (a non-empty
`control_flow_error_types`), `runs_function_tools_inline` (`'function'` missing from
`wrapped_toolset_kinds`), `nondeterminism_error_types`, and `name` and `container_noun` for messages. A
field declared wrong misleads every capability that reads it.

Override `durable_sleep` with the engine's durable timer, so the waits between polls of a background
response or a batch hold no process and recovery doesn't repeat them. If the timer suspends the
container by raising, list that error in `engine_spec.control_flow_error_types`, so the job being
waited on is left running for the replayed run. An engine without a durable timer doesn't override
it and keeps plain in-process sleeps: say so in its docs, with what it costs (the process stays up,
recovery waits again).

Override the private `_patched(patch_id)` with the engine's versioning when it replays container code: a
change that adds or removes durable units asks it through `replay_patched(ctx, patch_id)` from the internal
`durable_exec/_patches.py`, so a run recorded before the change keeps its old path on replay. An engine with
no deterministic way to tell a run recorded before the change apart keeps the base answer, `True`.

A capability whose `for_run` asks a patch declares it in `DurableTraits.replay_patches`: the run asks each
declared patch once, in `apply` order, before the `for_run` gather, so the first ask comes at the same point on
every execution and never races another durable unit. Declare only patches first asked at the start of a run, or
new ones: moving an already-released patch that is asked later in a run there changes where recorded runs asked
it, so it needs its own change, tested against a run recorded before it. Leaves a capability function or a
`DynamicCapability` returns aren't known before `for_run`, so their patches aren't asked up front. A patch a capability first asks only when it's loaded mid-run goes in `DurableTraits.deferred_replay_patches`
instead: the run asks it up front only when the leaf is deferred, by its own `defer_loading`, a wrapper's, or a
deferred group it's a member of. An engine that answers a patch first asked in a later attempt with the old path,
as pgtask does, would otherwise send a load after a suspension down the old path. Where each
engine stands:

- Temporal answers with `workflow.patched`, and DBOS with `DBOS.patch_async` (`dbos/_function_toolset.py`'s
  `patch_taken`).
- Absurd records the answer in a step named for the patch: a task with checkpoints ahead of the attempt was
  recorded past this point without the patch (`pydantic_ai_harness.absurd`'s `_has_unreached_checkpoints`).
- AWS Lambda looks at the checkpoint recorded at the next position: another operation means the execution was
  recorded past this point without the patch, so it answers `False` and records nothing, keeping its later
  steps' positions; the marker or nothing means `True`, with a marker step named for the patch recorded
  (`pydantic_ai_harness.aws_lambda`'s `StepBridge._answer_patch`).
- pgtask records the answer in a step named for the patch, which shifts no other step since pgtask finds
  steps by name and occurrence: `True` when first asked in the task's first attempt, `False` in a later one,
  since only an earlier attempt can have run the code before the patch. Every claim of the task is a new
  attempt, including the resume after a sleep or signal, so a task that suspended before its first ask
  keeps the old path (`pydantic_ai_harness.pgtask`'s `_record_patch_answer`). So a gate should ask for its
  patch ID before the run can first suspend, in `before_run` or before the first wait: a task that waited
  first never takes the patch.
- Render needs no gate: a retried run starts over with no recorded progress.
- Prefect answers `True`, a known limit: it can't tell a flow started before a change from a new one yet.
  It doesn't replay flow code, but it keys each recorded task on its inputs plus a sequence counter, and all
  workspace calls in a run share one counter. So when a flow in flight retries on code that adds or removes
  workspace calls, every later workspace call's ordinal shifts: the call runs again, or, if its parameters
  match those of the call recorded at its new ordinal, reuses that call's result.
- Azure Durable Task answers `True`, and can't gate without an upstream API: every action it records
  takes a sequence number, so a marker would itself break an orchestration recorded before the change, and
  the orchestrator can't see the history ahead of it. Replay checks each activity's name against the one
  recorded at its sequence number, so an inserted unit with a different name fails the replay. An inserted
  unit with the same name as the recorded one silently gets that unit's result. Every workspace call is
  recorded as `workspace.call`, so a replay patch on a change that adds or removes workspace calls does not
  protect an in-flight Azure Durable Task orchestration: it can get another workspace call's result.
- Hatchet records a memo named for the patch at the point it's first asked. Hatchet checks each log entry
  against the one recorded at its position, so a task recorded past this point without the patch gets a
  `NonDeterminismError` for the marker: it answers `False`, and the engine writes nothing there, keeping its
  later entries' positions. The marker or nothing recorded means `True` (`HatchetDurability._patched`). The
  patch IDs released before it recorded markers keep answering `True` without one
  (`_PATCHES_TAKEN_BEFORE_VERSIONING`): runs recorded then took them unmarked. A new patch ID is never added there.

[#17467](https://github.com/pydantic/pydantic-ai/issues/17467) tracks answering the hook on the engines that
answer `True` for now.

Persisted operation names are compatibility data, independent of Python class names. Prefer
`JournalOperationNamer` when its convention fits. Otherwise implement `DurableOperationNamer` and
keep its output stable. Before refactoring agent, model, toolset, or capability identity, pin the
complete name set using the `tests/durable_exec/test_durable_exec_compat.py` pattern. Never update
those pins as part of an implementation rename unless the migration of in-flight executions is
intentional and reviewed.

Resolve base and per-tool configuration with `OperationConfigRole` and `DurableOperationId`.
Handle known ID variants and retain a default branch because the public union grows in minor
releases. The union includes model requests, suspended-response
cancellation, message compaction, token counting, event handling, discovery, validation, calls, and
`CapabilityOperationId`. Capability methods marked with `@durable_operation` arrive through the
same backend and config resolver as framework operations, so do not maintain a second registration
path for them. That includes the operations of a capability behind a `WrapperCapability`, which run in
their own durable units; an engine that replays container code answers
`_dispatches_wrapped_capability_operations_in_run` with `False` for a container recorded while they ran
inline, as Temporal and DBOS do with a patch marker.

A toolset the run holds reaches the durable unit through the run context, so an engine that
serializes it (or dispatches the unit elsewhere) sees none and the unit enters its own, as every unit
did before. When a unit does reach one, it enters that toolset on first use and leaves it entered for
the run, which the durable container closes: that is the deliberate exception to the rule below, and
it is what lets an `MCPToolset` hold one session per run instead of one per unit. Declare it with the
`'enter-in-durable-unit'` lifecycle, which is only for engines whose units run in the container's own
process; connecting still happens inside a unit, so the engine retries it. A `DynamicToolset` built
with `per_run_step=False` is held the same way, except that the run resolves it first: that factory,
and the `for_run` of the toolset it returns, run in container code, so they carry the same
determinism requirement as every other factory that runs there. It needs no lifecycle declaration:
`_build_dynamic_toolset` passes `units_share_run_context=True`, and `DurableDynamicToolset.for_run`
holds it, only when the engine's dynamic toolset transports are the default
`IdentityParameterTransport`, which hands each unit the run's own `RunContext`. An engine whose
`ParameterTransports` carry the context to another process gets per-unit resolution without declaring
anything.

Workspaces are routed by the base, not by engines: when a construction-time capability overrides
`get_workspace`, `_bind_workspace_operation` binds one operation, `CapabilityOperationId('workspace',
operation='call')`, configured and retried like any capability operation (bind nothing otherwise, so
agents without a supplier keep their pinned names). `_prepare_workspace` installs a `DurableWorkspace`
around the selected workspace inside the container; each of its calls, `ensure` included, is one
`WorkspaceCall`. The `WorkspaceEnsurer` companion runs `ensure` before the run body, with a locked lazy
fallback on first call, so parallel units share one environment. Inside a unit, `_unit_workspace`
gives the call the plain workspace: the live one in-process, or on Temporal the one rebuilt from the
serialized ref. Expected workspace errors cross as data and are re-raised with their original type;
Temporal lists `WorkspaceError` as a workflow-failure type; an uncaught builtin error keeps Temporal's
default and fails the workflow task.

Assume a durable unit may execute more than once if the process fails after the side effect but before
its checkpoint commits. Document the engine's guarantees and require idempotency or expose an
engine-native at-most-once option where available. Keep workflow-side code deterministic: capability
hooks that run there, such as `before_run`, `on_activate` and `on_deactivate` (including at a per-step
`DynamicCapability` drop), run again on replay at the same points. Enter and close toolset resources
according to `engine_spec.toolset_lifecycles`, including failure and cancellation paths, and verify that
resources created inside a durable unit do not escape it. Test replay, teardown, control-flow
exceptions, persisted-output upgrades, and behavior outside the durable context in the engine's own
suite.

### Checking an engine

Every engine runs `DurableEngineSuite` from `pydantic_ai.durable_exec.conformance`, or
`HarnessDurableEngineSuite` from `pydantic_ai_harness.conformance`, which adds the Harness cases. A
third-party engine runs it the same way, as the user docs' "Checking an engine"
(`docs/durable_execution/backends.md`) says. Its cases are the public `Calls` in
`pydantic_ai.capabilities.conformance.CALLS` and `pydantic_ai_harness.conformance.CALLS`, and its
scenarios `SCENARIO_RUNS`, so it needs nothing from `tests/`. Subclass it and
provide an `engine` fixture implementing `DurableEngine`: `durability()` returns a new durability
capability, `run(agent, prompt)` runs the agent in process the way the engine runs a workflow and
returns an `EngineRun` with the units it recorded (agent name left out) and the output or the error,
and `recover(run, *, after=None)` recovers the run from its record, keeping only the first `after` units
when given. Unwrap a refusal the engine wraps back into `UserError`. Return `False` from
`can_fork_mid_run` when the engine can't recover from part of its record, and `True` from
`runs_background_in_foreground` when it runs a backgrounded call in the foreground (one tool call at a time), and
document the limit. The built-in suites set `background_in_foreground` on `BuiltInEngineSuite` instead, which also
filters the foreground warning.
Start the engine once per class (`scope='class'`, as a `classmethod`), with no real waits.

`expected_units` pins the sequence of non-model units. The suite counts model requests separately:
`model_request_unit` matches the exact name or that name followed by `:` and a suffix, so fallback
models can share a prefix. A `limited` case can supply its own model-request count.

The streamed `Coder` shell case shows why the sequence matters. Polling for foreground output in
workflow code recorded a different number of workspace calls depending on when the command finished.
Emitting the output after the wait makes DBOS recovery follow the recorded calls.

Each built-in engine already declares its support as plain data in its own package, `_conformance.py`:
`SUPPORT` (each `Support` with its `reason`, `match`, `check` and `issue` as its level requires) and
`RECOVERY`, `Recovery('restart', ...)` for an engine that restarts a run instead of replaying it. It
imports nothing from the engine's SDK. While the engine is in `PENDING_ENGINES`
(`tests/harness/test_engine_support.py`), its table lists every cell measured elsewhere, `supported`
ones included. When it joins the suite, point its subclass at both, take it out of `PENDING_ENGINES`,
keep only the cells that aren't `supported`, and regenerate the docs table with
`uv run python scripts/durable_exec_support.py --write`. A new engine adds its table to
`ENGINE_SUPPORT_MODULES` (`tests/capability_cases.py`) and `TABLES` in that script. A built-in
engine's subclass extends `BuiltInEngineSuite` (`tests/harness/_durable_cases.py`), a
`HarnessDurableEngineSuite` that also runs the cases whose stand-ins are test-only and pins the case
units to each `CapabilityCase.durable_steps`. Its `count_requests` counts the test-only stand-ins;
`HarnessDurableEngineSuite` counts the public cases' stores itself. `TestDBOS` and `TestTemporal` are the examples, and
`agent_docs/capability-conformance.md` ("Durable execution") says what each level checks.

## Core changes that engines depend on

`scripts/durable_exec_contract.json` lists the core definitions the durable engines import,
override, read or project, each with the engine sites that depend on it. A manifest hit means your
core change touches one of those definitions. Open each listed site and confirm it still holds:
serialized field lists, overridden signatures, projection fields. Add a workflow-level test where
the engine's runtime behavior depends on the change. A missing entry does not prove an engine is
unaffected: the generator's docstring lists the dependency forms and the modules the walk does not
record.

An entry whose only kind is `annotation_only` is a definition the engines name only in annotations,
such as a type in a mirrored signature. It stays in the manifest, and `gates` leaves it out of review
routing.

A pull request whose changed lines touch an entry for which `gates` holds is in the durable-exec
review area and carries the `area-review:durable-exec` label (the `durable-exec` area in
`.github/scripts/review_areas.py`); add it yourself when the area labeler hasn't. A changed line
counts for the innermost definition around it, a comment, docstring or blank line for none, and a
removed or renamed core file for all of its entries; `touched_entries` in the generator has the rules.
To list the touched entries, run
`uv run python scripts/durable_exec_contract.py --touched <owner/repo> <pr> <base sha> <head sha>`.

A durable-exec reviewer with write access signs off on the `area-review:durable-exec` review by
commenting the marker line that
`uv run python scripts/durable_exec_contract.py --signoff-marker <owner/repo> <pr> <base sha> <head sha>`
prints, on a line of its own. Run it from a checkout of the current base branch, with that branch's
tip as `<base sha>`, so it uses the base branch's manifest, and with the head you reviewed as
`<head sha>`: it refuses when that is not the pull request's current head. `--signed-off` then
accepts the sign-off until the pull request's own added or removed lines in the core files whose
gating entries it touches change, or a newer marker comment by a user with write access carries
another fingerprint. Merging the base branch in keeps it, unless a manifest change
there gives a core file the pull request changes its first touched gating entry or takes away its
last, which changes the set of files fingerprinted. The fingerprint covers the
text and order of those lines, not where they are, so moving a changed line to another definition in
the same file keeps it. A core file GitHub shows no patch for cannot be signed off. A durable change
needs Douwe's review only when it adds new public API.

`tests/durable_exec/test_durable_exec_contract_manifest.py` fails when the manifest is stale.
Regenerate it with `uv run python scripts/durable_exec_contract.py --write` and commit the diff.
Read the diff: a new entry is a new dependency an engine took on core.

### Ambient state a unit needs

Core keeps some of what code is allowed to do in context variables rather than on `RunContext`. One is the voice a
capability's code speaks in: which capability's code is running (`running_capability`) and whose conversation a
request belongs to (`conversation_owner`), both in `_capability_code.py`. A unit that runs in the dispatching code's
own context, as on Prefect, DBOS, Absurd, AWS Lambda and pgtask, has them already. A unit that runs on a worker, as a
Temporal activity does, starts without them. So `DurableRunContext.serialize_run_context` carries them as
`_capability_voice` (see `capability_voice`), read where the unit is dispatched. Every scope a unit's body runs in
restores them with `carried_capability_voice`: the shared `_durable_run_context_scope`, and Temporal's
`activity_run_context` and `TemporalDurability._tool_run_context_scope`, which tool activities use instead of the
shared scope. An engine override of a unit scope has to restore them too.

Follow the same pattern for other ambient state a unit has to run with:
- Carry it only when it's set, so other payloads don't change.
- Restore it only from the run context the dispatching side serialized, never from anything a unit returns.
- Let a payload without it behave as before, since an older worker can dispatch a unit to a newer one during a rolling
  upgrade.

Adding it to a payload adds no durable unit, so no replay patch is needed.

`tests/durable_exec/test_workflow_side_determinism.py` fails when a module in its workflow-side set
directly calls a clock, a random source, a sleep, a thread, a task-completion wait, an environment
read or I/O that its `_DENYLIST` names. Prefer the replay-safe alternative the durability capability
supplies. For a delay, await `_agent_graph_sleep`, which `BaseDurabilityCapability.wrap_run` routes
through `set_agent_graph_sleep` to the engine's `durable_sleep`. When the call is safe, mark it
with `# workflow-nondeterminism-ok: <reason>` and name why replay cannot diverge. The test
docstring is the reference for the workflow-side modules, the pragma rules, and what the test does
not see, which needs a workflow-level test.
