# capabilities/ Guidelines

Capabilities are the composable home for cross-cutting agent behavior. Read this before changing the capability base class, hook dispatch, ordering, merging, wrappers, dynamic or deferred capabilities, or capability specs: this directory, `_capability_*.py` and `_deferred_capabilities.py`.

When adding a capability, changing what one contributes (tools, tool hooks, instructions, parts it enqueues, a workspace), or reviewing a PR that does, read [Capability Conformance](../../../agent_docs/capability-conformance.md), the checklist every capability passes. For where hooks sit in the run loop, see [Agent Loop, Run and Output](../../../agent_docs/agent-loop.md); for anything that writes or renders history, [Message History & Prompt Caching](../../../agent_docs/message-history-and-caching.md), which also owns what capability state means; for replay, [durable_exec/AGENTS.md](../durable_exec/AGENTS.md).

last checked: 2026-12-18 @ ef56eb867adec3911e8531b0e97a177f462e1520

## Guidelines

- Prefer a capability over a new `Agent` constructor kwarg when behavior contributes instructions, settings, tools, native tools, wrappers, lifecycle hooks, or event/history processing.
- Keep capabilities provider-agnostic unless the capability is explicitly modeling a provider-native feature; provider-specific facts belong in providers/profiles or provider-native tool classes.
- Preserve composition order. If a capability wraps model/tool/output/event behavior, check how it interacts with `CombinedCapability` and adjacent capabilities.
- Work that depends on which model serves a request (context-window fitting, per-provider translation) belongs in `prepare_model_request`, which runs once per attempt with the serving model; `before_model_request` runs once per step, before a fallback or retry may change the model. What each may change, and what persists, is under [Hook order](#hook-order-and-what-a-hook-may-change). Compaction belongs in `compact_history`, which runs per attempt after `prepare_model_request`, when compaction was requested.
- Don't warn when two different capabilities contribute to the same thing, such as model settings. Composition order decides the result, and the user chose the order.
- Every capability decides what two of it on one agent mean, by declaring a default `id` or not, as [Building Custom Capabilities](../../../docs/capabilities/custom.md) describes, and records it as the `combine` of its `CASES` entry in `tests/capability_cases.py`. [Deciding What Two Of It Mean](../../../src/pydantic_ai_harness/agent_docs/capability-authoring.md#deciding-what-two-of-it-mean) is the decision guide.
- Don't warn when two capabilities that share an `id` disagree. `combine` resolves the disagreement by its documented rule, or raises `UserError` when no rule fits. The default merge unions collections and otherwise takes the later value; a capability whose fields must agree overrides `combine` and raises, as harness `SubAgents` does.
- For user-facing capabilities, update docs and examples so users discover the capability as the primary API, not an implementation detail.
- Check durable execution and serialized configuration before adding non-serializable state or hidden runtime dependencies. Anything a capability reads from `RunContext` at tool-call time must survive the durable boundary: inside a Temporal activity an uncarried field raises, reads as `None`, or reads as a stated default — `tool_manager` reads as `None`, so `ctx.tools` empties to `{}` instead of raising — and state keyed by `id(...)` or another process-local address misses entirely, because the object it keyed lives in the workflow process. `_GUARDED_FIELDS`, `_NONE_UNLESS_ATTACHED` and `_DEFAULTED_UNLESS_CARRIED` in `durable_exec/_run_context.py` say which a field is (`validation_context` is the exception: it's rebuilt from the agent on first read); prove the behavior with a test in `tests/durable_exec/`.
- Keep `get_wrapper_toolset` repeatable, free of side effects and callable on the instance passed to the agent: under Temporal and Prefect the durability capability also calls it once at agent construction, before any `for_run`, around a placeholder toolset, to register the toolsets it adds, and the tools of the toolsets added then are the ones that run. So they can't depend on the wrapped toolset, and a toolset added for a run under a registered `id` must match: a `FunctionToolset` rebuilt with the same functions (or methods of the same object) and the same settings, any other toolset the same instance, or the run raises a `UserError`. A toolset it adds is recorded only when it has an explicit, stable `id`; a tool the wrapper toolset handles itself runs in the workflow or flow.

### Prompt-cache prefix stability

- Follow [Message History & Prompt Caching](../../../agent_docs/message-history-and-caching.md): history is append-only across steps and runs, per-request nudges are enqueued request-scoped `InstructionCapabilityPart`s, and content goes in the channel that matches who wrote it.
- Keep tool definitions and their ordering stable across steps. Providers serialize tools before instructions and messages.
- Use date-only timestamps in instructions. Finer-grained timestamps invalidate an otherwise stable prefix.

## What the area is for

A capability bundles everything one behavior contributes to an agent: instructions, model settings, tools, native tools, a model, a workspace, and hooks around each stage of a run. The framework composes any number of them into one tree with a predictable order, so that two authors who never met can have their capabilities on one agent.

## How it's built

- **Base.** `AbstractCapability` (`abstract.py`) defines every `get_*` contribution and every hook, all no-ops by default. `Capability` (`capability.py`) is the decorator-friendly class and `Hooks` (`hooks.py`) the one for hooks alone.
- **Composition.** `CombinedCapability` (`combined.py`) holds the sorted children and dispatches each hook over them. A nested plain container is flattened into its parent; a deferred group (`defer_loading=True` with an `id`) loads as one capability while its members keep their own hook positions.
- **Ordering.** `_ordering.py` sorts children by `CapabilityOrdering` (`position`, `wraps`, `wrapped_by`, `requires`). List order breaks ties.
- **Merging.** `_combine_duplicate_capabilities` (`abstract.py`) leaves one capability per `id`, calling `combine`, whose default is the field-by-field merge in `_merge.py`.
- **Wrappers.** `WrapperCapability` (`wrapper.py`) delegates to one wrapped capability; `PrefixTools` is built on it.
- **Dynamic.** `DynamicCapability` (`_dynamic.py`) calls a factory once per run, or before each step with `per_run_step=True`.
- **Deferred.** `_deferred_capability_loader.py` offers the catalog and the `load_capability` tool. `../_capability_loads.py` and `../_deferred_capabilities.py` read and record what is loaded.
- **Internal agents.** A capability that runs an agent of its own, such as a judge, passes `parent_instrumentation(ctx)` (`_internal_agent.py`) as that agent's capabilities, so its traces follow the parent run's settings. (#15569)
- **Specs.** `CAPABILITY_TYPES` in `__init__.py` names the capabilities an agent spec can load. `get_serialization_name()` returning `None` opts a class out, and `from_spec()` builds one from spec arguments.

A capability binds once with `for_agent()`, then resolves for each run with `for_run()`. `Agent._resolve_run_capabilities()` resolves the layers, merges them and collects what the result contributes, for agent runs and realtime sessions alike.

## Invariants and decided rules

Each rule names its source. A PR that changes one changes documented behavior and needs the same bar as an API change.

### Hook order, and what a hook may change

The public description is [Composition and middleware semantics](../../../docs/capabilities/custom.md#composition-and-middleware-semantics). The first capability in the sorted order is the outermost.

| Hooks | Order | Result |
|---|---|---|
| `before_*`, `prepare_*` | first to last | a hook that returns a value passes it to the next |
| `on_event` | first to last | each listener is notified; nothing is passed on |
| `process_history` | first to last, each right before the same capability's `before_model_request` | the history it returns is kept, and passed to the next |
| `after_*` | last to first | a hook that returns a value passes it to the next |
| `on_*_error` | last to first | the first to return a result recovers; a raised error goes to the next, except `RetryModelRequest`, which answers for the whole chain |
| `wrap_*`, `get_wrapper_toolset`, `get_wrapper_model` | nested | the first capability is the outermost layer |
| `handle_deferred_tool_calls` | first to last | each gets the calls still unanswered |
| `compact_history`, `resolve_model_id`, `get_workspace` | first to last | the first result wins |
| `get_model` | first to last | the last one set wins; a default such as `ModelFallback`'s counts only when nothing else is set |
| `get_model_settings` | first to last | merged, the later value wins |
| `get_state` | first to last, before each model request | each key is its own stream; when two capabilities state the same key, the later one's value is recorded |
| `on_activate` | first to last, among the capabilities that become active at the same point | a raised error deactivates again what that point had activated, then propagates; on the first step, runs after the node hooks, model selection, per-step factories and tool preparation, before the first model request |
| `on_deactivate` | reverse order of activation | every one deactivated at the same point (an effective unload, a per-step drop, or the end of the run) runs; their errors are raised once all ran, several as an `ExceptionGroup`; a durable engine's suspension stops the rest and is raised as is |
| `resolve_model_settings` | first to last, after the capabilities of the runs this run was started in | merged over the request's settings, `extra_headers` per header; the later value wins |

- `resolve_model_settings` runs where a request is sent: in `_agent_graph.model_request` for a model that sends it itself, and in the durable model-request unit for one that hands it to a unit (`Model._hands_requests_to_durable_unit`). Its result never reaches `ctx.model_settings`, a unit's recorded input or output, or a span. (#17355)

- Every `wrap_*` of a stage enters before any of its `before_*` and exits after every `after_*`. A wrapper that returns without calling its handler skips the rest of the stage, `before_*` and `after_*` included, so policy that must always run goes in an outer `wrap_*`. (#7053)
- `process_history` is for lasting history changes. It runs inside the `before_model_request` chain, at its capability's position. (#15036)
- Which of `before_model_request` and `prepare_model_request` to use is under [Guidelines](#guidelines). (#9348) Changes to `request_context` in `prepare_model_request` are for that attempt only. Changes to `request_context.messages` in `before_model_request` are for the request, except that appending to it still persists, with a deprecation warning. Changes through `ctx.messages` are kept in the history, from either hook, so use them for state that doesn't depend on the attempt. (#7053, #11802)
- The tool gate is `prepare_tools`, not `before_model_request`: a capability can become active within a step, and its tools are prepared again then, while the request hooks have already run. (#8071)
- `on_model_request_error` recovers only with a `ModelResponse`; anything else it returns is a `UserError` that names the hook. (#16051)
- A realtime session has no graph nodes, per-request boundary or output stage, so it never calls the hooks in `_REALTIME_UNCALLED_HOOKS`, and warns about a capability that implements one. A new hook is either called there or added to that list and to [the realtime docs](../../../docs/realtime/capabilities.md). (#11094)

### Ordering

- A capability that needs a position declares it in `get_ordering()`; nothing depends on the user listing capabilities in the right order. A cycle or a missing `requires` is a `UserError`. (#5036)
- The innermost tier, where durability capabilities sit, binds in a second `for_agent` phase, after the others have contributed their toolsets. (#4977)
- An agent holds one durable engine, counting the run's capabilities. A second is refused before either binds. (#9391)

### Precedence, and agent level against run level

- What the user states for a run beats what a capability contributes: `run(model=...)` beats `get_model()`, and `run(model_settings=...)` is merged after the capabilities' settings. An active `Agent.override(model=...)` beats an explicit run model too, and skips capability selection. (#6333; `test_run_model_arg_beats_capability_model` and `test_override_model_beats_capability_model` in `tests/test_capability_native_or_local.py`)
- Capabilities passed to a run join the agent's. One with the same `id` as an agent capability, after the run's own same-id capabilities are combined, replaces it whole and is never merged with it, so a narrower run-level restriction isn't widened. Replacing isn't combining: the run's capability keeps its own authority, whatever the agent's was lowered to. (#7248) The one exception is a run-level capability whose `is_bundled_default()` is `True`, such as `Coder`'s bundled `Skills`: an agent-level namesake that isn't a bundled default keeps its place and the bundled one is dropped. `_without_bundled_defaults` settles it in `_bind_run_capabilities`, before `for_run`, so it doesn't see what a capability function or a `DynamicCapability` returns. Within one layer, `Skills.combine` likewise drops bundled sources when an explicit one is present. (#16281)
- `Agent.override(capabilities=...)` replaces the whole set. Items taken unchanged from the agent aren't bound again; new ones are, and keep their authority. (#12551)
- Within one layer, same-`id` capabilities of one class are resolved as [Guidelines](#guidelines) describes: merged, or refused when the class declares no default `id`. The run's own are merged before `for_run`, as the agent's are at construction. One `id` on two classes is always refused. (#7248, #16888)
- Combining never lifts a deferral: the result is deferred if any capability it merged was, whatever `combine` returns. (#16731)
- Combining never raises authority, whatever `combine` returns. (#16888) Like all authority framing, this is best-effort hardening, not a boundary ([`THREAT_MODEL.md`](../../../THREAT_MODEL.md)).
- An `id` derived from configuration must not carry a secret, because it names durable operations and shows in telemetry. Two derived ids that collide are refused, and the user picks an explicit `id`. (#10807)
- An attribute a class sets without declaring it as a field can't be merged, so the merge refuses it instead of dropping it. (#7248)

### Lifecycle

- `ctx.attributed_capability_id` names the capability the current work is attributed to, not necessarily the one that owns a tool. It's `None` in code the application calls directly, outside any capability's hook or tool. It records provenance, not proof: don't authorize on it. Reading it raises a `UserError` in a durable unit that rebuilds the run context outside the run, such as a Temporal activity. See `test_attributed_capability_id_names_the_capability_whose_hook_or_tool_is_running` in `tests/test_capabilities.py`. (#18169)
- `for_agent()` returns a bound copy and `for_run()` returns a per-run copy or `self`. Neither mutates `self`: one instance serves concurrent runs. (#4640, #6333)
- Model and workspace selection run before `for_run()`, so it can use `ctx.workspace`, and one that changes the selected workspace is refused. A workspace that only exists on what `for_run()` returns is asked for afterwards, and only when nothing else supplied one. (#10528)
- A copy from `for_agent()` or `for_run()` keeps the authority of the capability it came from. (#11935)
- `for_run()` mustn't read or change a `CapabilityState`: the run can copy what it returns, and values are held per instance, so the copy the hooks run on wouldn't see them. `_for_run_keeping_authority()` warns about it now and raises in the next major version. (#19532)
- A wrapper with no `id` of its own adopts the wrapped capability's `id` and `defer_loading`, and adopts it again after binding and resolving. (#16997) One with its own `id` over a deferred capability is deferred under that `id`, and stands in for a deferred group it wraps. (#16731)
- A container is rebuilt with `_rebound()` or `replace_no_init()`, so a subclass's `__init__` and `__post_init__` don't run again. (#6677)
- `on_activate` and `on_deactivate` come in pairs: each activation is recorded in `RunContext._activated_capabilities` and gets exactly one `on_deactivate` (except when a durable engine suspends the run: the resumed invocation activates and deactivates its own copies, so the suspended invocation's in-memory setup is never released), which removes it from the record, shielded from cancellation, also when the run fails. It fires when an explicit unload takes effect (not when queued), at the step a per-step `DynamicCapability` drops the capability, or else at the end of the run, where whatever is still recorded is deactivated in strict reverse order of activation. A capability loaded again after it was deactivated is activated again. A cleanup error propagates from the unloading step without repeating cleanup at run end. One whose `on_activate` raised is never deactivated, and a failed load deactivates only what it activated. A capability inside a container or wrapper that's already active, such as a per-step `DynamicCapability`'s, is activated when it's loaded too. Both hooks run in durable container code and fire again at the same points when a durable run replays or recovers, a per-step drop included, so they're deterministic and do side effects through durable operations. (#15802)

### Configuration has to reach what runs

- A restriction set on a capability, such as `allowed_domains`, must be carried by the tool that actually runs, native or local. One that can't be is a `UserError`, never dropped, as `WebFetch`, `WebSearch`, `XSearch` and `MCP` do. (#15684)
- Every parameter a spec can set appears in the spec schema, and every published form loads. A parameter left out on purpose is listed as a known exception in the conformance test. (#13982)
- A capability that can't run durably says so in `durable_unsupported_reason()`. Core checks the whole tree in one place, before anything binds, wherever a capability enters a durable run. (#15976)
- What `get_wrapper_toolset()` adds must be recordable by a durable engine; the rule is under [Guidelines](#guidelines). (#16077)
- A capability records spans and attributes only through `ctx.instrumentation`, under its own `telemetry_namespace`; see [Instrumentation](../../../agent_docs/instrumentation.md). (#13150)

### Authority

- `with_authority()` only lowers. On a wrapper or combined capability it lowers the whole subtree, keeping any lower child at its own level. See `test_a_wrapper_lowered_with_authority_keeps_a_lower_child_lower` in `tests/test_capability_parts.py`. (#17213) It covers what the capability says mid-conversation, its instructions, what a hook adds to history (a model turn it writes is refused) (#14444), and the tool definitions from `get_toolset`. (#11935, #14457) It doesn't cover tools added through `get_wrapper_toolset`, which stay native (#18600), or tool return values; the `ToolReturn.content` of a tool it contributes is framed as data at its ceiling, and so is that of a result its `handle_deferred_tool_calls` supplies for any tool's call: `CombinedCapability` marks it as the handler's with a one-segment `NestedCallContent`, so `tool_user_parts` holds it to the handler's ceiling and then the owner's. (#19401) Code Mode and `ToolBridge` don't run such a tool, and in realtime this applies only to nested calls, since a session refuses a lowered capability that contributes tools. (#14327, #18376, #14458) Tool definitions written below `'operator'` carry that authority as `ToolDefinition.description_authority`; the definition gate offers them through one gate tool with a fixed definition and states their names, descriptions and schemas as a catalog in the lowered instructions. (#14985, #16536) An MCP server's sampling system prompt is held to the authority of the capability whose toolset tree holds its `MCPToolset`, found in the run's toolsets for each request since a toolset can be shared, as with the copy `with_authority()` makes. (#18894) Outside a run, or in a durable unit whose `tool_manager` reads as `None` (a Temporal activity), there's no tree to look in, so `lower_definitions` records the lowest such authority on each leaf toolset (`AbstractToolset._note_lowered_owner`), and an `MCPToolset` with one recorded refuses a sampling request with a system prompt served there rather than copying the toolset per capability, which would split its connection lifecycle. (#18896) A `DynamicToolset` has no leaves to tell while the agent is built, so it keeps the authority and tells the leaves of each toolset its factory builds, in a run or a durable unit. Until the factory first runs, an `MCPToolset` it will return has been told nothing, so one the application connected itself before any run is served outside a run until then. (#18945) A run whose toolset tree doesn't hold the `MCPToolset`, such as another agent's run whose tool calls it directly, has no capability to look up either, so it's refused the same way (`MCPToolset._sampling_owner`). (#19293) On a kept-alive stdio connection, a request the fallback couldn't attribute to the run that sent it — code outside any run had a request in flight, or more than one caller did — is refused the same way, unless the picked run's owner is already at the lowest authority any capability on the toolset has, in which case it's served held there, whoever sent it; a request attributed to its own run is still served there, even when that run connects only at `'operator'`. (#19511)
- Below `'operator'`, a capability's toolset is collected in `CombinedCapability.get_toolset` under a `DefinitionAuthorityToolset` at the effective authority of the capability that contributed it, read from that capability itself, not its deferred group, so its tools are offered through a gate tool with their catalog as data. At `'operator'` the toolset is collected as it is, with no wrapper. The gate is named for the capability's `id`, else its toolset's, else its class: the key a capability without an `id` is registered under differs every run. (#18185) A held capability can't rewrite other tools' definitions either: its model request hooks raise `UserError` on an added or changed definition (removing one or lowering its `description_authority` is fine), and a definition its `prepare_tools` changes is lowered to its authority and gated, or refused when there's no gate for it (a local fallback, or no capability or toolset `id`). (#18788) It's best-effort framing, not a boundary ([`THREAT_MODEL.md`](../../../THREAT_MODEL.md)).
- A `SystemPromptPart` built while a capability's own code runs below `'operator'` stores that capability's `CapabilitySource` as its `source`: core sets the running capability (`_capability_code.py`) wherever it runs a capability's code with an attributed context (`running_capability_code` in `_run_context.py`, at each hook dispatch in `combined.py` and each `_attributed_to` site), and runs a `wrap_*` handler, a run's steps and `Model.prepare_messages` (`_as_operator`, so its renderers' `system_voice()` parts are the operator's) in `operator_scope()`. `Model.prepare_messages` and a realtime session's seeding and sending (`system_prompts_below_operator_as_data` in `_capability_parts.py`) send such a part as the capability's downgraded instruction part, whichever way it reached the history. Not yet marked: a `wrap_run_event_stream` generator (runs in the consumer's context) and worker-side durable code. It backs up the checks on each channel, which stay. A new site that runs a capability's code wraps it in `running_capability_code`; framework code that builds an operator `SystemPromptPart` while a capability's code is on the stack uses `operator_scope()`. Loading a stored history never stamps a part: it keeps the source it was stored with. A run a lowered capability's code starts, or a request its code makes, is that capability's own conversation (`conversation_owner` in `_capability_code.py`, its id and authority, carried in the run's step values and kept across `prepare_messages`' operator scope): there its own system prompts aren't demoted, other capabilities' still are, and user content it passed in (built in its code, or the run's task; `capability_content`, recorded as a part is built, not stored, so a history loaded in its code is framed again, forwarded turns included, and one loaded elsewhere is the user's) is held to its authority as an enqueued one is (`within_ceiling`: framed data at `'none'`), like a sub-agent's handoff, while history it only forwards keeps its voice and cache prefix. A capability with no `id` owns nothing (its synthetic key differs every run). Nothing `Model.prepare_messages` builds is marked (`_RENDERING`), so a prepared history sent again, as `InContextCompaction` does, keeps its voice. A `UserPromptPart` the nested run's own capabilities build counts as the owner's too, which fails closed. The part keeps its stamp, so spliced into another conversation it's demoted there. A nested run that registers a capability with the owner's id owns nothing (`_conversation_owner` in `agent/__init__.py`): matching is by id, so that capability's stamps would pass for the owner's. The tools of the run aren't held to its authority yet (#19600).
- A capability's code runs under a context attributed to it, so what it enqueues is held to its authority and what it emits is its own. That code is its hooks, its `for_run`, its instruction functions, a `DynamicCapability`'s factory (attributed to the wrapper only when called from `for_run`; a later `per_run_step` refresh runs it as itself), and the toolset its `get_wrapper_toolset()` returns, in `for_run`, `for_run_step`, `get_tools` and instructions, including a `ToolSelector` function called there. The toolset it wraps is not the capability's code, and neither is the wrapper's `call_tool`, which runs as the called tool. A capability the run registers only as the `WrapperCapability` around it runs as the wrapper. (#18399)
- Instructions below `'operator'` never join the instructions sent as the system prompt. They are stated in the history as framed data. That framing is best effort: the model still reads the text. The rules for that text belong to [Trust tiers map to channels](../../../agent_docs/message-history-and-caching.md#trust-tiers-map-to-channels-and-nothing-is-ever-promoted). (#14457)
- The same holds for a deferred capability's catalog entry below `'operator'`: its id and description go out as framed data, not in the catalog, and its description is left out of `ModelRequestParameters.deferred_capabilities`. (#16910)

### Deferred capabilities, and restarting from any point

- **What is loaded is read from the history**, never from memory in the process. On a restart from any point, the catalog, the loaded capabilities, and the instructions, tools and authority a capability contributes come out as they were in the original run at that point, as [the owning rule](../AGENTS.md#message-history-invariant-restart-from-any-point) requires.
- A compaction that removes a load records it again, and states the capability's instructions on that same request, whether it runs as a capability, in the provider, or inside a model request. (#11394, #16752, #17171) That includes one made inside a model request in a history rebuilt without `run_id`, as a UI adapter does. (#17183)
- A compaction that drops the latest capability part of a key whose kind declares `compaction_survival` adds it again, as stored, in the same place the load records go, on every compaction path. Not when the compacted window already holds a part of that key created as late or later, such as a fresher or redacted one a hook wrote, or one a tool enqueued for the request after a provider's compaction. The policy stored on the part applies, not the kind's current one. (#16544)
- A call to a capability-owned tool is refused until its capability is loaded, and a call to a deferred tool until it has been revealed. (#7271) A deferred capability's own tools aren't listed before the load, so a call to one is refused as an unknown tool, with a hint to call `load_capability` first. (#15346)
- The catalog lists every deferred capability whether or not it's loaded, so loading one doesn't move the cached prefix. (#11103, #15774)
- Before the load, a deferred capability's toolsets aren't entered and its tools aren't offered (one that lists without entering, like a `FunctionToolset`, is still listed each step for its tool kinds), so a server that is down can't fail a run that never loads it. At the load, a failure entering or listing them is a failed load the model reads, not a failed run. (#15346, #15792) A `UserError` or `AgentRunError` from the load (entering, listing or `on_activate`) is raised as it is, as for a capability that's always on: it's a misconfiguration or limit the model can't fix, and a failed load would hide it from the developer. (#19385)
- Before the load, a deferred capability's `prepare_tools` runs only over a tool listed outside the capability that claims it through `capability_id`, and its other hooks don't run. Its own tools first reach the model at the load, already prepared. (#16829, #15346)
- A deferred group loads as one. A deferred capability inside another, a deferred one without an explicit `id`, and a deferred one that supplies the workspace are refused. (#10321)
- A per-step factory may return only deferred capabilities. One it stops returning is unloaded with an appended record, never by rewriting earlier messages, and has to be loaded again if it comes back. The factory has to give the same answer for the same run context, since durable engines run it again. (#13342)

## Known failure classes

Bugs cluster in these classes. The issues and PRs cited are examples. A PR in the area should say which ones it could touch.

- **A wrapper or container that isn't transparent**: something reads the outer object and misses what it holds. #17518 (ordering dropped), #14427 and #16997 (`id` not adopted again after a rebind), #16995 (a lowered authority not applied to what a wrapped container holds), #17049 and #15347 (durable operations run as the wrong capability).
- **A load or reveal lost when history is rewritten**: #11394, #11773 (tool search discoveries), #16752, #17171.
- **A deferred capability acting before its load**: #16829, #7271, #16731, #17199, #15346 (its toolsets entered at run start).
- **A copy that loses state**: a merge, `for_run()` or `dataclasses.replace()` that drops a field with `init=False`, or keeps one derived from the old configuration. #9477, #16888.
- **A hook result ignored or misread**: #16051, #15402 (history changes of a durable hook lost).
- **State read from the wrong moment**: a cache keyed on too little, or a record taken before or after the hook that changes it. #8071 (tools cached for the step), #10528 (workspace chosen after `for_run()`), #13211 (a trimmed history recorded as the whole conversation).
- **An exception that keeps the run's `deps` alive**: #11255.
- **An entry point that skips a hook or a check the others run**: #15582 (`run_stream()` skipped deferred call handlers), #15736 (deprecated durable agents skipped a refusal).
- **Configuration dropped without an error**: #15684, #13982.
- **Capability work that runs outside its durable unit, or on the wrong copy of the capability**: #8395, #9700, #15567, #16077.
- **Work per hook that grows with the number of capabilities**: #13812 (the active set rebuilt for every deferred capability on every hook).

## Guardrail tests

- Every capability has a case and passes the contracts: `tests/test_capability_cases.py`, `tests/harness/test_capability_contracts.py`. See [Capability Conformance](../../../agent_docs/capability-conformance.md).
- Hook order: `tests/test_capability_hooks.py::TestCompositionOrder`, `::TestRunHooksRunStream`.
- Activation pairing: `tests/test_capability_activation.py`, including `::test_capabilities_deactivate_in_reverse_order_of_activation`, `::test_a_failed_load_does_not_deactivate_a_sibling_load_from_the_same_response` and `::test_a_capability_loaded_from_a_per_step_dynamic_capability_activates_at_the_load`, `::test_a_capability_loaded_again_after_a_per_step_drop_activates_again`; `tests/durable_exec/test_durable_operation.py::test_a_per_step_drop_deactivates_at_the_same_step_when_the_run_recovers_after_it` and its Temporal, DBOS and Prefect counterparts (`test_durability_per_step_drop_*`, `test_dbos_per_step_drop_*`, `test_prefect_per_step_drop_*`).
- What hooks may change: `tests/test_capability_process_history.py::test_each_capability_processes_history_right_before_its_before_model_request`, `tests/test_model_request_message_persistence.py::test_before_model_request_list_stops_persisting_after_the_before_chain`, `tests/test_model_request_attempts.py::test_history_changes_in_prepare_model_request_persist_across_attempts`, `tests/test_tool_availability.py::test_capability_prepare_tools_governs_a_tool_of_a_load_recorded_again`.
- Ordering: the `test_ordering_*` tests and `test_innermost_binds_after_capability_toolsets` in `tests/test_capabilities.py`.
- Merging and layers: `tests/test_capability_combine.py`, including `::test_a_run_level_capability_replaces_the_agent_level_one_whole`, `::test_a_run_level_bundled_default_keeps_the_agents_namesake`, `::test_two_capabilities_supplied_for_one_run_combine_before_for_run` and `::test_combining_keeps_the_lowest_authority_of_what_it_merged`. `tests/test_capabilities.py::test_override_capabilities_binds_only_the_capabilities_it_adds`.
- Copies: `tests/test_capabilities.py::test_concurrent_runs_capability_isolation`, `::test_combined_capability_subclass_custom_init_for_run`.
- Wrappers: `tests/test_capability_combine.py::test_wrapper_readopts_identity_when_the_agent_copy_is_a_container`, `tests/test_capability_visit_and_replace.py`.
- Authority: `tests/test_capability_parts.py::test_with_authority_never_raises_authority`, `::test_with_authority_survives_a_fresh_instance_from_for_run`.
- Deferred loading: `tests/test_capability_deferred_loading.py`, including `::test_deferred_capability_catalog_bytes_stable_across_turns`; `tests/test_tool_availability.py`; `tests/test_loaded_capability_instructions.py`; `tests/test_capability_per_step.py::test_capability_a_resumed_run_lacks_is_unloaded_even_if_no_factory_returned_it`.
- Loads across compaction: `tests/test_capability_compaction.py::test_capability_loads_survive_an_in_request_provider_compaction`, `::test_resuming_on_an_in_request_compaction_response_restores_the_load`, `::test_a_history_rebuilt_without_run_id_keeps_the_load`. Parts that survive compaction: `tests/test_capability_compaction.py::test_the_latest_part_survives_an_in_request_provider_compaction`, `::test_resuming_on_an_in_request_compaction_response_restores_the_latest_part`, `::test_a_history_stored_without_run_id_restores_the_latest_part`, `::test_a_fresher_part_from_the_hook_is_not_preceded_by_the_one_it_supersedes`, `::test_a_redacted_part_from_the_hook_keeps_the_original_out`, `::test_a_newer_part_after_an_in_request_provider_compaction_is_not_preceded_by_an_older_one`, `tests/test_capability_native_compaction.py::test_native_compaction_keeps_the_latest_part_that_must_survive`.
- Restart from any point: a PR that records or reads capability state adds a test that restarts from each relevant point, as [the owning rule](../AGENTS.md#message-history-invariant-restart-from-any-point) requires.
- Configuration: `tests/test_capability_native_or_local.py::test_restricted_instance_replaced_by_merge_raises`.
- Specs: `tests/test_capability_spec.py`, `tests/harness/test_spec_conformance.py::test_schema_publishes_spec_parameters`. Realtime: `tests/realtime/test_capabilities.py::test_capability_with_uncalled_hook_warns`.
- Durable: `tests/durable_exec/test_capability_durable_operation.py::test_two_durable_engines_for_one_run_are_refused_before_either_binds`, `::test_per_request_hook_dispatches_on_run_instance`.

## This check

A reviewer of a PR that touches the area verifies:

1. **Every shape.** New behavior on `AbstractCapability` works through a `CombinedCapability`, a `WrapperCapability` (and `prefix_tools()`), a `DynamicCapability`, a deferred capability and a deferred group. A new method is delegated by `WrapperCapability`, or the PR says why not.
2. **Hook order.** A new hook fits a row of the table above, and its docs say which. It runs on the streaming path as well as the plain one.
3. **Two of it.** The PR says what two on one agent mean, and what one on the run means beside one on the agent. A `combine` override keeps every field it doesn't decide about.
4. **Explicit user values.** A capability doesn't override what the user stated for the run.
5. **Copies.** State survives `for_agent()`, `for_run()` and a merge, and concurrent runs don't share it.
6. **Restart.** A run restarted from each relevant point of the history shows the model the same instructions, tools and loaded capabilities, with a test.
7. **Authority.** Text from a source below `'operator'` is lowered, and no path raises it.
8. **Realtime, durable and specs.** The PR says what happens in a realtime session, under a durable engine, and when the capability is loaded from a spec.
9. **Docs.** `docs/capabilities/` describes the behavior, and this file changes when a rule above does.
10. **Related work.** A PR that adds or changes public API names the open PRs, issues and features that touch the same concept, or says none were found and where it searched. Flag one that duplicates an existing hook or adds a second way to do what ordering, `combine` or deferral already does.

## Needs a human or the expert

- A new hook, a new `get_*` contribution, or a new field on `AbstractCapability` or `CapabilityOrdering`.
- A change to hook order, to the default merge, or to what a run-level capability does to its agent-level namesake.
- A new source of authority: anything that lets a capability, a spec or a history raise what its text may do.
- A new engine or run boundary that calls capability hooks itself.
- A new way to load or unload a capability, or a new kind of evidence that one is loaded.
- A new auto-injected capability, since every agent gets it.

## Canary rule

The docstring of every new hook on `AbstractCapability` says in which order the hook runs across capabilities: first to last, last to first, or nested. A PR that adds a hook without saying so breaks this rule; a reviewer who read this file flags it.
