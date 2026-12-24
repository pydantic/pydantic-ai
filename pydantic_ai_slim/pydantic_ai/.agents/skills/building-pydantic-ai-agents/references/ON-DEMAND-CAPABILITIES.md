# Capabilities on Demand

Read this file when designing progressive disclosure of any kind, when an agent has information it does not need on most turns, or when the user asks about deferred capabilities, capabilities on demand, `defer_loading=True` on capabilities, the `load_capability` tool, or how to keep a skill's tools hidden until the skill is loaded.

## Mental Model

Capabilities — instructions and/or tools, optionally with settings and hooks — can be loaded on demand for bundle-level progressive disclosure in Pydantic AI. The model initially sees a compact catalog of deferred capability `id` values, plus `description` values when provided, and the framework-managed `load_capability` tool. When the model calls `load_capability(id)`, Pydantic AI returns that capability's instructions; its function tools, native tools, and model settings are reflected on the next model request, and its hooks can fire for later hook points in the run.

Loaded function tools are recorded in durable message history with `ToolAvailabilityDeltaPart`. `load_capability` does this through the same public mechanism available to user tools: `ToolReturn(tools=[...])`. The executor deduplicates names in first-occurrence order, omits names already revealed, and places the delta immediately after the tool return in the same request. Treat it as framework control state: it records additions in `tools_added` and removals in `tools_removed`, while current tool definitions remain authoritative. Unknown and already-visible names are no-ops when rendered.

The unified rule is: an unrevealed deferred tool stays outside the model's usable context, and each provider's history-item reveal mechanism determines its wire representation. Provider adapters project the recorded control state without changing history:

- `tool_addition_mode='by_reference'`: Anthropic emits `tool_addition` with a `tool_reference`. The definition is declared with `defer_loading=True` once the capability's toolset has been entered at the load (it isn't listed before); mixed runs with a search surface withhold it until reveal, then append the deferred definition and reference it in the same request. Where the model takes standalone `defer_loading` and the run has no native tool search, every request of a run with a deferred capability that has tools (a toolset or an MCP server; not one that only loads instructions or settings) also declares a wire-only placeholder deferred tool, `pydantic_ai_deferred_tools` (reserved name; about 93 cached tokens on the newer Claude models, none on older ones), so the one-time deferred-tools preamble is in the prefix from the first request and no later reveal or newcomer moves it.
- `tool_addition_mode='with_definitions'`: first-party OpenAI Responses emits an appended `additional_tools` item containing the complete definition and does not add it to `tools`, except that on models before GPT-5.6 a request whose `tool_choice` names the tool declares it in `tools` instead and misses the prompt cache, unless `openai_previous_response_id` or `openai_conversation_id` is set (that request keeps the tool in the `additional_tools` item alone and gets a 400).
- `tool_addition_mode=None`: announce the change when the schema is visible, or synthesize a complete local `search_tools` exchange only when its result must reveal a schema that is still withheld.
- Decision models (`DecisionModel`, such as TypeSafe's Jev) can't fill a free-form `id`, so each capability that isn't active yet is a route of its own, labelled by its `id` and described by its `description`, and picking it calls `load_capability(id=...)` with nothing to fill. The ids come from the step's catalog on `ModelRequestParameters.deferred_capabilities` (a list of `DeferredCapabilityEntry(id, description, active)`, never sent to a model as it is), not from `load_capability`'s schema, so the wire a language model gets is unchanged. A custom model that builds its own request can read the same catalog. The catalog instruction, and changes appended to it, are left out of a decision model's framing and history.

Do not copy tool definitions into `ToolAvailabilityDeltaPart`.

### Tool-availability history portability

Stored history can describe availability through model-driven discovery or application-driven
control. Preserve that distinction when switching models:

| Stored representation | Anthropic, `tool_addition_mode='by_reference'` | Anthropic, `tool_addition_mode=None` | OpenAI Responses with native search, `tool_addition_mode='with_definitions'` | First-party OpenAI Responses without native search, `tool_addition_mode='with_definitions'` | OpenAI-compatible Responses, `tool_addition_mode=None` | Gemini, `tool_addition_mode=None` | OpenAI Chat Completions, `tool_addition_mode=None` |
|---|---|---|---|---|---|---|---|
| Local `search_tools` call and result | Native search | Native search | Native search | Local search + `additional_tools` | Local search | Local search | Local search |
| Anthropic native search | Native search | Native search | Native search | Local search + `additional_tools` | Local search | Local search | Local search |
| OpenAI native search | Native search | Native search | Native search | Local search + `additional_tools` | Local search | Local search | Local search |
| `ToolAvailabilityDeltaPart` | `tool_addition` | Native search | `additional_tools` | `additional_tools` | Announcement or local search | Announcement | Announcement |
| `search_tools` result with `metadata['discovered_tools']` | Native search | Native search | Native search | Local search | Local search | Local search | Local search |

**Native search** is a paired provider-native search call and result with the native search tool;
searchable deferred tools remain in the deferred corpus. **Local search** is a paired `search_tools` function
call and result with the local search tool; the revealed tool is eager in the function-tool list —
except on a `with_definitions` target, where a structured search result additionally rides an
`additional_tools` item and the revealed definition travels there instead of occupying a `tools`
entry (a plain-text legacy result has no structured discovery to carry, so it stays plain local search).
For a capability-only corpus, a provider-native availability change includes neither a search
exchange nor a search tool. In a mixed corpus, the search tool stays on the wire for the tools that
remain searchable; an Anthropic capability tool is appended as a deferred definition when its
`tool_addition` is emitted.

A genuine search records a query chosen by the model and the matches it received. Never rewrite it
as `tool_addition` or `additional_tools`, which would recast discovery as application-driven
control. Use those provider-native control items only for `ToolAvailabilityDeltaPart`. Where the
target has no availability-change primitive and the schema is already visible, announce
`The following tool(s) are now available: {names}`, naming only identifier-shaped tool names
(`[A-Za-z0-9_-]{1,64}`) and counting any others instead (`{count} more tool(s) are now available`).
Synthesize a complete local search exchange only
when its result must reveal a schema that is actually withheld; the tool must not remain locked
behind `defer_loading`.

Be opinionated: review every capability for whether `defer_loading=True` would benefit the system before accepting eager loading. If the model does not need a piece of information, a specialist instruction set, or a tool schema on most turns, do not put it in the eager prompt by default.

Use this for specialist behavior where instructions and tools should travel together:

- support workflows such as refunds, returns, account management, or fraud review
- domain-specific tool bundles where most requests need only one bundle
- agents that would otherwise load many capability instructions and tool schemas on every turn

Use tool search instead when the agent has a large flat tool catalog and the model should discover individual tools. Tool search uses `search_tools`; capabilities on demand use `load_capability`.

## Opinionated Design Rules

- Treat `defer_loading=True` as a design question for every capability, not a niche option users must ask for.
- Keep the base agent prompt small: identity, task boundaries, global safety, and the routing instruction needed to decide what to load.
- Put specialist runbooks behind capabilities on demand when they are useful only for a subset of requests.
- Put broad tool catalogs behind tool search when the tools are individually discoverable and do not need shared instructions.
- Keep hot-path tools and universal instructions eager when they are used most turns.
- Prefer a few coherent capability bundles over dozens of tiny capabilities that force the model to plan its own dependency graph.
- Do not hide information the model needs to decide which capability to load; that belongs in the capability description or always-on routing instructions.

## Minimal Pattern

Every deferred capability needs a stable explicit `id` and `defer_loading=True`. A concise `description` is optional; add one when the `id` alone is not enough for routing.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import Capability

refunds = Capability(
    id='refunds',
    description='Refund policy tools and instructions.',
    instructions='Use the refund policy before answering refund questions.',
    defer_loading=True,
)


@refunds.tool_plain
def lookup_refund_policy(order_id: str) -> str:
    """Look up whether an order is eligible for a refund."""
    return f'{order_id} is eligible for a refund for 30 days after purchase.'


agent = Agent(
    'anthropic:claude-sonnet-4-6',
    name='support_agent',
    instructions='Answer as a support assistant.',
    capabilities=[refunds],
)
```

`Capability` is a convenience helper for simple bundles of instructions, descriptions, function tools, and toolsets. It accepts callable descriptions, dynamic instruction functions, and dynamic toolset functions. Use a custom `AbstractCapability` for model settings, hooks, native tools, wrapper toolsets, reusable public behavior, or custom per-run logic. Wrapper toolsets are applied during per-run toolset assembly, and a deferred capability's wrapper applies before the load too, so one that hides or guards the agent's tools keeps doing so. Only the tools the wrapper adds (ones the toolset it wraps doesn't have, including tools it renames) aren't listed until the capability loads, so calls to them are refused as unknown tools; if other wrapper behavior, such as rewriting tool definitions, should wait for the load, gate it inside the wrapper with `ctx.active_capability_ids`. Harness `CodeMode`, `IPythonCodeMode` and `ToolBridge` only move the agent's tools behind tools of their own, so while one of them is deferred and not loaded its wrapper is skipped and the agent's tools are offered as without it.

To defer existing capabilities together (built-in, harness, or custom ones), wrap them instead of rebuilding them as one bundle: `CombinedCapability([WebSearch(), WebFetch()], id='web-research', description='...', defer_loading=True)`. Loading `web-research` activates every member at once. Each member keeps its own ordering position among the agent's capabilities. A `CombinedCapability` without `defer_loading=True` is only a grouping and is merged into the agent's capabilities.

Wrapping or repeating a deferred capability keeps it deferred. A wrapper such as `PrefixTools` takes the wrapped capability's `id`; one given its own `id` (`PrefixTools(refunds, prefix='refunds', id='prefixed-refunds')`) is deferred under that `id`, even with `defer_loading=False`. Two capabilities merged under one `id`, such as `WebSearch(defer_loading=True)` and `WebSearch()`, are deferred if either is, in either order.

To keep a skill's tools hidden until the skill loads, wrap the skill's Markdown body in `Capability(id=..., description=..., instructions=body, toolsets=[...], defer_loading=True)`; no subclass is needed. The Pydantic AI Harness `Skills` capability delivers instructions only. A capability like this sits alongside `Skills` in the same catalog, but its `id` must differ from every skill name `Skills` exposes, or the run fails.

## Runtime Semantics

Initial request:

- deferred capability instructions are not included
- a deferred capability's toolsets (function tools, MCP servers, dynamic toolsets) are not entered until the capability is active, and are not offered before it: no connection, container or browser starts, and a dynamic toolset's function doesn't run, for a capability that is never loaded. A function toolset's tools (and their `prepare` callbacks) are still listed before the load, each step, to read their tool kinds, but nothing is entered or connected. They're entered once, inside the `load_capability` call (which lists them and names their tools in its return), when code loads the capability with `ctx.load_capability()`, or at the first step of a later run whose history loaded it, and they exit with the run. `async with agent` doesn't enter them. A toolset that can't be entered fails the load readably (the model sees the capability id and the error's type, never its message, which stays chained onto the `ModelRetry`/`ToolFailed` for logs and traces; the capability stays unloaded, the run goes on, a later load retries; on a durable engine that doesn't record that failure, the error fails the attempt instead, for the engine to retry; a `UserError` or `AgentRunError` always ends the run, as for a capability that's always on); a failed load from code raises where the load is applied. The connect timeout is the toolset's own (`MCPToolset(init_timeout=...)`). Their tools aren't known before the load, so calling one by name earlier is an unknown tool
- the capability's `prepare_tools` doesn't run over its tools before the load: they're first declared at the load, already prepared, so a tool it hides or a description it redacts never leaks. Before the load it runs only over a tool listed outside the capability that claims it (its `capability_id`), with `ctx.capability_active` set to `False`, and can hide or rewrite that tool but not add one
- capability-owned tools are hidden but never searchable, so when every deferred tool is capability-owned no tool search is advertised at all — not the provider's and not the local `search_tools` function. Anthropic declares those capability-only definitions with `defer_loading=True` once the capability's toolset is entered at the load; OpenAI Responses leaves them out of `tools` and reveals them through `additional_tools`
- adding a standalone `defer_loading=True` tool restores search for that searchable tool. Capability-owned tools stay off the wire until reveal; on Anthropic the revealed definition is appended with `defer_loading=True` beside its `tool_addition`. Search stays fully native — server-executed strategies included — because there is nothing hidden on the wire for a query to surface
- the deferred-capability catalog steers the model to load a capability rather than search for its tools, but only in runs that actually have a search surface (a searchable standalone deferred tool); capability-only runs get catalog wording with no mention of searching
- non-deferred capabilities are **active** without ever being loaded: `loaded` means the model called
  `load_capability` (or code called `ctx.load_capability()`), `active` means the contributions are in force. `ctx.active_capability_ids` is
  non-deferred ∪ loaded, so an always-on capability is in it while never appearing in
  `ctx.loaded_capability_ids`
- the framework adds `load_capability` if any deferred capability the model can load exists (not one with `model_loadable=False`), or a `DynamicCapability(per_run_step=True)` that may return one later

When `load_capability` succeeds:

- the call is typed as a capability-load message part
- the return confirms the load; the capability's resolved instructions and its owned toolsets' instructions follow it as an `InstructionDeltaPart` in system voice
- the capability id appears in `ctx.active_capability_ids` from the *next* step onwards, not within the step that loaded it — both sets are derived from message history before each model request
- only the first `load_capability` call for an id in a response loads it; later calls for that id in the same response get a retry prompt, while a load of an already-active capability succeeds as a no-op whose return confirms it is already active
- a call with an unknown id gets a retry prompt listing the ids of every on-demand capability the model can load, sorted
- tools owned by the loaded capability become visible, and callable, on later steps
- `load_capability` remains visible so the tool set stays stable

The `load_capability` return only confirms the load: `{"message": "Capability '<id>' loaded. Its instructions, if any, follow."}`, whether or not it has instructions, so loading doesn't resolve them a second time. The request after it states the capability's instructions as an `InstructionDeltaPart(id='capability:<id>')` right after the return, which models receive in the system voice: a native mid-conversation system message where the provider has one, `<system>` text in the tool result's turn elsewhere. Don't put a capability's instructions in its tool result as well: models then treat them as tool output, which a user or a later tool result can talk them out of. Before every model request the instructions are resolved again. They never enter the prefix: `before_model_request` hooks see them in `ModelRequestParameters.instruction_parts`, addressed beneath the block `capability:<id>`, with `instruction_visibility_of(part) == 'via_history'`, and the framework removes them before calling the model. When the joined text differs from what the model last received, the change is appended as another `InstructionDeltaPart`, whatever the parts' `on_change` policy; empty instructions, or a capability no longer configured, withdraw the block. A compaction that removes the load's record would end the load, so after every compaction, whichever capability compacted, Pydantic AI records each load it removed again right after the compaction's part, as a `CapabilityLoadDeltaPart` and the reveal of its tools, and the capability stays loaded. Histories from earlier versions carry the instructions in the load return, which still seeds the block without being sent again. Realtime sessions have no delta channel, so there the load return still carries the instructions.

Application code can load a deferred capability itself with `ctx.load_capability(capability)`, a plain (not async) method, passing the capability's `id` or instance ([docs](https://pydantic.dev/docs/ai/capabilities/on-demand/#loading-from-code)):

- **Where:** whenever a model request follows: from a tool function (sync or async), a tool hook such as `after_tool_execute`, or `after_model_request` on a response with tool calls the run executes (not only an output tool's), which load it on the next request, after the tool results, and from a `before_run` hook, which loads it in full on the run's first request, or a `before_model_request` hook, which gives the request being prepared the capability's tools and instructions (its model settings, native tools and hooks apply from the next request).
- **What it records:** no `load_capability` call, so it works when the request has no `load_capability` tool. The request it takes effect on gets `CapabilityLoadDeltaPart(loaded=[<id>], tool_call_id=<the tool call that loaded it, or None from a hook>)`, then `ToolAvailabilityDeltaPart(tools_added=<its tools>, tool_call_id=...)` if it has tools, the reveal a successful `load_capability` call leaves after its return: one pair per load, in load order. The model never sees the `CapabilityLoadDeltaPart`. Content the tool enqueues goes right after its result, ahead of the records. Versions without the part can't load a history containing it. The capability's instructions are then stated as an `InstructionDeltaPart`, as after a model load.
- **When it takes effect:** on the model request that follows, and it survives resumption. It rides along with that request and never causes one: if a tool's step ends the run (a tool call needs approval or is deferred, or output is produced), the load is discarded. Resuming doesn't rerun that tool, so to have the capability after an approval, load it from the approved tool, from `after_tool_execute`, or from `before_run`, which run on resume. On a run resumed with `deferred_tool_results` or from a history ending in a response with tool calls, a load from `before_run` is recorded on a request marked as part of the pause, ahead of the calls the run executes, so the capability's tool hooks see them. A load from a tool attempt that then raises `ModelRetry` still counts.
- **Return value:** `True` if it queued the load; `False` if the capability is already active or already being loaded (by an earlier call, a parallel tool call, or the model's `load_capability` call in the same response, in which case the capability only loads if the model's call succeeds).
- **Errors:** `UserError` for an unregistered capability, a non-deferred member of an unloaded deferred group (load the group instead), where no model request follows (e.g. `after_model_request` on a final response, `after_node_run`, `after_run`), from an output tool, or in a realtime session (where the model's `load_capability` tool still works: for a capability that contributes tools, on a model whose realtime profile sets `supports_tool_updates`). A capability whose toolset can't be entered raises that toolset's error where the queued load is applied.
- **Durable execution:** it raises inside an activity, step, or task. Temporal and Prefect run tool functions there, as DBOS does for MCP and dynamic-toolset tools. DBOS plain function tools run in the workflow and can load; a tool you decorate with `@DBOS.step` isn't detected, so don't load from it, or the load is lost on recovery. Tool hooks, `before_run`, `before_model_request` and `after_model_request` run in workflow or flow code on all three engines, so load from those there; the hook fires for every tool call, including `load_capability` itself, so check `tool_def.name`.
- **Compaction:** Pydantic AI Harness's compaction strategies record every load they remove again after the summary, a load from code included, as a `CapabilityLoadDeltaPart` plus the `ToolAvailabilityDeltaPart` revealing its tools. Pydantic AI does the same after provider compaction, `AnthropicCompaction` and `OpenAICompaction` included, also in a history rebuilt without `run_id`, such as by a UI adapter or a store that drops metadata.

Application code can unload a deferred capability with `ctx.unload_capability(capability)`, the mirror of `ctx.load_capability`, with `reloadable: bool = True` (a plain method; same places, same `UserError`s for no-request-follows, output tools, realtime and durable activities; [docs](https://pydantic.dev/docs/ai/capabilities/on-demand/#unloading-from-code)):

- **What it records:** on the request it takes effect on, an `InstructionDeltaPart(id='capability:<id>', content=None)` withdrawing the block at the authority it was stated with (nothing if it was never stated), then `CapabilityLoadDeltaPart(unloaded=[<id>], reloadable=<bool>)`, then `ToolAvailabilityDeltaPart(tools_removed=<its tools>)` if it has tools (omitted from serialization while empty). From `before_run` on a run resumed with `deferred_tool_results` or from a history ending in a response with tool calls, it's recorded on a request marked as part of the pause, after that response and ahead of the calls the run executes, so a call to its tools is refused. The model is told in an appended note ("Capability X was unloaded; it's available again via `load_capability`.", or "...was unloaded and is no longer available."). Earlier messages are never rewritten. Every model is also told "The following tool(s) are no longer available: ...". Each state key the capability stated or enqueued is withdrawn with a `StatePart(withdrawn=True)` on the request the unload is recorded on (from a `before_model_request` hook, which runs after state is collected, the withdrawal is added after the hooks, on that same request), and stated again when it's loaded again. A `DynamicCapability` that stops returning a capability records a `CapabilityLoadDeltaPart` without `reloadable`, and its tools, which leave the request, are recorded as removed like any tool that leaves mid-run.
- **Tools:** the definitions and reveals stay in what the model was offered, so the cached prefix holds (an unload with `reloadable` set doesn't end the reveals); calls to them are refused with a tool error. Native removal (Anthropic `tool_removal`, Gemini `removed_tools`, OpenAI `allowed_tools`) isn't used yet. Hooks and model settings stop applying from that request, `prepare_tools` included: the tools keep the definitions the model was last given, as that hook left them (redactions stay, hidden tools stay hidden), also on a run restarted from that history. For a toolset that has to be entered to list its tools, like an MCP server or a `DynamicToolset`, which isn't entered again while the capability is unloaded, the unload's record stores the definitions themselves (not just what `prepare_tools` changed), and later runs offer them as they are. When the definitions can't be offered again unchanged (a deploy changed the tools of a toolset that lists without being entered, or another capability's `prepare_tools` keeps varying them), the capability's tools are left out of the request, which moves the cached prefix; calls are still refused.
- **Reloading:** with `reloadable=True` the capability stays in the catalog and the model's `load_capability` loads it again; with `reloadable=False` the catalog leaves it out and `load_capability` refuses it. Code reloads either with `ctx.load_capability()`, which makes it reloadable again. A reload records its tools as added again. Unloads live in history: your code regenerating from an earlier turn (passing a shorter `message_history`) drops later unloads, `reloadable=False` included; a UI adapter holding the history (`manage_message_history='server'` or `conversation_store`) re-records a `reloadable=False` unload that a client's edit or regenerate of an earlier message cuts off, but drops a cut-off reloadable one.
- **Return value:** `True` if queued; `False` if the capability isn't loaded, its unload is already queued, or the model's own `load_capability` call in the response being handled is loading it. A `reloadable=False` call that finds the unload already queued still makes it non-reloadable. Unloading a load that's still queued cancels it (and loading an unload that's still queued cancels that); nothing is recorded.
- **Errors:** `UserError` for an unregistered capability, one that isn't deferred, a member of a deferred group (unload the group), and the same places `load_capability` can't be called; also from `before_run`/`before_model_request` when the request only continues a suspended response, and from `after_model_request` on a suspended response (unload from the next step; `ctx.load_capability()` there doesn't raise, but its load is discarded, so load from the next step too).

Set `model_loadable=False` on a deferred capability that only application code may load or unload, such as an admin toolset your server grants from session state ([docs](https://pydantic.dev/docs/ai/capabilities/on-demand/#host-only)):

- **The model can't load it:** it's never in the catalog (nor in decision models' `deferred_capabilities`, nor stated as data below `'operator'`), `load_capability` answers its `id` as unknown, and a call to one of its tools before it's loaded is refused as not available, without pointing the model at `load_capability`. An agent whose deferred capabilities are all like this gets no `load_capability` tool and no catalog.
- **Only a `CapabilityLoadDeltaPart` loads it**, the record `ctx.load_capability()` leaves: a `load_capability` exchange for it in history loads nothing (a forged one, or one from before it was host-only), compaction doesn't record such an exchange again, and runs drop a client's loads of it (sanitized history, UI adapters). So a load from code survives resuming only in server-held history: when the client holds the history, the load comes back as the client's and is dropped, so load it again in each run from `before_run`, based on state the server holds.
- **Unloads are revocations:** `ctx.unload_capability()` records `reloadable=False` whatever is passed, so the note and tool refusals say it's no longer available.
- **Setting it:** `model_loadable=False` requires `defer_loading=True` (without it the capability would be always on, so `Capability(...)` and the run raise `UserError`). It's not a constructor argument of `AbstractCapability` (so not part of agent specs); pass `Capability(..., model_loadable=False)`, declare `model_loadable: bool = field(default=False, init=False)` on a dataclass subclass (a plain `= False` default makes it a constructor argument, and so part of the subclass's spec), or set the attribute. Wrappers adopt a wrapped `False` with `defer_loading` and never lose their own `False`, merges keep `False` if any part has it, and a fresh instance from `for_run`/`for_agent` keeps it.

Code driving a run with `agent.iter()` loads and unloads from outside any hook with `AgentRun.load_capability(capability)` and `AgentRun.unload_capability(capability, *, reloadable=True)`: plain methods, safe from any thread, before the first step, between steps, or while a step runs, as for a UI toggle ([docs](https://pydantic.dev/docs/ai/capabilities/on-demand/#loading-and-unloading-from-your-application)):

- **What it records:** the same records as `ctx.load_capability()`/`ctx.unload_capability()`, also for a `model_loadable=False` capability, whose unloads are `reloadable=False`.
- **Where it applies:** before the next request is prepared, or, for a change made while the model answered, before the response's calls run: on a request marked as part of the pause right after the response, merged with the results request on the wire (results first), with its instructions stated on the next request. So the capability's `before_tool_execute` sees those calls. The same holds before the calls of a resumed run and of a suspended response's continuation.
- **Calls not yet started:** a change queued while a response's calls run refuses each call that hasn't started with a tool error, "The application changed the active capabilities, so this call wasn't run. Call it again.", which doesn't count against the tool's retries. Calls already running finish.
- **Return value:** answered against what was loaded at the last step boundary: `False` for a load of a capability loaded then or already queued, or an unload of one not loaded then or already queued. A load cancels a queued unload, and an unload a queued load. If the run ends before the change applies, a load is dropped and an unload is recorded at the end.
- **Errors:** `UserError` after the run ended, for an unregistered capability, or for one that isn't deferred (always-on, or a deferred group's member). Also `UserError` in a run started inside a durable workflow or flow, from any thread: change capabilities from a capability hook there (`ctx.load_capability()` in `before_run`). No `AgentRun` exists in a realtime session.
- `ctx.unloaded_capability_ids` (`dict[str, bool]`, id to whether the model can load it again) lists the capabilities code unloaded and nothing loaded since, read from history, so a `before_run` that turns a mode on for a new conversation can leave it off once the user switched it off. A reloadable unload drops out once a compaction removes its record, so a mode that must stay off across compaction is unloaded with `reloadable=False` or is `model_loadable=False`.

Use `ctx.is_tool_available(tool_def)` when a wrapping toolset needs to decide whether a definition it holds is currently visible. The definition form remains reliable inside `get_tools`; the name form looks in the current resolved `ctx.tools` snapshot and is intended for model-request hooks and tool execution.

Message history matters. Loaded capability state is reconstructed from each load's record: the model's exchange, or else a delta. A model's load is recorded by its matching `LoadCapabilityCallPart` and `LoadCapabilityReturnPart` pair and writes no delta; a load from code, which has no exchange, is a `CapabilityLoadDeltaPart`. A later `CapabilityLoadDeltaPart` naming the capability in `unloaded` ends either kind of load. One without `reloadable`, from a `DynamicCapability` that stopped returning the capability, also ends the reveal the load left (the `ToolAvailabilityDeltaPart` carrying the `load_capability` call's ID, or the one right after the load's `CapabilityLoadDeltaPart`): that reveal is no longer rendered, and the capability's tools count as revealed again only once a later load reveals them. An application's unload (`reloadable` set) keeps the reveal, so the tools stay in what the model was given and calls to them are refused. Revealed function-tool state is reconstructed from `ToolAvailabilityDeltaPart.tools_added`. A history processor must preserve the deltas or the complete capability-load pairs from which Pydantic AI can reconstruct them. If it removes both representations, the capability unloads and its tools become hidden again; a load from code is only its `CapabilityLoadDeltaPart`. An application's `reloadable=False` unload that a processor drops is recorded again in the history it returns, as after compaction, so the model still can't load the capability. A processor that *adds* a complete load pair activates that capability for the request it is processing, not the next one: its `prepare_tools` runs before any of its tools are dispatched, so a capability using `prepare_tools` as a permission filter still governs them.

A `CompactionPart` resets both forms of prospective derived state at its exact position, so future requests load and reveal capability tools again. For a call in the response currently being dispatched, pre-boundary evidence still counts when the serving provider did not honor that boundary on the request wire; otherwise a call without visible load evidence is refused with a "not available yet" retry naming the capability to load. When that pre-boundary evidence does admit the call, the owning capability counts as active for that dispatch, so its `prepare_tools` and tool hooks run over the call — a capability filtering its own tools governs them on whatever evidence authorized them. `ctx.loaded_capability_ids` still reads the conservative window, so it can be empty there.

## Dynamic Descriptions and Instructions

Use `get_description()` when the catalog text depends on run context. Return a callable (with or without `RunContext`) that produces the description string. Use dynamic instructions when a loaded capability's instructions need deps or current run state; each change is appended to history, so avoid text that changes on every request, such as a timestamp.

```python
from dataclasses import dataclass

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability


@dataclass
class SupportDeps:
    plan: str
    account_id: str


@dataclass
class AccountCapability(AbstractCapability[SupportDeps]):
    def get_description(self):
        def describe(ctx: RunContext[SupportDeps]) -> str:
            return f'Account-management tools for {ctx.deps.plan} plan customers.'

        return describe

    def get_instructions(self):
        def load_instructions(ctx: RunContext[SupportDeps]) -> str:
            return f'Use account ID {ctx.deps.account_id} for account-management tools.'

        return load_instructions


account_capability = AccountCapability(id='account-management', defer_loading=True)
```

## Capabilities That Change During a Run

`DynamicCapability(func, per_run_step=True)` calls `func(ctx)` at the start of the run and again ahead of each step, like `DynamicToolset(per_run_step=True)` ([docs](https://pydantic.dev/docs/ai/capabilities/on-demand/#per-step)). It may only return on-demand capabilities (`defer_loading=True` with an `id`), a `CombinedCapability` of them, or `None`; an always-on capability, or one with native tools, a `get_wrapper_toolset` wrapper, or `@durable_operation` methods, raises `UserError`.

- A capability that first appears at a later step joins the catalog through an appended `InstructionDeltaPart` for `capability:deferred_capabilities`; the prefix instructions and the `load_capability` definition stay byte-identical, since `load_capability` is offered from the first request.
- The model loads it with `load_capability`, or code with `ctx.load_capability(id)` from the step it appears on; the history records are the same as for a capability registered at run start.
- One the function stops returning leaves the catalog through an appended change. If it was loaded, it's unloaded: its instructions are withdrawn with an empty `InstructionDeltaPart`, its tools leave the request (a prefix change on most providers, as for any removed tool), and that step's request appends `CapabilityLoadDeltaPart(unloaded=[<id>])` after the withdrawal; earlier messages are never rewritten. Returned again later, it's in the catalog but not loaded: the model calls `load_capability` again, or code calls `ctx.load_capability()`, and that load writes a fresh reveal of its tools.
- Derive the result from the run context, preferring server-held state on `ctx.deps` over `ctx.messages` (a client can forge history) for anything that grants access, so resuming a conversation or replaying a durable run returns the same capabilities and finds their loads in history. Returning the same instance as the previous step keeps it (state, MCP connections); a new instance replaces it.
- Its instructions, tools, model settings, hooks and event listeners apply once loaded; hooks dispatch at the `DynamicCapability`'s position. A compaction that records loads again after its summary does so for these capabilities too.

## Composition Rules

- Capability `id` values must be unique in a run.
- Deferred capability ids must be explicit and stable; auto-generated ids are rejected because history replay cannot rely on them.
- `load_capability` is reserved when any deferred capability exists.
- Deferred capability instructions and model settings activate only after the capability is loaded, and so do its toolsets: put resources a capability's tools need in an owned toolset's `__aenter__`, so they start at the load, not at run start.
- `before_run` and `wrap_run` run only for capabilities active when the run starts, and aren't run late for one loaded mid-run. Set up and tear down what a deferred capability needs in `on_activate` and `on_deactivate`, which fire when it becomes active (in the `load_capability` call, with its toolsets entered; or where a load from code takes effect) and when an unload takes effect or the run ends, even on failure or cancellation. Reloading starts a new activation. A raising `on_activate` fails the model's load readably and leaves the capability unloaded. Don't start resources in `__init__`, `for_run` or `before_run`.
- Both function and native tools defer with the capability. Deferring a native tool delays its definition entering the request, which breaks the prompt-cache prefix on load — only worth it for tools that materially bloat the prompt.
- A deferred capability cannot contain another deferred capability; pass the inner one to the agent separately if the model should load it on its own.
- Capability-level `defer_loading=True` gates the bundle as a unit. Once the model loads the capability, all tools owned by that deferred capability become visible together. Use tool-level `defer_loading=True` outside a deferred capability when individual tools should stay behind `search_tools`.

## Choosing Between Deferral Mechanisms

Capabilities on demand (`load_capability`) and tool search (`search_tools`) are covered above. The third mechanism is **deferred tool calls**: use these when the issue is execution timing, approval, or external execution. Deferred tool calls decide whether a *visible* tool call can run now; they do not control whether the model can see a capability.

When in doubt: "Would a high-quality answer to most user prompts get worse if this information were absent until requested?" If no, recommend progressive disclosure.
