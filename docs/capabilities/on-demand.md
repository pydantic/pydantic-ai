---
description: "On-demand capabilities, also called deferred capabilities, load like Agent Skills: the model sees a one-line catalog entry and pulls in instructions and tools only when needed, so you can hide or gate tools until a skill is loaded (progressive disclosure)."
---

# On-Demand Capabilities

A capability is a bundle of instructions and/or tools, optionally with settings and hooks. A multi-workflow agent normally sends every workflow's instructions and tool schemas on every turn, and applies every workflow's settings and hooks for the whole run — even though most requests need just one workflow. That cost grows with each workflow you add: more input tokens, and worse tool selection once the visible tool set passes the ~30–50-tool mark where models start picking the wrong one (the same pressure behind [tool search](../tools-advanced.md#tool-search)).

Mark a [capability](overview.md) with `defer_loading=True` and give it a stable `id`, and it becomes an on-demand capability, also called a deferred capability: it collapses to a one-line catalog entry — its `id` plus an optional `description` — that the model pulls in on demand. Its instructions and tools stay hidden until the model loads it, which gives you progressive disclosure of tools as well as instructions. (Deferred capabilities are unrelated to [deferred tools](../deferred-tools.md), which pause individual tool calls for approval or external execution.) The minimal setup is:

```python {title="on_demand_capability.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import Capability

refunds = Capability(
    id='refunds',
    description='Use for refund eligibility, refund status, or processing a refund.',
    instructions='Always confirm the order ID before issuing a refund.',
    defer_loading=True,
)


@refunds.tool_plain
def refund_status(order_id: str) -> str:
    """Look up the refund status for an order."""
    return f'Order {order_id}: refund issued on 2026-05-01.'


agent = Agent(
    'openai-responses:{{ openai:medium.name }}',
    instructions='You are a customer support assistant.',
    capabilities=[refunds],
)
```

On the first turn, the refund workflow is collapsed to a catalog entry. The model sees its base instructions, the framework-managed `load_capability` tool, and the catalog appended to the instructions:

```text
<pyai:context id="capability:deferred_capabilities">
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Use for refund eligibility, refund status, or processing a refund.
</pyai:context>
A later <pyai:context> element with the same id replaces the earlier one and stays in effect until replaced again.
```

The catalog is tagged so that when it changes between runs of a conversation, for example because a capability was added, the change is [appended](../agent.md#appending-instruction-changes) instead of rewriting the cached prompt.

The model does not receive the refund instructions or the `refund_status` tool definition yet, so it has no reason to call the tool. Depending on the active model, Pydantic AI may also send provider/tool-search plumbing to preserve the hidden state; that plumbing does not expose the refund tool definition until the capability is loaded. The exchange unfolds across model requests within a single `agent.run_sync` call:

1. **Request 1.** The model sees the catalog above and the user's prompt. It calls the `load_capability` tool with `id='refunds'`.
2. **Load.** The tool result only confirms the load. Pydantic AI then states the capability's instructions — *"Always confirm the order ID before issuing a refund."* — right after it, in a system message, and exposes the `refund_status` definition on the next request.
3. **Request 2.** The model now sees those instructions in history and `refund_status` in its tool list. It calls `refund_status(order_id='ABC-123')` and answers the user from the result.

If the capability's instructions change after it loads — a dynamic [`@refunds.instructions`][pydantic_ai.capabilities.Capability.instructions] function returns something new, or the instructions in code are edited between runs of a conversation — the change is [appended](../agent.md#appending-instruction-changes) to message history as an update for the block `capability:refunds`, holding the capability's complete instructions, or a diff against the text the model last received when that's shorter. The earlier statement isn't rewritten, so the cached prompt is kept. A capability whose instructions become empty, or that the agent no longer has, is withdrawn the same way. A `before_model_request` hook that leaves a loaded capability's parts out of `instruction_parts` doesn't affect it: the instructions are delivered as they resolved, changes included. To withdraw the block, keep its parts with empty content. Every loaded capability's changes are tracked, whatever the [`on_change`][pydantic_ai.messages.InstructionPart.on_change] policy of its instructions: a loaded capability's instructions are never in the prefix, so there is nothing to rewrite. An instruction function that returns something different on every request, such as the current time, appends an update to every request.

Already-loaded capabilities stay loaded for the rest of the run, so the model never needs to re-open one, unless a [per-step function](#per-step) stops returning it. A `load_capability` tool call for a capability that is already active is answered with a successful result confirming it is already active, and its instructions aren't stated again; a call for one that an earlier call in the same response already loads is answered with a retry prompt. A call with an id that isn't an on-demand capability is answered with a retry prompt listing the ids the model can load.

Searching cannot reveal a capability-owned tool: it stays hidden until its capability loads. In runs that also have searchable deferred tools, the catalog explicitly steers the model to load the capability rather than search for its tools; in capability-only runs — where no search surface exists — the catalog omits any mention of searching.

Loading activates the whole bundle, not just instructions: the capability's function tools, model settings, and lifecycle hooks come live together (see [What you can defer](#what-you-can-defer)). It's a one-line change to a capability you already register, it works on [every provider](#cross-provider-behavior), and it [survives history replay](#resumable-across-runs).

!!! note
    The `load_capability` tool name is reserved whenever an on-demand capability the model can load is present. Capability `id` values must be stable — set one explicitly unless the capability derives a stable `id` itself, as [`MCP`][pydantic_ai.capabilities.MCP] does from its server URL. See [Resumable across runs](#resumable-across-runs).

!!! note "Loaded instructions are system voice"
    A loaded capability's instructions are stated in a mid-conversation system message, where the model supports one (Anthropic's `system` role on models that accept it, OpenAI's `system` message), and as `<system>`-tagged text in the same turn as the tool result everywhere else. Models treat that voice as yours, and hold to it against a user asking for an exception or a tool result claiming to replace it, where instructions in a tool result can lose. Like other [instruction changes](../agent.md#appending-instruction-changes), they stay in server-side history: a [UI adapter](../ui/overview.md) doesn't send them to the client, and when a client sends its history back (which we recommend against: [keep the history on the server](../ui/overview.md#keeping-the-history-on-the-server)), the next request states the capability's current instructions again on the request holding the load (the `load_capability` result, or the record [`RunContext.load_capability`][pydantic_ai.tools.RunContext.load_capability] leaves), where server-held history states them, and appends later changes after its latest message. Every request built from the same client history then carries them in the same place, so the cached prefix holds as long as the instructions don't change. Their text always comes from the capability: the client's history decides only which loads it holds. Only history that went through [`sanitize_messages`][pydantic_ai.messages.sanitize_messages], as a UI adapter's does, gets a statement restored: server-held history, including history saved by an earlier version, is never rewritten, and text a load's instructions gain later is appended after the latest message. A client's history can't tell a load whose instructions were empty from one whose statement it dropped, so there the statement of a capability whose instructions were empty at the load moves onto the load's request once, when they first gain text.

    That makes a capability's `get_instructions` and `get_description` the operator's channel: never return content you don't control through them, such as files read from an untrusted workspace, since the model gives it your authority.

    In a [realtime session](../realtime/overview.md), which has no channel for mid-conversation instructions, the `load_capability` tool result still carries them.

    A `before_model_request` hook still sees a loaded capability's instructions in `ModelRequestParameters.instruction_parts`, each addressed beneath the capability's block (`capability:refunds`, or `capability:refunds:<name>` for a named part), and [`instruction_visibility_of`][pydantic_ai.models.ModelRequestParameters.instruction_visibility_of] reports them as `'via_history'`. Pydantic AI takes them out before the model is called, and what the hook made of them is what the model is sent, from the first statement after the load on. A capability loaded by a hook itself, one that adds a `load_capability` exchange to the history, is the exception on that request: its instructions are resolved after the hooks have run, so they're stated as they resolved, with the tools the load reveals.

[Skills on steroids: on-demand capabilities in Pydantic AI](https://pydantic.dev/articles/pydantic-ai-capabilities) on the Pydantic blog walks through the pattern and its token savings.

## What you can defer

Every part of a capability bundle activates together as a single unit:

| Part | Before load | After load |
|---|---|---|
| Instructions (static or dynamic) | Not sent | Stated in a system message after the `load_capability` tool result; included in subsequent requests |
| Function tools | Not exposed | Exposed on the next request |
| Toolsets, including [MCP](mcp.md) servers | Not entered: nothing connects, starts or runs. A function toolset's tools, and their `prepare` callbacks, are still listed each step to read their tool kinds, but not offered | [Entered once, at the load](#connecting-waits-for-the-load) |
| Model settings (static or per-step) | Not applied | Merged into the run's settings for subsequent requests |
| Lifecycle [hooks](custom.md#hooking-into-the-lifecycle) | Do not fire | Fire after the capability is loaded |
| [Native tools](../native-tools.md) | Not exposed | Exposed on the next request — see [Cache implications](#cache-implications) |
| [Wrapper toolset](#wrapper-toolsets) | Applied, but the tools it adds are not exposed (skipped for code mode and the tool bridge, see [below](#wrapper-toolsets)) | Tools it adds exposed on the next request |

### Connecting waits for the load {#connecting-waits-for-the-load}

A deferred capability costs nothing until it's loaded. Its toolsets aren't entered before that, and its tools aren't offered, so an [MCP server](mcp.md) isn't connected to, a container or browser a toolset manages isn't started, and a [dynamic toolset](../toolsets.md#dynamically-building-a-toolset)'s function doesn't run. A run that never loads the capability never touches any of it, and a server that is down can't fail that run. The one exception is a toolset that lists its tools without being entered, such as a function toolset: its tools (and their `prepare` callbacks) are still listed each step to read their tool kinds, though they aren't offered until the load.

The toolsets are entered once, when the capability becomes active, and exit when the run ends:

- **When the model loads it**, inside the `load_capability` call, which lists the toolsets' tools and returns their names as the tools the load reveals.
- **When code loads it** with [`ctx.load_capability()`](#loading-from-code), before the request that follows the load.
- **At the start of a later run**, if the history it continues loaded the capability. The capability stays loaded, so its toolsets are entered at the run's first step and its tools are listed from the first request.

`async with agent` doesn't enter them either: it starts the agent's always-on toolsets, and a deferred capability's toolsets wait for the load.

If one of the capability's toolsets can't be entered or listed when the model loads it (an MCP server that is down, say), the load fails. The model reads a failure naming the capability and the error's type, but not the error's message, which can hold credentials such as a token in a URL: find the full error in your logs or traces, chained onto the [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] or [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] the load raises. The capability stays unloaded. The failure is a retry prompt, charged to the `load_capability` tool's retries like any other, so calling `load_capability` again tries again; once they're spent, the model reads a final result saying so and the run goes on without the capability. Under [durable execution](../durable_execution/overview.md), on an engine that doesn't record that failure, so that a retry of the run could connect where this attempt didn't, the error fails the attempt instead, and the engine retries it. The time to connect is the toolset's own: [`MCPToolset`][pydantic_ai.mcp.MCPToolset]'s `init_timeout`. A load from code that fails raises where the load is applied, ending the run with the toolset's error. A [`UserError`][pydantic_ai.exceptions.UserError] or [`AgentRunError`][pydantic_ai.exceptions.AgentRunError], which reports a misconfiguration or a limit the model can't fix, ends the run for a load by the model too, as it would for a capability that's always on.

Because the tools of a capability that was never loaded aren't listed, a call to one by name is refused as an unknown tool, not as one that needs its capability loaded. Its [`prepare_tools`][pydantic_ai.capabilities.AbstractCapability.prepare_tools] doesn't run over them before the load either: they first reach the model at the load, already prepared, so a tool it hides or a description it rewrites never does.

When code unloads a capability, the agent keeps the last prepared definitions for tools it already showed the model. It refuses calls to them and skips the capability's `prepare_tools` hook until the capability loads again. Only the application decides whether the model can reload it.

### Wrapper toolsets {#wrapper-toolsets}

A deferred capability's [`get_wrapper_toolset`][pydantic_ai.capabilities.AbstractCapability.get_wrapper_toolset] wrapper applies from the first request, so a wrapper that hides or guards the agent's tools does so before the load too. The tools the wrapper adds, ones the toolset it wraps doesn't have, belong to the capability like the tools it contributes directly: they aren't listed until the capability loads, so a call to one before then is refused as an unknown tool. That includes a tool the wrapper renames, since the toolset it wraps doesn't have the new name. Anything else the wrapper does before the load, such as rewriting tool definitions or wrapping tool calls, still applies, so gate that inside the wrapper (with [`ctx.active_capability_ids`][pydantic_ai.tools.RunContext.active_capability_ids]) if it should wait for the load.

The Pydantic AI Harness [`CodeMode`](../harness/code-mode.md), [`IPythonCodeMode`](../harness/ipython-code-mode.md) and [`ToolBridge`](../harness/tool-bridge.md) capabilities are the exception: their wrapper only moves the agent's tools behind tools of its own, such as `run_code`, and restricts none of them. Until one of them loads, its wrapper is skipped, so the agent's tools are offered and called as they would be without it. In a regular run, they move behind its tools on the next request after it loads. In a [realtime session that supports tool updates](../realtime/capabilities.md#deferred-capability-loading), loading the capability adds its tools but leaves the original tools advertised. Direct calls to the original tools are refused as unknown tools. Use the wrapper's tools instead. A subclass that overrides `get_wrapper_toolset` may restrict tools, so its wrapper applies before the load, like any other.

In a [realtime session](../realtime/capabilities.md#deferred-capability-loading) on a model that keeps the tools the session opened with, no wrapper is gated, since the model could never be given what the load changes: each applies from the start, so the tools it adds are offered before the load, and a code mode or tool bridge wrapper applies before the load too.

A [durable](../durable_execution/overview.md) run recorded before a deferred capability's wrapper was gated this way, on an engine that can tell such a run apart (Temporal, DBOS, Absurd, AWS Lambda and pgtask), replays with the wrapper applied as it was then: the tools it adds are offered before the load, and a code mode or tool bridge wrapper applies before the load too. Runs that start on the new version are gated, and a run without such a capability records nothing new.

### Setup and teardown for a loaded capability {#activation-hooks}

[`before_run`][pydantic_ai.capabilities.AbstractCapability.before_run] and [`wrap_run`][pydantic_ai.capabilities.AbstractCapability.wrap_run] run once, as the run starts, and a capability loaded later in the run misses them. For what a capability sets up for itself, use [`on_activate`][pydantic_ai.capabilities.AbstractCapability.on_activate] and [`on_deactivate`][pydantic_ai.capabilities.AbstractCapability.on_deactivate] instead. `on_activate` fires when the capability becomes active, whether that's at the run's start for one already loaded in history, in the `load_capability` call, or where a load from code takes effect, with the capability's toolsets already entered. `on_deactivate` fires when the run ends, shielded from cancellation and also when it fails, or earlier when an explicit unload takes effect or a [per-step function](#per-step) stops returning the capability. Reloading it calls `on_activate` again. If `on_activate` raises for a load by the model, the load fails like a toolset that can't be entered and the capability stays unloaded. [Activation hooks](custom.md#activation-hooks) has the full table.

Keep `before_run` for checks that apply to the run as a whole. Anything a deferred capability's tools need must work whether or not `before_run` ran, so start resources in an owned toolset's `__aenter__` or in `on_activate`, not in `__init__`, `for_run`, `before_run` or `wrap_run`. [Setting up lazily](custom.md#lazy-setup) covers where each kind of setup belongs.

## When to use it

**Reach for on-demand capabilities when:**

- the agent serves multiple distinct workflows (refunds, returns, fraud review, account security…) where most turns need one
- a workflow needs *more than instructions* — its own tools, raised reasoning effort, an approval hook — and those should travel together as a unit
- you want skills-style progressive disclosure but also want the loaded bundle to bring tools and settings, not just a runbook

**Skip it when:**

- the capability is used on most turns — the discovery round-trip costs more than the tokens it saves
- you have a flat catalog of individually-discoverable tools with no shared instructions — use [tool search](../tools-advanced.md#tool-search) instead, which discovers individual tools by name rather than loading bundles

If you've used [Anthropic's Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills), this is the same idea generalised: a skill is a markdown file the model can pull in on demand. An on-demand capability does that *plus* typed function tools, per-step model settings, and lifecycle hooks.

## Retrofitting an existing capability

`defer_loading=True` is not specific to the [`Capability`][pydantic_ai.capabilities.Capability] convenience class. The shared fields live on [`AbstractCapability`][pydantic_ai.capabilities.AbstractCapability], and built-in capabilities expose `id`, `description`, and `defer_loading` on construction. For custom capabilities, set those attributes on the instance.

```python {title="defer_existing_capability.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import MCP

agent = Agent(
    'openai-responses:{{ openai:medium.name }}',
    capabilities=[
        MCP(
            url='https://mcp.example.com/analytics',
            native=True,
            id='analytics-mcp',
            description='Use for analytics queries, dashboards, and metric lookups.',
            defer_loading=True,
        ),
    ],
)
```

Until the model loads `analytics-mcp`, none of the MCP server's tool definitions enter the prompt. The same flag works on [`WebSearch`][pydantic_ai.capabilities.WebSearch], [`WebFetch`][pydantic_ai.capabilities.WebFetch], [`Hooks`][pydantic_ai.capabilities.Hooks], and any custom [`AbstractCapability`][pydantic_ai.capabilities.AbstractCapability] subclass — see [Building custom capabilities](custom.md) for adding `defer_loading` to your own subclass.

!!! note "Deferred `MCP`: set a stable `id`"
    [`MCP`][pydantic_ai.capabilities.MCP] derives its `id` from the server URL when you omit one, so `defer_loading=True` works without an explicit `id`. Pass one anyway if you persist and [resume](#resumable-across-runs) conversations: a URL-derived id changes if the URL does (different environment, path version, …), which silently breaks the resumed capability's loaded state.

### Deferring several capabilities as one

To load existing capabilities together, wrap them in a [`CombinedCapability`][pydantic_ai.capabilities.CombinedCapability] with its own `id`:

```python {title="defer_capability_group.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import CombinedCapability, WebFetch, WebSearch

web_research = CombinedCapability(
    [WebSearch(), WebFetch()],
    id='web-research',
    description='Use when the question requires up-to-date information from the web.',
    defer_loading=True,
)

agent = Agent('{{ anthropic:medium }}', capabilities=[web_research])
```

Loading `web-research` activates the tools, instructions, and hooks of both capabilities at once. Each capability keeps its own [ordering](custom.md#ordering) position among the agent's capabilities, as if it were passed to the agent directly. The capabilities inside the group can't be deferred themselves: pass a capability to the agent separately if the model should load it on its own.

### Wrapping and repeating a deferred capability {#wrapping-and-repeating}

A deferred capability stays deferred when you wrap it. A [wrapper](custom.md#wrapping-capabilities) such as [`PrefixTools`][pydantic_ai.capabilities.PrefixTools] takes the `id` of the capability it wraps, so the model loads it under that `id`. A wrapper given an `id` of its own, like `PrefixTools(refunds, prefix='refunds', id='prefixed-refunds')`, is loaded under its own `id` instead, and the wrapped capability's tools still wait for that load.

Two capabilities that [merge](custom.md) because they share an `id`, such as `WebSearch(defer_loading=True)` and `WebSearch()` on one agent, are deferred if either of them is, in whichever order you list them.

## Resumable across runs {#resumable-across-runs}

Loaded-capability and tool-availability state live in message history, not in the agent. When a conversation is persisted to a database and resumed later — possibly on a different process, machine, or model — Pydantic AI reconstructs the loaded capability IDs from each load's record, and the revealed tool names from [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart]. A load's record is the model's exchange, or else a delta: when the model loads a capability, its `load_capability` call and return are the record, as with tool search; a [load from code](#loading-from-code), which has no exchange, records a [`CapabilityLoadDeltaPart`][pydantic_ai.messages.CapabilityLoadDeltaPart] instead. Capabilities the model loaded earlier stay loaded; capabilities it never loaded stay collapsed in the catalog. No re-discovery round-trip on resume.

This is why deferred capabilities require a stable explicit `id`: history replay matches calls to capabilities by id, so a class-derived id would silently break the moment a class is renamed. The same property makes cross-provider replay work — a run that loaded `refunds` on Anthropic and continued on OpenAI Responses keeps `refunds` loaded after the switch.

History carries *which* capability ids were loaded, not the capabilities themselves: the resuming agent must be constructed with the same capabilities (matching `id`s), just as it must be constructed with the same tools. State lives in history; definitions live in code.

## Runtime state in `RunContext`

Several [`RunContext`][pydantic_ai.tools.RunContext] fields expose progressive-disclosure state to tools, hooks, and capability-owned callbacks:

- `ctx.loaded_capability_ids` — deferred capability IDs explicitly loaded, by the model through the `load_capability` tool or by [your code](#loading-from-code) through `ctx.load_capability()`, reconstructed from message history before each model request. A capability the model or a tool loads during a step appears from the *next* step onwards, which is also the first step on which its instructions and tools reach the model. One loaded from a `before_run` or `before_model_request` hook appears once that step's hooks have run, so the step's tool calls and `after_model_request` see it.
- `ctx.active_capability_ids` — the currently-live capability IDs: always-on capabilities plus `ctx.loaded_capability_ids`.
- `ctx.unloaded_capability_ids` — the capabilities [your code unloaded](#unloading-from-code) and nothing has loaded since, each mapped to whether the model can load it again, read from message history. A reloadable unload leaves it once a compaction removes its record, so unload a mode that has to stay off across compaction with `reloadable=False`, or make the capability `model_loadable=False`, whose unloads always are. See [Loading and unloading from your application](#loading-and-unloading-from-your-application) for a `before_run` hook that uses it.
- `ctx.capability_active` — only meaningful while Pydantic AI is running a capability-owned hook or callback. It is scoped to that capability; deferred hooks and callbacks are skipped until the capability is active, except [`prepare_tools`][pydantic_ai.capabilities.AbstractCapability.prepare_tools], which runs before the load over a tool listed outside the capability that claims it through `capability_id`, with `ctx.capability_active` set to `False`. Active, not loaded: an always-on capability's hooks read `True` although nothing ever loaded it.
- `ctx.discovered_tool_names` — deferred function tools revealed by durable history, whether through tool search, [`ToolReturn.tools`][pydantic_ai.messages.ToolReturn], or a capability load.
- `ctx.available_tool_names` — function tool names currently known as available: always-visible tools from the current step's assembled tool manager plus names revealed in history. Early hooks such as `before_run` may see only the history-derived names, or an empty set if none exist yet, before tool definitions have been prepared. See [Hook ordering](../hooks.md#hook-ordering) for how hook timing affects what is populated.
- `ctx.is_tool_available(tool)` — whether a function tool is currently visible. Wrapping toolsets should pass the [`ToolDefinition`][pydantic_ai.tools.ToolDefinition] they hold; model-request hooks and tool execution can pass a name from the current `ctx.tools` snapshot.
- `ctx.usage_limits` — the [`UsageLimits`][pydantic_ai.usage.UsageLimits] the run is enforcing (defaulting to `UsageLimits()` when none were passed, so it's only `None` outside of a run), alongside `ctx.usage` for the usage so far. A capability can read the run's limits to disclose or adapt to the remaining budget (e.g. budget disclosure) without being configured with a duplicate copy. Treat it as read-only: it's the live object the run enforces against, so mutating a field would change what the run enforces on subsequent requests.

A load, by the model or [from code](#loading-from-code), takes effect on the model request that follows it: the next one for a load by the model or from a tool, the run's first for one from `before_run`, and the one being prepared for one from `before_model_request`. That's when the capability's ID appears in `ctx.loaded_capability_ids` and `ctx.active_capability_ids`, and when the loaded bundle's function tools, native tools, and model settings apply, except that a load from `before_model_request` only gives the request being prepared its tools and instructions: its native tools, model settings and hooks apply from the next request (see [Loading a capability from code](#loading-from-code)).

## Cross-provider behavior

On-demand capabilities work on every model, and where the provider can express an availability change natively, loading one leaves the prompt prefix intact.

A capability-owned tool is hidden until its capability loads, and it is never searchable — the model reaches it by loading the capability, not by asking for it. The unified rule is that an unrevealed deferred tool stays outside the model's usable context; each provider's reveal mechanism determines its wire representation.

- **Anthropic `tool_addition_mode='by_reference'`** references the revealed name in a `tool_addition` block. The definition is declared with `defer_loading=True` once the capability's toolset has been entered at the load; a mixed run with a search surface withholds it, then appends the deferred definition in the same request as the reveal.
- **OpenAI Responses `tool_addition_mode='with_definitions'`** carries the full revealed definition in an appended `additional_tools` input item and leaves it out of `tools`.
- **No provider-native reveal-item support (`tool_addition_mode=None`)** announces `The following tool(s) are now available: {names}` when the schema is visible. Only identifier-shaped tool names (`[A-Za-z0-9_-]{1,64}`) are named in the announcement; a remote MCP server chooses its own tool names, so any other revealed tool is counted instead (`{count} more tool(s) are now available`) and still sent. It synthesizes a `search_tools` exchange only when a result must reveal a schema that is still withheld.
- **[Decision models](../models/decision.md#on-demand-capabilities)** cannot fill a free-form `id`, so they offer each capability as a route of their own, described by its `description` (left out below `'operator'` authority, since a lower authority wrote it), and leave the catalog out of the framing every question carries. The ids travel on [`ModelRequestParameters.deferred_capabilities`][pydantic_ai.models.ModelRequestParameters.deferred_capabilities], the step's catalog with each capability's description and whether it's active, not on the `load_capability` schema, so what a language model is sent stays the same whichever capabilities a run has.

Add a standalone `defer_loading=True` tool to the same run and tool search comes back for it, since that one genuinely is searchable. Capability-owned tools stay off the wire entirely while a search surface is present, so search remains fully native — server-executed where the model supports it — and no query can surface a tool whose capability has not loaded.

### Cache implications {#cache-implications}

Calling the `load_capability` tool reveals capability behavior between requests. Whether that breaks the provider's prompt-cache prefix depends on what's revealed:

`load_capability` returns the loaded capability's function-tool names through [`ToolReturn.tools`][pydantic_ai.messages.ToolReturn], and the executor records the availability delta beside the tool result. Any user tool can use the same source. Histories that contain a complete capability-load exchange without its delta are translated before the next model request.

| What loads | Cache prefix |
|---|---|
| Instructions only | **Stable** — instructions land in the message history, not the request prefix, and later changes to them are appended there too. |
| Function tools with provider-native reveal-item support (`tool_addition_mode='by_reference'` or `'with_definitions'`) | **Stable on Anthropic and OpenAI Responses** — deferred Anthropic entries are outside its cache key, and OpenAI Responses appends `additional_tools` without changing `tools[]`. |
| Function tools without provider-native reveal-item support (`tool_addition_mode=None`, such as OpenAI Chat Completions) | **Breaks once per load** — the loaded tools are added to `tools[]`, which comes before the messages already sent, so the prefix moves on the request after the load and holds from then on. |
| Native tools | **Always breaks the prefix on load** — native tool definitions are part of the request prefix on every provider. |
| A wrapper that moves the agent's tools behind its own ([`CodeMode`](../harness/code-mode.md), [`IPythonCodeMode`](../harness/ipython-code-mode.md), [`ToolBridge`](../harness/tool-bridge.md); see [Wrapper toolsets](#wrapper-toolsets)) | **Always breaks the prefix on load** — the agent's tools leave `tools[]` for the wrapper's own, such as `run_code`, on every provider. |
| Function tools that appear without a load (a capability's dynamic toolset or MCP server adding a tool mid-run) | **Stable on first-party OpenAI Responses and on Anthropic models with tool search**, including the models that add a one-time preamble with a run's first deferred tool, as long as the run has a deferred capability with tools: [it declares a placeholder deferred tool](../models/anthropic.md#deferred-tools-and-the-cache-prefix) from the first request. Elsewhere the tool is added to `tools[]`. The change is recorded as an availability delta; see [Tools that appear mid-run](../tools-advanced.md#mid-run-tool-additions). |

If the agent does not already expose `load_capability`, passing the first deferred capability via `capabilities=` on a later run adds that tool and changes the prompt prefix once.

Lowering a deferred capability's authority mid-conversation, such as an MCP server an application no longer trusts, also changes the prompt prefix once: the catalog in the instructions drops the capability's entry, which goes out as framed data from then on, so the description the application vouched for isn't sent again. See [Instructions below operator authority](custom.md#lowered-instructions).

On OpenAI Responses models before GPT-5.6, a request whose `tool_choice` names a revealed tool declares it in `tools` and misses the cache; see [Prompt caching implications](../tools-advanced.md#tool-choice-caching). With `openai_previous_response_id` or `openai_conversation_id` set, the tool stays out of `tools` and the API rejects the request; see [Tool Choice](../tools-advanced.md#tool-choice).

The tool name `pydantic_ai_deferred_tools` is reserved in runs with a deferred capability, on every provider: a tool with that name raises a [`UserError`][pydantic_ai.exceptions.UserError].

When preserving the cache prefix matters, prefer instruction-only or function-tool-only on-demand capabilities on a model that can express an availability change natively. The provider-specific mechanics that keep the prefix stable live in [Tool search and prompt caching](../tools-advanced.md#tool-search-caching).

## The `Capability` convenience class

[`Capability`][pydantic_ai.capabilities.Capability] bundles instructions, function tools, and toolsets without subclassing. Register tools with the decorator that mirrors [`@agent.tool`](../tools.md#registering-function-tools-via-decorator):

```python {title="capability_decorator.py"}
from pydantic_ai import RunContext
from pydantic_ai.capabilities import Capability

refunds = Capability(
    id='refunds',
    description='Use for refund eligibility and refund status.',
    instructions='Always confirm the order ID before issuing a refund.',
    defer_loading=True,
)


@refunds.tool
def refund_status(ctx: RunContext, order_id: str) -> str:
    """Look up the refund status for an order."""
    return f'Order {order_id}: refund issued on 2026-05-01.'
```

In addition to `@capability.tool` and `@capability.tool_plain`, you can pass existing functions or [`Tool`][pydantic_ai.tools.Tool] instances via `tools=`, or hand in one or more [toolsets](../toolsets.md) via `toolsets=`. For dynamic instructions, use the [`@capability.instructions`][pydantic_ai.capabilities.Capability.instructions] decorator. For a dynamic catalog entry, pass a callable as `description=`.

`@capability.tool` and `@capability.tool_plain` mirror [`@agent.tool`](../tools.md#registering-function-tools-via-decorator) exactly, including the `defer_loading` argument. On a deferred capability that per-tool flag is a no-op — the capability gates all its tools as a unit — so it only has an effect on a non-deferred `Capability`, where it opts an individual tool into [tool search](../tools-advanced.md#tool-search) discovery. To choose searchable tools in one place instead, use [`ToolSearch(tools=...)`][pydantic_ai.capabilities.ToolSearch.tools]; tools a deferred capability gates stay gated either way.

For anything beyond instructions, function tools, toolsets, and descriptions — model settings, hooks, native tools, wrapper toolsets, or custom per-run logic — subclass [`AbstractCapability`][pydantic_ai.capabilities.AbstractCapability] directly. When subclassing, override [`get_description`][pydantic_ai.capabilities.AbstractCapability.get_description] if the catalog entry needs to vary by run.

!!! note "Setting `id` for durable execution"
    A toolset contributed by a capability — via `Capability(tools=[...])` or an [`MCP`](mcp.md) server running locally — inherits its `id` from the capability's [`id`][pydantic_ai.capabilities.AbstractCapability.id]. [Durable execution](../durable_execution/overview.md) identifies each leaf toolset by its `id`, so pass `Capability(id='...', tools=[...])` or `MCP(id='...', url='...')` when combining a capability with Temporal, DBOS, or Prefect. Temporal requires an `id` for every leaf toolset and DBOS for every MCP server — both raise at construction without one. (`MCP` also derives one from the server URL's hostname when no `id` is given.) Two servers on the same host (`https://a.com/api` and `https://a.com/v2/api` both derive `a.com`) are rejected when the agent is constructed, so pass an explicit `id` to each.

## Beyond instructions: tools, settings, hooks, native tools {#beyond-instructions}

The [`Capability`][pydantic_ai.capabilities.Capability] example above deferred instructions and a function tool, but the same flag gates the whole bundle — what the model knows, what it can do, and how it does it (see [What you can defer](#what-you-can-defer)). The snippets below show the remaining pieces in turn: model settings, hooks, and native tools.

### Deferred model settings

[`get_model_settings`][pydantic_ai.capabilities.AbstractCapability.get_model_settings] is collected during capability assembly, but its settings are only applied after the deferred capability is loaded. That means per-step settings like raised reasoning effort only apply for workflows the model opts into:

```python {title="deferred_model_settings.py"}
from dataclasses import dataclass
from typing import Any

from pydantic_ai import Agent, ModelSettings
from pydantic_ai.capabilities import AbstractCapability


@dataclass
class DeepReasoning(AbstractCapability[Any]):
    def get_model_settings(self) -> ModelSettings:
        return ModelSettings(extra_body={'reasoning_effort': 'high'})


agent = Agent(
    'openai-responses:{{ openai:medium.name }}',
    capabilities=[
        DeepReasoning(
            id='deep-reasoning',
            description='Use for multi-step planning or hard analytical problems.',
            defer_loading=True,
        ),
    ],
)
```

### Lifecycle hooks with deferred workflows

Hooks can live on deferred capabilities too. They do not run until the capability that owns them is loaded:

```python {title="deferred_hooks.py"}
from dataclasses import dataclass

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability


@dataclass
class AccountSecurityWorkflow(AbstractCapability):
    id: str | None = 'account-security'
    description: str | None = 'Use when the next action may be destructive.'
    defer_loading: bool = True

    def get_instructions(self) -> str:
        return 'Confirm the customer identity before taking destructive action.'

    async def before_tool_execute(self, ctx, *, call, tool_def, args):
        # Inspect the call, prompt the operator, raise to block.
        return args


agent = Agent('openai-responses:{{ openai:medium.name }}', capabilities=[AccountSecurityWorkflow()])
```

!!! note "Checking other capabilities"
    `ctx.capability_active` is scoped to the capability whose hook is currently running. For an always-on hook capability, it is always true. To check whether another deferred capability has been loaded, look for its ID in `ctx.loaded_capability_ids`, for example `if 'account-security' in ctx.loaded_capability_ids:`. If a hook must enforce a rule before a workflow is loaded, keep that hook in an always-on capability and inspect `ctx.loaded_capability_ids`.

### Deferred native tools

Any [provider-adaptive capability](overview.md#provider-adaptive-tools) (`WebSearch`, `WebFetch`, `MCP`, …) can be deferred the same way. The native tool definition only enters the request after the capability is loaded — see [Cache implications](#cache-implications) for the trade-off:

```python {title="deferred_native_tool.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import WebSearch

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[
        WebSearch(
            local='duckduckgo',
            id='web-research',
            description='Use when the question requires up-to-date information.',
            defer_loading=True,
        ),
    ],
)
```

## Putting it together: a multi-workflow support agent

A realistic on-demand capability rarely consists of just one piece. The example below defines a customer-support agent with two deferred workflows that exercise different parts of the bundle:

- `orders` — instructions plus a function tool, defined inline with [`Capability`][pydantic_ai.capabilities.Capability].
- `account-security` — instructions, a function tool, raised reasoning effort, *and* an approval hook, all bundled as one [`AbstractCapability`][pydantic_ai.capabilities.AbstractCapability] subclass.

For those workflows, turn 1 exposes only the two-line catalog. Base instructions, always-on tools, the framework-managed `load_capability` tool, and any provider/tool-search plumbing still appear as usual. Loading `account-security` activates the runbook, the destructive tool, the higher reasoning effort, *and* the approval gate together — that's what we mean by bundle-level disclosure.

```python {title="support_agent.py"}
from dataclasses import dataclass

from pydantic_ai import Agent, ModelSettings, RunContext
from pydantic_ai.capabilities import AbstractCapability, Capability
from pydantic_ai.toolsets import AgentToolset, FunctionToolset


@dataclass
class Store:
    orders: dict[str, str]


# Workflow 1: instructions + function tool, defined inline.
orders = Capability[Store](
    id='orders',
    description='Use for order tracking, delivery status, or questions involving an order ID.',
    instructions='Quote the order ID and item name when discussing an order.',
    defer_loading=True,
)


@orders.tool
def order_status(ctx: RunContext[Store], order_id: str) -> str:
    """Look up shipping or delivery status for an order."""
    return ctx.deps.orders.get(order_id, f'No order found with id {order_id}.')


# Workflow 2: instructions + tool + per-step model settings + approval hook,
# all hidden until the model loads `account-security`.
security_tools = FunctionToolset[Store]()


@security_tools.tool
def revoke_sessions(ctx: RunContext[Store], account_id: str) -> str:
    """Revoke all active sessions for an account."""
    return f'Revoked sessions for {account_id}.'


@dataclass
class AccountSecurity(AbstractCapability[Store]):
    id: str | None = 'account-security'
    description: str | None = 'Use for suspicious logins, account takeover, or session revocation.'
    defer_loading: bool = True

    def get_instructions(self) -> str:
        return 'Confirm the customer identity before revoking sessions.'

    def get_toolset(self) -> AgentToolset[Store]:
        return security_tools

    def get_model_settings(self) -> ModelSettings:
        # Raise reasoning effort just for sensitive workflows.
        return ModelSettings(extra_body={'reasoning_effort': 'high'})

    async def before_tool_execute(self, ctx, *, call, tool_def, args):
        # Approval gate: inspect the call and raise to block, active once the model has loaded `account-security`.
        return args


support_agent = Agent(
    'openai-responses:{{ openai:medium.name }}',
    deps_type=Store,
    instructions='You are a customer-support agent for an e-commerce store.',
    capabilities=[orders, AccountSecurity()],
)
```

A "where is my order?" request loads only `orders`. A "someone is logging into my account" request loads only `account-security` — and from that point on, every tool call in the run passes through the approval hook *and* benefits from the raised reasoning effort, without either being visible to the model on requests that never touched the workflow.

## Enforcing read-before-act

Want the model to actually *read the runbook* before taking a destructive action? Make the runbook a deferred capability, then check `ctx.loaded_capability_ids` in a one-method hook:

```python {title="runbook_required.py"}
from dataclasses import dataclass, field

from pydantic_ai import Agent, ModelRetry
from pydantic_ai.capabilities import AbstractCapability, Capability


@dataclass
class RunbookRequired(AbstractCapability):
    """Bounces a tool call back until the matching runbook has been loaded."""

    requirements: dict[str, str] = field(default_factory=dict)

    async def before_tool_execute(self, ctx, *, call, tool_def, args):
        required = self.requirements.get(tool_def.name)
        if required and required not in ctx.loaded_capability_ids:
            raise ModelRetry(
                f'Call the `load_capability` tool with `id={required!r}` and follow its '
                f'guidance before calling `{tool_def.name}`.'
            )
        return args


refund_policy = Capability(
    id='refund-policy',
    description='Read before issuing refunds. Eligibility rules and approval limits.',
    instructions=(
        'Refunds over $500 require manager approval. '
        'Refunds outside the 30-day window require a documented exception.'
    ),
    defer_loading=True,
)


agent = Agent(
    'openai-responses:{{ openai:medium.name }}',
    capabilities=[
        refund_policy,
        RunbookRequired(requirements={'issue_refund': 'refund-policy'}),
    ],
)


@agent.tool_plain
def issue_refund(order_id: str, amount: float) -> str:
    """Issue a refund for an order."""
    return f'Refund of ${amount} issued for {order_id}.'
```

The model sees `issue_refund` from turn 1. If it tries to call it before opening `refund-policy`, the hook bounces the call back with a message pointing at the exact `load_capability` tool call to make. The model loads the policy, the policy text lands in its recent context, and the refund runs *within* the rules — and only then. The same pattern works for any tool-and-runbook pair.

Because the loaded set is just runtime data on [`RunContext`][pydantic_ai.tools.RunContext], the pattern generalises: dynamic instructions can warn when a risky pair of workflows is open, audit hooks can tag traces with the loaded set, escalation hooks can require an extra confirmation when both `payments` and `account-security` are active.

## Loading a capability from code {#loading-from-code}

The model normally decides when to load an on-demand capability, but sometimes your code knows first: a tool has just classified the request, or the ticket you're handling says which workflow applies. Instead of waiting for the model to call the `load_capability` tool, call [`ctx.load_capability()`][pydantic_ai.tools.RunContext.load_capability], passing the capability's `id` or the capability instance. It works whenever a model request follows: from a tool, sync or async, or a tool hook such as `after_tool_execute`; from a `before_run` or `before_model_request` capability hook; and from `after_model_request` on a response with tool calls the run executes. It's a plain method, not a coroutine:

```python {title="load_capability_from_code.py"}
from dataclasses import dataclass

from pydantic_ai import Agent, RunContext, ToolCallPart, ToolReturnPart
from pydantic_ai.capabilities import Capability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


@dataclass
class Ticket:
    order_id: str
    category: str


refunds = Capability[Ticket](
    id='refunds',
    description='Use for refund eligibility, refund status, or processing a refund.',
    instructions='Always confirm the order ID before issuing a refund.',
    defer_loading=True,
)


@refunds.tool_plain
def refund_status(order_id: str) -> str:
    """Look up the refund status for an order."""
    return f'Order {order_id}: refund issued on 2026-05-01.'


def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # Stands in for an LLM: open the ticket, check the refund once that tool is available, then answer.
    last_part = messages[-1].parts[-1]
    if isinstance(last_part, ToolReturnPart) and last_part.tool_name == 'refund_status':
        return ModelResponse(parts=[TextPart(last_part.model_response_str())])
    if any(tool.name == 'refund_status' for tool in info.function_tools):
        return ModelResponse(parts=[ToolCallPart('refund_status', {'order_id': 'ABC-123'})])
    return ModelResponse(parts=[ToolCallPart('open_ticket', {})])


agent = Agent(FunctionModel(model_fn), deps_type=Ticket, capabilities=[refunds])


@agent.tool
async def open_ticket(ctx: RunContext[Ticket]) -> str:
    """Open the customer's support ticket."""
    if ctx.deps.category == 'refund':
        ctx.load_capability(refunds)
    return f'Ticket for order {ctx.deps.order_id} opened.'


result = agent.run_sync('Where is my refund?', deps=Ticket(order_id='ABC-123', category='refund'))
print(result.output)
#> Order ABC-123: refund issued on 2026-05-01.
```

`open_ticket` loads `refunds` because the ticket is about a refund, so on its next request the model sees the refund instructions and can call `refund_status` without calling the `load_capability` tool first.

How a load from code behaves:

- **It takes effect on the model request that follows.** That request states the capability's instructions in a system message, as after the model's own load, and its tools, model settings, and hooks are active from then on. From a tool or tool hook, or from `after_model_request` on a response with tool calls, that's the next request, and the load is recorded after the tool results. From `before_run`, it's the run's first request, so the model has the capability from the start without an extra turn. A run resumed with [`deferred_tool_results`](../deferred-tools.md), or from a history that ends in a response with tool calls, runs those calls before its first request, so a load from `before_run` is recorded ahead of them instead, and the capability's tool hooks see them. A [durable](../durable_execution/overview.md) run recorded before that, on an engine that can tell such a run apart (Temporal, DBOS, Absurd, AWS Lambda and pgtask), replays as it ran then: the calls run first, and the load waits for the first request. From `before_model_request`, the request being prepared gets the capability's tools and instructions, but its model settings, native tools and hooks were resolved before the hook ran, so they apply from the next request. For the same reason, the `before_model_request` hooks of that request, an allowlist or a schema redactor among them, never see the loaded tools' definitions: they're added after the hooks have run, and filtered from the next request on.
- **It never causes a model request.** The load rides along with the run's next model request, so if a tool's step ends the run instead (because a tool call needs approval or is deferred, or the run produces its output), the load is discarded. Resuming the run doesn't run that tool again, so to have the capability after an approval, load it from the tool that needed approval, from a tool hook such as `after_tool_execute`, or from `before_run`, which run when the run resumes. A load made by a tool attempt that then raises `ModelRetry` still counts.
- **It's recorded in message history** without a `load_capability` call: the request it takes effect on gets a [`CapabilityLoadDeltaPart`][pydantic_ai.messages.CapabilityLoadDeltaPart] naming the capability in `loaded` and the tool call that loaded it, if any, in `tool_call_id`, followed by the [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart] revealing its tools that the model's `load_capability` call also leaves after its result, if the capability has tools. The model never sees the `CapabilityLoadDeltaPart` itself, only the capability's instructions and tools. So it works whether or not the request has a `load_capability` tool, [survives resuming the conversation](#resumable-across-runs), and appears in `ctx.loaded_capability_ids` from the next step. Loads made before the same model request, including from parallel tool calls, each get their own record, in the order they were made. Content the tool enqueues with [`ctx.enqueue()`][pydantic_ai.tools.RunContext.enqueue] goes right after its result, ahead of the records.
- **Older versions and compaction:** Pydantic AI versions without `CapabilityLoadDeltaPart` can't load a history that contains one. Like any load, a load from code ends at a compaction that removes its record. After a compaction, whether a `compact_history` hook ran it or the provider did inside a model request, Pydantic AI records each load it removed again, the model's and code's alike, as a `CapabilityLoadDeltaPart` ([details](https://pydantic.dev/docs/ai/harness/compaction/#on-demand-capabilities-across-compaction)), also in a history rebuilt without `run_id`, such as by a [UI adapter](../ui/overview.md).
- **It loads a capability once.** It returns `True` if it queued the load, and `False` if the capability is already active or already being loaded: by an earlier `ctx.load_capability()` call, including one from a parallel tool call, or by the model's own `load_capability` call in the same response. In that last case, the capability only loads if the model's call succeeds.

`ctx.load_capability()` raises a [`UserError`][pydantic_ai.exceptions.UserError] if the capability isn't registered in the run, if it's a non-deferred member of a [deferred group](#deferring-several-capabilities-as-one) that isn't loaded yet (load the group instead), if it's called where no model request follows (from `after_model_request` on a response without tool calls, or only an output tool's, or from an `after_node_run` or `after_run` hook, for example), or if it's called from an output tool, including an output function, which ends the run.

`ctx.load_capability()` isn't supported in a [realtime session](../realtime/capabilities.md#deferred-capability-loading) either: it raises a `UserError`, which ends the session like any other `UserError` a session tool raises. The model can still load an instructions-only on-demand capability there with the `load_capability` tool.

### Durable execution {#loading-from-code-durable}

When a durable execution engine runs a tool in its own activity, step, or task, it replays the tool's recorded result on recovery without re-running your code, so a load made there would be lost. Where Pydantic AI can detect this, `ctx.load_capability()` raises a `UserError` instead:

- [Temporal](../harness/temporal.md) runs tool functions in activities, so they can't load capabilities.
- [Prefect](../harness/prefect.md) runs tool functions in tasks, so they can't load capabilities.
- [DBOS](../harness/dbos.md) runs plain function tools in workflow code, so they can load capabilities. Tools from MCP servers and dynamic toolsets run in steps and can't. Don't load from a function you decorated with `@DBOS.step` either: Pydantic AI can't detect that case, so the load succeeds but is lost when DBOS recovers the workflow.

Capability hooks run in workflow or flow code on all three engines, so loading from `before_run`, `before_model_request`, or `after_model_request` works there. So do tool hooks, which run around the activity, step, or task that runs the tool, so load from a hook such as `after_tool_execute` when the tool itself can't:

```python {title="load_capability_from_tool_hook.py"}
from typing import Any

from pydantic_ai import RunContext, ToolCallPart, ToolDefinition
from pydantic_ai.capabilities import Hooks

hooks = Hooks()


@hooks.on.after_tool_execute
async def load_refunds(
    ctx: RunContext, *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any], result: Any
) -> Any:
    if tool_def.name == 'open_ticket':
        ctx.load_capability('refunds')
    return result
```

Register `hooks` on the agent alongside the `refunds` capability. The hook runs for every tool call, including the model's own `load_capability` calls, so check which tool it's handling.

## Unloading a capability from code {#unloading-from-code}

When the work a capability was loaded for is done, or your application decides the model shouldn't have it any more, call [`ctx.unload_capability()`][pydantic_ai.tools.RunContext.unload_capability], passing the capability's `id` or the capability instance, and `reloadable=False` if the model shouldn't be able to load it again. It mirrors [`ctx.load_capability()`](#loading-from-code) and works in the same places: from a tool or tool hook, from a `before_run` or `before_model_request` hook, and from `after_model_request` on a response with tool calls the run executes. It's a plain method, not a coroutine:

```python {title="unload_capability_from_code.py"}
from pydantic_ai import Agent, RunContext, ToolCallPart, ToolReturnPart
from pydantic_ai.capabilities import Capability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

refunds = Capability(
    id='refunds',
    description='Use for refund eligibility, refund status, or processing a refund.',
    instructions='Always confirm the order ID before issuing a refund.',
    defer_loading=True,
)


@refunds.tool_plain
def refund_status(order_id: str) -> str:
    """Look up the refund status for an order."""
    return f'Order {order_id}: refund issued on 2026-05-01.'


def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # Stands in for an LLM: open the ticket, close it, then try the refund tool once more.
    step = sum(isinstance(message, ModelResponse) for message in messages)
    if step == 0:
        return ModelResponse(parts=[ToolCallPart('open_ticket', {})])
    if step == 1:
        return ModelResponse(parts=[ToolCallPart('close_ticket', {})])
    if step == 2:
        return ModelResponse(parts=[ToolCallPart('refund_status', {'order_id': 'ABC-123'})])
    last_part = messages[-1].parts[-1]
    assert isinstance(last_part, ToolReturnPart)
    return ModelResponse(parts=[TextPart(str(last_part.content))])


agent = Agent(FunctionModel(model_fn), capabilities=[refunds])


@agent.tool
async def open_ticket(ctx: RunContext) -> str:
    """Open the customer's support ticket, with the refund workflow."""
    ctx.load_capability(refunds)
    return 'Ticket opened.'


@agent.tool
async def close_ticket(ctx: RunContext) -> str:
    """Close the customer's support ticket."""
    ctx.unload_capability(refunds)
    return 'Ticket closed.'


result = agent.run_sync('Where is my refund?')
print(result.output)
"""
Tool 'refund_status' is not available yet: it belongs to capability 'refunds'. Call `load_capability` for it first, then call the tool again once you've read the capability's instructions.
"""
```

How an unload from code behaves:

- **It takes effect on the model request that follows,** like a load: from a tool or tool hook, the request after the tool results; from `before_run`, the run's first request, or, on a run resumed with [`deferred_tool_results`](../deferred-tools.md) or from a history that ends in a response with tool calls, ahead of the calls it runs, so a call to the capability's tools is refused rather than run; from `after_model_request`, the request after the tool results, or the next attempt if a hook asks for one with [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest], so the calls the retried response makes to its tools are refused. If the run ends first, as when the model called its output tool in the same response, or pauses for deferred tools, the unload is recorded at the end of the history the run ends with, so the next run starts without the capability. Nothing already in history is edited, so the unload [survives resuming the conversation](#resumable-across-runs), and nothing it records is retroactive: the model's earlier requests were made with the capability.
- **Its instructions are withdrawn,** not removed. The request records an [`InstructionDeltaPart`][pydantic_ai.messages.InstructionDeltaPart] with `content=None` for the capability's block, at the authority it was stated with, so the model keeps the record of what it was told and stops following it. The model is told in an appended note, "Capability 'refunds' was unloaded; it's available again via `load_capability`." (or, for `reloadable=False`, "Capability 'refunds' was unloaded and is no longer available."), so nothing it was shown earlier, the catalog included, is rewritten.
- **Its [state](custom.md#state) is withdrawn.** Each key the capability stated or enqueued is withdrawn on the request the unload is recorded on, as a key it stops stating is, so neither `StatePart.current` nor a later compaction brings it back. That holds for an unload from a `before_model_request` hook too, which runs after the request's state is collected: the keys are withdrawn after the hooks, on the same request as the instructions. A key no capability stated, such as one in history you passed in, isn't touched. A load states the keys again.
- **Its tools are refused.** A call to one of the capability's tools gets a tool error, which says to load the capability first, or that it's no longer available if it isn't reloadable. Its hooks and model settings stop applying from the request the unload is recorded on, [`prepare_tools`][pydantic_ai.capabilities.AbstractCapability.prepare_tools] included, but its tools stay in what the model was offered, with the definitions the model was last given while it was loaded: a description that hook redacted stays redacted, and a tool it hid stays hidden. What `prepare_tools` changed in those definitions is stored in the unload's record in message history, so don't put data there that shouldn't be stored with the conversation. For a capability whose tools are offered through a [gate tool](../toolsets.md#definition-authority), because it's below `'operator'` authority, the gate tool stays too, and a call through it is refused the same way; their catalog is withdrawn with its instructions, whether it was stated in the capability's block or in one of its own. For a toolset that has to be entered to list its tools, such as an [MCP server](../mcp/client.md) or a [`DynamicToolset`][pydantic_ai.toolsets.DynamicToolset], which isn't entered again while the capability is unloaded, the record stores the definitions themselves, and later runs from that history offer them as they are. That keeps the [cached prefix](#cache-implications) intact, unless those definitions can't be offered again unchanged: after a deploy that changes the tools of a toolset that lists without being entered, or when another capability's `prepare_tools` keeps varying them. Then the capability's tools are left out of the request, which moves the cached prefix, and calls to them are still refused. Its [native tools](../native-tools.md) can't be refused the same way, since the provider runs them on its side, so they're left out of the request the unload is recorded on and every one after it, which changes that part of the cached prefix.
- **The model can load it again, unless you said it can't.** With the default `reloadable=True`, the capability stays in the catalog of loadable capabilities, and a `load_capability` call loads it again, as does `ctx.load_capability()` in your code. With `reloadable=False`, it leaves the catalog and a `load_capability` call for it is refused; only your code can load it again, which makes it reloadable again. A load states its instructions afresh and records its tools as added again. A `reloadable=False` unload still holds when compaction or a [history processor](../message-history.md#processing-message-history) drops its record, including from a [realtime session's seed](../realtime/capabilities.md#processing-seeded-history): the unload is recorded again in the history they return. A load in a client's messages doesn't undo it either: the [UI adapters](../ui/overview.md) drop client-supplied loads of a capability you made non-reloadable.
- **It's enforced from the history your server holds.** A client never unloads or revokes a capability: [`sanitize_messages`][pydantic_ai.messages.sanitize_messages], which the [UI adapters](../ui/overview.md) apply to client-submitted messages, resets `unloaded` and `reloadable` on every `CapabilityLoadDeltaPart` a client sends. So an unload lasts across turns when the server keeps the history, as with `manage_message_history='server'` or `message_history` you pass in, not when the client sends the whole history back: then the capability is loaded again on the next turn, its instructions are stated again, and the model isn't told it was unloaded.
- **It's recorded in message history** as a [`CapabilityLoadDeltaPart`][pydantic_ai.messages.CapabilityLoadDeltaPart] naming the capability in `unloaded`, with `reloadable` set, preceded by the withdrawal and followed by a [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart] naming its tools in `tools_removed`, a field that's left out of serialized history while empty. The note is what the model sees of the record, and every model is also told "The following tool(s) are no longer available: ...", as for any [tool that leaves mid-run](../tools-advanced.md#mid-run-tool-removals). Providers that could drop the tool from the request, such as Anthropic's `tool_removal`, aren't used for this yet ([#6985](https://github.com/pydantic/pydantic-ai/issues/6985)): the definition stays declared and calls are refused. A [`DynamicCapability`](#per-step) that stops returning a capability records a `CapabilityLoadDeltaPart` without `reloadable`, because its tools are gone.
- **It reads from history, like any state there.** When your code regenerates from an earlier turn, by passing the history up to that point as `message_history`, the run starts from that point's history, so an unload recorded in a later turn is dropped, and `reloadable=False` revokes nothing in the regenerated run. A [UI adapter](../ui/overview.md) holding the history on the server, with `manage_message_history='server'` or a `conversation_store`, keeps a `reloadable=False` unload when a client edits or regenerates an earlier message, so a client can't undo it; a reloadable unload in a turn the client replaces is dropped, as when your code regenerates.
- **It never causes a model request,** and it returns `True` if it queued the unload. It returns `False`, queuing nothing, if the capability isn't loaded, if its unload is already queued, or if the model's own `load_capability` call in the response being handled is loading it (a call for a capability that's already loaded doesn't count). A `reloadable=False` call that finds the unload already queued still makes it non-reloadable, so the stricter policy holds whichever call came first. Unloading a capability whose load from code is still queued, because no request has recorded it yet, cancels the load, and so does loading one whose unload is still queued: nothing reaches history.

Only on-demand capabilities can be unloaded. `ctx.unload_capability()` raises a [`UserError`][pydantic_ai.exceptions.UserError] if the capability isn't registered in the run, if it isn't deferred (an always-on capability stays active), if it's a member of a [deferred group](#deferring-several-capabilities-as-one) (unload the group instead), or if it's called where `ctx.load_capability()` can't be: where no model request follows, from an output tool, in a realtime session, or inside a durable execution activity, step, or task (see [durable execution](#loading-from-code-durable); unload from a tool hook such as `after_tool_execute` there). It also raises from `before_run` and `before_model_request` while the request only continues a suspended response, and from `after_model_request` on a suspended response, which the run ends on without running its calls, as a [`PendingModelResponse`][pydantic_ai.output.PendingModelResponse] when the output type allows one and otherwise with an error, so an unload can't take effect on it: unload it from the next step. `ctx.load_capability()` there doesn't raise, but its load is discarded for the same reason, so load it from the next step too.

## Capabilities only your code loads {#host-only}

Some workflows aren't the model's to choose: an admin toolset for a signed-in administrator, a workflow your server unlocks once it has verified the customer. Set [`model_loadable=False`][pydantic_ai.capabilities.AbstractCapability.model_loadable] next to `defer_loading=True`, and only your code can load the capability, with [`ctx.load_capability()`](#loading-from-code), or unload it, with [`ctx.unload_capability()`](#unloading-from-code). The model is never offered it, and it's never listed among the capabilities the model can load. `model_loadable=False` without `defer_loading=True` raises a [`UserError`][pydantic_ai.exceptions.UserError], since the capability would otherwise be active from the start of every run:

```python {title="host_only_capability.py"}
from dataclasses import dataclass

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Capability, Hooks
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


@dataclass
class Session:
    is_admin: bool


admin = Capability[Session](
    id='admin',
    instructions='You can change settings on any account. Confirm the account ID first.',
    defer_loading=True,
    model_loadable=False,
)


@admin.tool_plain
def suspend_account(account_id: str) -> str:
    """Suspend an account."""
    return f'Account {account_id} suspended.'


hooks = Hooks[Session]()


@hooks.on.before_run
async def grant_admin(ctx: RunContext[Session]) -> None:
    if ctx.deps.is_admin:  # state your server holds, not something the model or a client can claim
        ctx.load_capability(admin)


def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # Stands in for an LLM: say which tools it was given.
    return ModelResponse(parts=[TextPart(', '.join(tool.name for tool in info.function_tools) or 'No tools.')])


agent = Agent(FunctionModel(model_fn), deps_type=Session, capabilities=[admin, hooks])

print(agent.run_sync('What can you do?', deps=Session(is_admin=True)).output)
#> suspend_account
print(agent.run_sync('What can you do?', deps=Session(is_admin=False)).output)
#> No tools.
```

An administrator's run has the capability's instructions and `suspend_account` from its first request. Anyone else's has neither, and no `load_capability` tool or catalog either, since nothing in the run is the model's to load.

How a capability only your code loads behaves:

- **The model can't load it.** It's left out of the catalog, including the entries [decision models](../models/decision.md#on-demand-capabilities) get and those stated as data below `'operator'` authority, and a `load_capability` call for its `id` is answered like one for an `id` that doesn't exist, with the ids the model can load. A call to one of its tools before it's loaded is refused as not available, without pointing the model at `load_capability`. An agent whose on-demand capabilities are all like this gets no `load_capability` tool.
- **Your code loads and unloads it as usual.** A load from code is recorded in message history as a [`CapabilityLoadDeltaPart`][pydantic_ai.messages.CapabilityLoadDeltaPart], so it [survives resuming the conversation](#resumable-across-runs) and compaction like any other load, in history your server holds. When the client holds the history, as with a [UI adapter](../ui/overview.md) or history that went through [`sanitize_messages`][pydantic_ai.messages.sanitize_messages], the load comes back as the client's and is dropped, so load the capability again in each run, from `before_run` as above, based on state your server holds.
- **Only a load from code loads it.** A `load_capability` exchange for it in message history doesn't, whether the history is yours, from before the capability was made this way, or a client's, and a compaction doesn't turn one into a load from code, one by [`compact_now`](../harness/compaction.md#compacting-outside-a-run-compact_now) outside a run included. The [UI adapters](../ui/overview.md), and any run given history that went through [`sanitize_messages`][pydantic_ai.messages.sanitize_messages], drop a client's loads of it, a `CapabilityLoadDeltaPart` included.
- **An unload is for good, as far as the model is concerned.** `ctx.unload_capability()` records it with `reloadable=False` whatever you pass, so the model is told "Capability 'admin' was unloaded and is no longer available.", and a call to one of its tools gets a tool error saying the same. Your code can load it again.

`model_loadable` isn't a constructor argument of [`AbstractCapability`][pydantic_ai.capabilities.AbstractCapability], so it isn't part of [agent specs](../agent-spec.md) either: a capability only your code loads needs that code. Pass it to [`Capability`][pydantic_ai.capabilities.Capability], declare `model_loadable: bool = field(default=False, init=False)` on your dataclass subclass, or set it on the instance. Declared as a plain field with a default, `model_loadable: bool = False`, it would become a constructor argument of your subclass, and so part of its spec. Like `defer_loading`, it carries over when you wrap or repeat the capability: a [wrapper](#wrapping-and-repeating) over such a capability gets `False`, whether it takes the wrapped capability's `id` or has one of its own, a wrapper whose own `model_loadable` is `False` keeps it whatever it wraps, and capabilities merged under one `id` get `False` if any of them has it.

## Loading and unloading from your application {#loading-and-unloading-from-your-application}

A mode the user switches on or off, such as a read-only toggle in your UI, changes what the agent may do while it's already working. Code that drives the run with [`agent.iter()`][pydantic_ai.agent.AbstractAgent.iter] can load or unload an on-demand capability with [`AgentRun.load_capability()`][pydantic_ai.run.AgentRun.load_capability] and [`AgentRun.unload_capability()`][pydantic_ai.run.AgentRun.unload_capability], from outside any hook: before the run's first step, between two steps, or from another thread while a step runs. They're plain methods, safe to call from any thread, and record exactly what [`ctx.load_capability()`](#loading-from-code) and [`ctx.unload_capability()`](#unloading-from-code) do, also for a capability [only your code loads](#host-only):

```python {title="load_capability_from_application.py"}
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import Agent, ModelRetry, RunContext, ToolCallPart, ToolDefinition
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


@dataclass
class ReadOnly(AbstractCapability[Any]):
    """Keeps the agent from changing anything, while your UI's read-only toggle is on."""

    model_loadable: bool = field(default=False, init=False)

    def get_instructions(self) -> str:
        return 'Read files, but do not change any.'

    async def before_tool_execute(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        if tool_def.name == 'delete_file':
            raise ModelRetry('Read-only mode is on, so nothing was deleted.')
        return args


read_only = ReadOnly(id='read-only', defer_loading=True)


def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # Stands in for an LLM: try to delete a file, then report what happened.
    for part in messages[-1].parts:
        if isinstance(part, ToolReturnPart):
            return ModelResponse(parts=[TextPart(str(part.content))])
    return ModelResponse(parts=[ToolCallPart('delete_file', {'path': 'notes.txt'})])


agent = Agent(FunctionModel(model_fn), capabilities=[read_only])


@agent.tool_plain
def delete_file(path: str) -> str:
    """Delete a file."""
    return f'Deleted {path}.'


async def main():
    async with agent.iter('Clean up my notes.') as agent_run:
        async for node in agent_run:
            if Agent.is_call_tools_node(node):
                # The user switched read-only mode on while the model was answering.
                agent_run.load_capability(read_only)
    assert agent_run.result is not None
    print(agent_run.result.output)
    #> Read-only mode is on, so nothing was deleted.
```

The model asked to delete the file before the user switched read-only mode on, but the call hadn't run yet, so `ReadOnly`'s `before_tool_execute` hook saw it and refused it.

How a load or unload from your application behaves:

- **It takes effect at the next point the run reaches.** Before the run prepares a model request, it records what you loaded or unloaded since the last one on that request, which then states the capability's instructions and has its tools, as after any [load from code](#loading-from-code). Before it runs the tool calls of a model response, it records what you changed while the model was answering, so the capability's tool hooks, such as `before_tool_execute`, see those calls, and a call to an unloaded capability's tool is refused. That record goes on a request of its own right after the response, merged with the request holding the calls' results when the history is sent, so the capability's instructions are stated on the request after the results. The same goes for the calls a run resumed with [`deferred_tool_results`](../deferred-tools.md), or from a history that ends in a response with tool calls, runs before its first request, and for those of a suspended response the run continues.
- **A tool call that hasn't started yet isn't run unguarded.** A change you make while a response's calls run comes too late for them, so each call that hasn't started yet gets a tool error asking the model to call it again: "The application changed the active capabilities, so this call wasn't run. Call it again." It doesn't count against the tool's [retries](../tools-advanced.md#tool-retries), and the request it goes back with has your change. Calls already running finish as they are.
- **It never causes a model request.** If the run ends before reaching one of those points, a load is dropped and an unload is recorded at the end of the history, as from a tool.
- **It's answered against the last step boundary.** `load_capability()` returns `True` if it queued the load, and `False` if the capability was loaded when the run last crossed a step boundary or its load is already queued. `unload_capability()` returns `False` if the capability wasn't loaded then, or its unload is already queued. A load the model makes with its `load_capability` tool counts once its step ends, such as at the `ModelRequestNode` an `iter()` loop gets next, and not while that step runs, but one queued from code, by you or a capability hook, counts from when it's queued. Loading a capability whose unload is still queued, or unloading one whose load is, cancels it, and nothing reaches history.
- **Each raises a [`UserError`][pydantic_ai.exceptions.UserError]** if the run has ended, if the capability isn't registered in it, or if it isn't deferred (an always-on capability, or a member of a [deferred group](#deferring-several-capabilities-as-one), which loads and unloads with its group).

There's no `AgentRun` in a [realtime session](../realtime/capabilities.md#deferred-capability-loading), and [durable execution](#loading-from-code-durable) engines don't support these methods yet: in a run started inside a durable workflow or flow, they raise a [`UserError`][pydantic_ai.exceptions.UserError], from any thread, since the engine wouldn't record the change. Change capabilities from a capability hook there instead, such as with `ctx.load_capability()` in `before_run`.

A mode that starts on is a capability your `before_run` hook loads, which also means it would load it again in every later run of the conversation, after the user switched it off. [`ctx.unloaded_capability_ids`][pydantic_ai.tools.RunContext.unloaded_capability_ids] tells it the application unloaded the capability since, as the history records it:

```python {title="start_in_read_only_mode.py" run_agent="agent"}
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Capability, Hooks

read_only = Capability(
    id='read-only',
    instructions='Read files, but do not change any.',
    defer_loading=True,
    model_loadable=False,
)
hooks = Hooks()


@hooks.on.before_run
async def start_read_only(ctx: RunContext) -> None:
    # On in a new conversation, and off for good once the user switched it off with `AgentRun.unload_capability()`.
    if 'read-only' not in ctx.unloaded_capability_ids:
        ctx.load_capability(read_only)


agent = Agent('openai:gpt-5.2', capabilities=[read_only, hooks])
```

## Loading skills from Markdown files

If you already keep your skills as Markdown files with YAML frontmatter — the format used by [Anthropic Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills) — you can wrap each one in a [`Capability`][pydantic_ai.capabilities.Capability] with a few lines of glue.

Given a skill file `skills/refunds.md`:

```markdown {title="skills/refunds.md"}
---
id: refunds
description: Use for refund eligibility, refund status, or processing a refund.
---
Always confirm the order ID before issuing a refund.
Never issue refunds over $500 without manager approval.
```

Load it into an agent as an on-demand capability:

```python {title="skill_from_markdown.py"}
from pathlib import Path

import yaml

from pydantic_ai import Agent
from pydantic_ai.capabilities import Capability


def load_skill(path: Path) -> Capability:
    _, frontmatter, body = path.read_text(encoding='utf-8').split('---', 2)
    meta = yaml.safe_load(frontmatter)
    return Capability(
        id=meta['id'],
        description=meta['description'],
        instructions=body.strip(),
        defer_loading=True,
    )


agent = Agent(
    'openai-responses:{{ openai:medium.name }}',
    instructions='You are a customer support assistant.',
    capabilities=[load_skill(p) for p in Path('skills').glob('*.md')],
)
```

Each file shows up in the model's catalog as its `id` plus `description`; the body is only sent once the model calls the `load_capability` tool. To give a skill its own tools, pass them to the same `Capability` — see [Hide a skill's tools until the skill is loaded](#hide-tools-until-loaded). For model settings or hooks, subclass [`AbstractCapability`][pydantic_ai.capabilities.AbstractCapability] as in the examples above.

!!! note "Composes with"
    On-demand capabilities are orthogonal to the rest of the framework — they layer onto features you may already be using:

    - **[Tool search](../tools-advanced.md#tool-search)** — capability-level `defer_loading=True` gates the whole bundle as a unit; for per-*tool* discovery, select tools with [`ToolSearch(tools=...)`][pydantic_ai.capabilities.ToolSearch.tools], or set tool-level `defer_loading=True` on a non-deferred capability or on `@agent.tool`.
    - **[MCP servers](../mcp/client.md)** — the [`MCP`][pydantic_ai.capabilities.MCP] capability accepts `defer_loading=True`, hiding the server's full tool list until the model opts in.
    - **[Native tools](../native-tools.md)** — [`WebSearch`][pydantic_ai.capabilities.WebSearch], [`WebFetch`][pydantic_ai.capabilities.WebFetch], [`ImageGeneration`][pydantic_ai.capabilities.ImageGeneration], and [`MCP`][pydantic_ai.capabilities.MCP] all defer the same way as function tools (see [Cache implications](#cache-implications)).
    - **[Hooks](../hooks.md)** — lifecycle hooks declared on a deferred capability (or via a deferred [`Hooks`][pydantic_ai.capabilities.Hooks] capability) stay dormant until the model opts in.
    - **[Message history](../message-history.md)** — loaded state round-trips through history, so persisted conversations resume in the same state (see [Resumable across runs](#resumable-across-runs)).

    A function-tool reveal from any source is persisted as a [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart], so a resumed or durable run can reconstruct the available tool set without application-driven control being recorded as a tool search the model performed.

## Hide a skill's tools until the skill is loaded {#hide-tools-until-loaded}

A skill often comes with tools the model should only see once it has read the skill's instructions. [`Capability`][pydantic_ai.capabilities.Capability] takes `toolsets=` and `tools=`, so you can attach an existing toolset or functions to a Markdown-defined skill without subclassing. With `defer_loading=True`, those tools stay out of the model's tool list until it loads the skill with the `load_capability` tool, and arrive on the next request, recorded in history as a [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart].

The example below inlines the skill file as a string to stay self-contained; read it from disk as in [Loading skills from Markdown files](#loading-skills-from-markdown-files). A [`FunctionModel`][pydantic_ai.models.function.FunctionModel] stands in for a real model: it records the tools offered on each request, loads the skill, and calls the skill's tool.

```python {title="skill_with_tools.py"}
import yaml

from pydantic_ai import Agent, FunctionToolset
from pydantic_ai.capabilities import Capability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets import AgentToolset

RELEASE_SKILL = """\
---
id: release
description: Use to cut, stage, and verify a release.
---
Stage the release and check the staged build before calling it ready.
"""

release_toolset = FunctionToolset()


@release_toolset.tool_plain
def stage_release(version: str) -> str:
    """Build a release and stage it for verification."""
    return f'Release {version} staged.'


def skill_capability(markdown: str, toolsets: list[AgentToolset]) -> Capability:
    _, frontmatter, body = markdown.split('---', 2)
    meta = yaml.safe_load(frontmatter)
    return Capability(
        id=meta['id'],
        description=meta['description'],
        instructions=body.strip(),
        toolsets=toolsets,  # hidden until the model loads `release`
        defer_loading=True,
    )


release = skill_capability(RELEASE_SKILL, toolsets=[release_toolset])

tools_per_request: list[list[str]] = []


def scripted_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    tools_per_request.append([tool.name for tool in info.function_tools])
    if len(tools_per_request) == 1:
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'release'})])
    if len(tools_per_request) == 2:
        return ModelResponse(parts=[ToolCallPart('stage_release', {'version': '1.4.0'})])
    return ModelResponse(parts=[TextPart('Release 1.4.0 is staged.')])


agent = Agent(FunctionModel(scripted_model), capabilities=[release])
result = agent.run_sync('Stage release 1.4.0.')
print(result.output)
#> Release 1.4.0 is staged.
for request, tools in enumerate(tools_per_request, start=1):
    print(f'Request {request}: {tools}')
    #> Request 1: ['load_capability']
    #> Request 2: ['load_capability', 'stage_release']
    #> Request 3: ['load_capability', 'stage_release']
```

On request 1 the model sees only `load_capability`, with `release` in the catalog. Once it loads the skill, the skill's instructions follow the tool result and `stage_release` is in its tool list from request 2 on. Pass functions or [`Tool`][pydantic_ai.tools.Tool] instances via `tools=` the same way.

This gates the skill's tools as a bundle. To let the model find individual tools in a large flat catalog by keyword instead, use [tool search](../tools-advanced.md#tool-search); a capability's tools are never searchable before it loads. If you load Agent Skills with the [Pydantic AI Harness `Skills` capability](../harness/skills.md), which delivers instructions only, define a skill that needs tools this way instead. Both share one catalog and the `load_capability` tool.

## Loading runbooks from a database

If your team keeps runbooks in a database rather than in files, make each runbook a deferred [`Capability`][pydantic_ai.capabilities.Capability] and read its body in an instructions function registered with [`@capability.instructions`][pydantic_ai.capabilities.Capability.instructions]. The function receives the [`RunContext`][pydantic_ai.tools.RunContext], so it can query the database connection you pass as `deps`.

The example below builds the catalog from the `runbooks` table when the agent is created, so every run sends the same catalog and it stays in the cached prefix; a runbook added to the table appears once the agent is rebuilt. To pick up runbooks while a run is going, build them per step instead; see [Capabilities that change during a run](#per-step). The body of a runbook is read only after the model loads it, and again on each later request of the run, so an edited runbook reaches the next run without a redeploy. An edit made after the model loaded the runbook is [appended](../agent.md#appending-instruction-changes) to the conversation as an update. Like any loaded capability's instructions, a runbook's body is stated in the system voice, so anyone who can write to the table can instruct the model with your authority: limit write access to people you would let edit your agent's instructions.

An in-memory SQLite database stands in for yours, the instructions function prints each runbook it reads, and a [`FunctionModel`][pydantic_ai.models.function.FunctionModel] stands in for a real model that loads the `db-failover` runbook:

```python {title="runbooks_from_database.py"}
import sqlite3
from dataclasses import dataclass

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Capability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


@dataclass
class Deps:
    db: sqlite3.Connection


def runbook(runbook_id: str, description: str) -> Capability[Deps]:
    capability = Capability[Deps](id=runbook_id, description=description, defer_loading=True)

    @capability.instructions
    def body(ctx: RunContext[Deps]) -> str | None:
        print(f'Reading runbook {runbook_id!r}')
        #> Reading runbook 'db-failover'
        row = ctx.deps.db.execute('SELECT body FROM runbooks WHERE id = ?', (runbook_id,)).fetchone()
        return row[0] if row else None  # a deleted runbook withdraws its instructions

    return capability


# A sync instructions function runs in a worker thread, so share the connection across threads.
db = sqlite3.connect(':memory:', check_same_thread=False)
db.execute('CREATE TABLE runbooks (id TEXT PRIMARY KEY, description TEXT, body TEXT)')
db.executemany(
    'INSERT INTO runbooks VALUES (?, ?, ?)',
    [
        (
            'db-failover',
            'Use when the primary database is down or unreachable.',
            'Page the on-call DBA, then promote the replica with the lowest replication lag.',
        ),
        (
            'cert-renewal',
            'Use when a TLS certificate is about to expire.',
            'Renew the certificate through the internal CA and roll the load balancers.',
        ),
    ],
)
runbooks = [
    runbook(runbook_id, description)
    for runbook_id, description in db.execute('SELECT id, description FROM runbooks')
]


def scripted_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'db-failover'})])
    return ModelResponse(parts=[TextPart('Paging the on-call DBA.')])


agent = Agent(FunctionModel(scripted_model), deps_type=Deps, capabilities=runbooks)
result = agent.run_sync('The primary database is down.', deps=Deps(db))
print(result.output)
#> Paging the on-call DBA.
db.close()
```

The first request sends only the catalog, so no runbook body is read. After the model loads `db-failover`, the second request reads that runbook's body and sends it to the model; `cert-renewal` is never read. With an async database driver, make the instructions function `async def` and `await` the query.

## Capabilities that change during a run {#per-step}

A [`DynamicCapability`][pydantic_ai.capabilities.DynamicCapability] calls its function once per run by default. With `per_run_step=True`, like [`DynamicToolset(per_run_step=True)`][pydantic_ai.toolsets.DynamicToolset], it calls it again ahead of each step of the run, and the on-demand capabilities it returns can change from one step to the next. Use it when what the model may load depends on what has happened in the conversation so far, for example a workflow that only becomes available once the customer is verified.

The function may only return on-demand capabilities (`defer_loading=True`, each with its own `id`), or a [`CombinedCapability`][pydantic_ai.capabilities.CombinedCapability] of them, or `None`:

```python {title="per_step_capability.py"}
from dataclasses import dataclass

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Capability, DynamicCapability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


@dataclass
class Session:
    verified: bool = False


KNOWN_CUSTOMERS = {'jane@example.com'}

refunds = Capability[Session](
    id='refunds',
    description='Use for refund eligibility, refund status, or processing a refund.',
    instructions='Always confirm the order ID before issuing a refund.',
    defer_loading=True,
)


@refunds.tool_plain
def refund_status(order_id: str) -> str:
    """Look up the refund status for an order."""
    return f'Order {order_id}: refund issued on 2026-05-01.'


def refunds_once_verified(ctx: RunContext[Session]) -> Capability[Session] | None:
    return refunds if ctx.deps.verified else None


def scripted_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    step = sum(isinstance(message, ModelResponse) for message in messages)
    if step == 0:
        return ModelResponse(parts=[ToolCallPart('verify_customer', {'email': 'jane@example.com'})])
    if step == 1:
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'refunds'})])
    if step == 2:
        return ModelResponse(parts=[ToolCallPart('refund_status', {'order_id': 'ABC-123'})])
    return ModelResponse(parts=[TextPart('Your refund was issued on 2026-05-01.')])


agent = Agent(
    FunctionModel(scripted_model),
    deps_type=Session,
    capabilities=[DynamicCapability(refunds_once_verified, per_run_step=True)],
)


@agent.tool
def verify_customer(ctx: RunContext[Session], email: str) -> str:
    """Verify the customer's identity."""
    if email not in KNOWN_CUSTOMERS:  # stands in for a check your server makes, not one the model can supply
        return f'{email} could not be verified.'
    ctx.deps.verified = True
    return f'{email} is verified.'


result = agent.run_sync('Where is my refund for order ABC-123?', deps=Session())
print(result.output)
#> Your refund was issued on 2026-05-01.
```

_(This example is complete, it can be run "as is")_

The first request has no catalog, since `refunds` doesn't exist yet, but it already offers the `load_capability` tool: a run with a per-step `DynamicCapability` always does, because adding the tool later would change the tool definitions the provider has cached. Once `verify_customer` has marked the session verified, the next request adds `refunds` to the catalog, and the model loads it as usual. Code can load it too, with [`ctx.load_capability('refunds')`](#loading-from-code) from that step on; either way it leaves the same records in message history as a capability the agent had from the start.

The catalog changes the way it does when a capability is added between runs: the change is [appended](../agent.md#appending-instruction-changes) to the conversation and the instructions at the start of the prompt stay as they were, so the cached prefix holds. A capability's hidden tools reach the request the same way any [tool that appears mid-run](../tools-advanced.md#mid-run-tool-additions) does; see [Cache implications](#cache-implications).

When the function stops returning a capability, it leaves the catalog through an appended change too. If the model had loaded it, it's unloaded: its instructions are withdrawn the same way, its tools leave the request like any [tool that's removed](../tools-advanced.md#mid-run-tool-removals), recorded as removed and refused if called, which on most providers changes the tool definitions and so the cached prefix, and the request of that step records the unload in message history as a [`CapabilityLoadDeltaPart`][pydantic_ai.messages.CapabilityLoadDeltaPart] naming it in `unloaded`. Earlier messages aren't changed, but the unload ends the reveal of its tools that the load left, so the model isn't told they're available after they're gone. Its [`on_deactivate`](custom.md#activation-hooks) fires as that step is prepared. If the function returns it again later, it's back in the catalog but not loaded, so the model (or your code) has to load it again, and that load reveals its tools afresh and fires its `on_activate` again. Message history doesn't record which capability returned a loaded one, so in a run with a per-step `DynamicCapability` this applies to any loaded on-demand capability the run doesn't have, not only the function's: one an earlier run was given with `agent.run(capabilities=...)` is unloaded too, and has to be loaded again in a later run that's given it again. An unload is only taken from history the server holds: [`sanitize_messages`][pydantic_ai.messages.sanitize_messages], which the [UI adapters](../ui/overview.md) apply to client-submitted messages, resets one, so a client can't unload a capability the server loaded.

The function is called at the start of the run and then once ahead of each step, with the step's [`RunContext`][pydantic_ai.tools.RunContext]. Derive the capabilities from the run context rather than from state outside it: a [resumed conversation](#resumable-across-runs) or a replayed [durable](../durable_execution/overview.md) run finds a capability loaded in history only if the function returns it again. Base a decision that grants access on state your server holds, like the `verified` flag on `ctx.deps` above, and not on `ctx.messages` alone: an endpoint that accepts message history from a client accepts tool calls and results the client made up (see [the trust boundary](../message-history.md#trust-boundary-for-client-supplied-history)). A tool that needs authorization should still check it itself. Under [durable execution](../durable_execution/overview.md) the function runs in workflow code and sees only the state workflow code sees, while a tool runs in an activity, step, or task whose changes to `ctx.deps` [don't reach the run](../harness/temporal.md#agent-run-context-and-dependencies) on Temporal, or on DBOS and Prefect when its recorded result is replayed, so set a flag like `verified` from workflow code there rather than from a tool. Return the same instance on consecutive steps to keep it, with any state or connections it holds; a new instance replaces it from that step on.

A capability returned this way contributes its instructions, tools, model settings, hooks, and event listeners once loaded, and its hooks run at the position of the `DynamicCapability` among the agent's capabilities. Contributions the run only collects when it starts aren't supported, and returning a capability with one raises `UserError`: native tools, a toolset wrapper from [`get_wrapper_toolset`][pydantic_ai.capabilities.AbstractCapability.get_wrapper_toolset] (such as an approval policy), and [durable operations](custom.md#durable-capability-operations).
