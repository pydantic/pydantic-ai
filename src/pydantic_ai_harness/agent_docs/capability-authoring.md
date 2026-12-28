# Capability Authoring

Harness capabilities should be small, composable batteries built on Pydantic AI
primitives.

## Choose The Abstraction

- Use `AbstractCapability` when the feature contributes instructions, model
  settings, toolsets, native tools, or lifecycle hooks.
- Use a `WrapperToolset` when the feature changes how an existing toolset is
  presented or called.
- Use a leaf `AbstractToolset` when the feature owns a new collection of tools.
- Use hooks when behavior belongs at a specific point in the agent lifecycle.
- Use capability ordering only when composition semantics require it. Keep the
  reason visible in the code or docstring.

If the feature changes provider wire behavior, normalized message structure,
tool execution semantics, output selection, or durable execution primitives, it
probably belongs in Pydantic AI core first.

## Public Shape

Each capability package should normally have:

- `__init__.py` with public exports
- `_capability.py` for the public capability class
- `_toolset.py` only if the capability needs toolset behavior
- `README.md` with focused usage docs (serves GitHub and PyPI)
- a unified-docs page at `docs/harness/<capability>.md` (the `docs/harness/` folder is flat --
  no `capabilities/` or `experimental/` subdirectories). It mirrors the README
  for the docs site, drops badges, links other harness pages and Pydantic AI
  docs with relative `.md` links (`../toolsets.md`), links its
  source module, and -- where the capability exposes a public class -- may end
  with a `::: pydantic_ai_harness.<Class>` autodoc block. The README and this
  page are kept in sync (see [Semantic Parity](docs-conventions.md#semantic-parity)),
  and each has a `## Telemetry` section (see [Telemetry](#telemetry)).
- an entry in the `pydantic-ai-harness` agent skill
  (`src/pydantic_ai_harness/pydantic_ai_harness/.agents/skills/pydantic-ai-harness/`): a row in the
  `SKILL.md` routing tables and a section in the matching `references/` file
- mirrored tests under `tests/harness/<capability>/`

The root `src/pydantic_ai_harness/pydantic_ai_harness/__init__.py` should re-export stable public
capabilities. Keep implementation helpers private unless users need them.

### Capability Submodules And Exports

The `experimental` tier is retired. ACP is the sole remaining experimental
capability (`src/pydantic_ai_harness/pydantic_ai_harness/experimental/acp/`); do not add new capabilities
there.

New capabilities land as a top-level submodule `src/pydantic_ai_harness/pydantic_ai_harness/<name>/`
AND are re-exported **lazily** from the root `src/pydantic_ai_harness/pydantic_ai_harness/__init__.py` —
top-level importability is the norm (ruled 8/13): every public capability class
(and public constants like `DEFAULT_ALLOWED_COMMANDS`) is added to `__all__`,
to the `TYPE_CHECKING` import block, and to the `__getattr__` dispatch. The lazy
`__getattr__` pattern is what makes this safe with optional dependencies:
importing the root package pulls in nothing, and accessing an extra-gated name
without its extra installed raises the standard install-hint `ImportError`.
`tests/harness/test_placeholder.py::test_all_exports_are_importable` enforces the
contract — a new-capability PR that skips the root export fails it. The sole
exception is `experimental` (ACP), which stays submodule-only. Docs and examples
prefer the top-level import (`from pydantic_ai_harness import <Name>`).

### Naming Capabilities

Class names follow one rule with two branches:

1. **Noun, when the capability names a thing**: something the model can use --
   a tool, faculty, or integration (`Shell`, `Memory`, `PydanticAIDocs`); a
   subsystem with its own stores, types, or tools (`CodeMode`,
   `StepPersistence`, `RepoContext`, `ToolOutputLimits`); or a named strategy
   (`SlidingWindowCompaction`, `TieredCompaction`). Use the noun the feature's
   documentation would use.
2. **Imperative verb phrase, when the capability acts on the run and one verb
   phrase states its entire contract** (`ClearToolResults`,
   `DeduplicateFileReads`, `WarnNearLimits`, `WarnOnCacheBusts`). The name
   should read as a plain answer to "what will this do to my agent?". Do not
   wrap the action in a nominalization (`ToolResultEviction`): the noun form
   adds formality, not information. If the verb phrase would be incomplete or
   generic, the capability is a feature area -- use branch 1.

Additional constraints:

- The first word of a verb-phrase name must read unambiguously as a verb.
  `AuthorCapabilities` fails this ("author" reads as a noun first); pick a
  different verb or use a noun name.
- No abbreviations: `PydanticAIDocs`, not `PyaiDocs`.
- Name the behavior, not the problem it solves: `ToolOutputLimits`, not
  `OverflowingToolOutput`.
- If the natural noun already names a public type (usually the callable the
  capability wraps, like core's `HistoryProcessor`), the capability takes the
  verb phrase and the noun stays reserved for the type.
- Third-party integrations carry the vendor name (`ExaSearch`, `ModalSandbox`,
  `LocalStack`). Pydantic-family products (Logfire) do not need it.
- Ties go to the incumbent: many capabilities read acceptably in both forms.
  If an existing shipped name is not misleading, keep it.

Module naming: a single-capability module is the snake_case of its class
(`tool_output_limits`); a family of related capabilities gets a domain module
(`compaction`, `guardrails`); a vendor integration gets a vendor module (`exa`,
`logfire`). One module per capability, family, or vendor. Prefer a longer
descriptive name over a terse one (e.g. `tool_output_limits`, not `overflow`).
If you are unsure what to name a capability, ask the user (via the ask-user
tool) rather than guessing -- a name is a public commitment once shipped.

When a class or module is renamed, keep the old name working for at least one
release: a renamed module keeps a shim package at its old path, and a renamed
class keeps a module-level `__getattr__` alias, both emitting the
`HarnessDeprecationWarning` defined in `src/pydantic_ai_harness/pydantic_ai_harness/_warn.py`.

A root export shipped in a published release is a backward-compatibility commitment: do not move, rename, or break it.

APIs are subject to change between releases; breaking changes ship deprecation
warnings where practical.

### Naming Capability Events

A `CapabilityEvent` subclass has three names: its class, its namespace, and its kind.

- **Class**: `<Subject><PastParticiple>Event` (`FileReadEvent`, `PlanCreatedEvent`,
  `FileChangeRequestedEvent`). A start/stop pair is `*StartedEvent` and `*FinishedEvent`
  (`CommandStartedEvent`, `CommandFinishedEvent`), not the `Start`/`End` of core's part events. A
  streamed chunk of data is a noun (`CommandOutputEvent`).
- **Namespace**: the snake_case of the emitting capability's class, exported from the capability's
  package as `<NAMESPACE>_EVENTS` (`SUB_AGENTS_EVENTS = 'sub_agents'`).
- **Kind**: `<namespace>.<name>`, the discriminator that persisted and streamed events are
  serialized with. Core has no kind aliases, so a payload written under a kind that was later
  changed loads as an `UnknownCapabilityEvent`. Keep the kind of a shipped event.

The `<name>` segment follows one of two rules, chosen per namespace:

1. **Derived**, the default (`file_system`, `shell`, `sub_agents`, `code_mode`,
   `step_persistence`): core's default, the snake_case of the class name without `Event`
   (`file_system.file_read`). Do not pass a `name=` equal to that default.
2. **Subject-stripped**, only when the subject of every event is the thing the namespace already
   names (`planning`, `ask_user`, `spend_limits`, `system_reminders`, `report_context_usage`): pass
   the snake_case of the class name without that subject and `Event` as `name=`
   (`planning.created`, `planning.status_changed`, `ask_user.requested`).

A renamed event class keeps its alias like any renamed class, and passes its old segment as `name=`
so the kind does not change: `DelegationStartedEvent` is still `sub_agents.delegation_start`.

## API Design

- Prefer a small dataclass capability with typed fields.
- Name fields by the user concept, not the implementation mechanism.
- Accept the most generic useful input types.
- Avoid `Any` in new public signatures.
- Avoid casts. Fix the type shape instead.
- Keep defaults conservative and easy to explain.
- New remote-execution capabilities cap tool output with
  `max_output_bytes` / `max_output_lines`, not a new spelling. The released
  `max_output_chars` (shell) and `max_read_lines` (filesystem) predate this
  convention and stay for compatibility.
- Line offsets in model-facing file tools are 1-indexed, matching `grep -n`,
  editors, and stack traces.

### A Listener Stops An Immediate Event With `cancel()` Or `veto()`

An immediately dispatched event that a listener can stop carries a flag, a
reason and a method. The harness spells them two ways, on purpose:

- `cancelled` / `cancel_reason` / `cancel()` is the default, as on
  `FileChangeRequestedEvent` and in core's `CapabilityEvent` example.
- `vetoed` / `veto_reason` / `veto()` is for an event family where "cancel"
  already names something else. The sub-agent events (`ParentMessageEvent`,
  `AgentCreatedEvent`) sit beside task cancellation (`TaskCancelRequestedEvent`,
  `TaskCancelledEvent`), where `event.cancel()` on a `TaskCancelRequestedEvent`
  would read as cancelling the task when it stops the cancellation.

Pick by that test for a new event, and keep one spelling within a family. Do
not add a third.

### Internal Agents Carry The Capability's Name

A capability that constructs its own `Agent` (a summarizer, an advisor, a
reminder generator) passes `name=` explicitly, set to the capability's
snake_case name: `Agent(model, name='summarizing_compaction', ...)`. That name
is the `agent_name` on the run span, which is what Logfire groups runs and
costs by.

Without it, core infers the name from the caller's frame locals. Inside a
capability method that lands on `agent`, `self`, or whatever a durability
wrapper happened to bind, so the run is unattributable in tracing. Matching
the capability name lets a reader trace spend straight back to the
capability without knowing its internals.

Test it through `instrument_all_agents` + `agent_run_names(capfire)` from
`tests/harness/conftest.py`; per-agent `instrument=` on the outer agent does not reach
the inner one.

### Policy Lives In The Pluggable Component

When a capability takes a dependency behind a `Protocol` -- `PlanStore`,
`MemoryStore`, a client, a sandbox -- retry, fallback and degradation policy
belongs to the implementation of that protocol, not to fields on the capability.

The capability's job is to state what it does when the dependency fails, and to
keep the protocol small enough to wrap. A caller who wants
degraded-but-alive behavior writes a wrapping implementation; that is what the
protocol is for. The alternative is a capability that grows one `on_x_error=`
field per dependency and ends up owning behavior it cannot test end to end.

Worked example: `planning`'s tail reminder reads its `PlanStore` on every model
request, so a store that raises fails the run. `Planning` has no error-handling
knob; the README documents the behavior and sketches a wrapping store instead.

This is the same boundary as `core-boundary.md`, one level down: there, harness
does not reimplement core semantics; here, a capability does not reimplement its
dependency's operational policy.

## Lazy Setup

A capability may be deferred (`defer_loading=True`), so it can be loaded mid-run or never. Start its resources at activation:

- Put resources in a toolset the capability owns, whose `__aenter__`/`__aexit__` the framework times by activation, or start them on first use and release them in `on_deactivate` or the owned toolset's `__aexit__`. Don't start them in `__init__`, `for_run`, `before_run` or `wrap_run`. A failure to enter an owned toolset when the model loads the capability becomes a readable load failure.
- `before_run` is a check, not setup. It never runs for a capability loaded mid-run, so whatever the tools need must also work without it. Setup and teardown that must work then go in `on_activate`/`on_deactivate`.
- Instructions that need I/O go in the capability's own instructions; a deferred capability's are resolved at the load. Do that I/O in a `@durable_operation`, because instruction functions run in workflow code.
- Don't wait inside a hook for the capability to be loaded: a deferred capability's per-step hooks are skipped until it's active. In a toolset's `prepare` callback or another capability's hooks, check the deferred capability's ID, for example `'ledger' in ctx.active_capability_ids`.
- State that changes during a run lives in a `CapabilityState`, not on the capability instance or the copy `for_run` returns.

| Hook | Runs | Use it for |
|---|---|---|
| `for_run` | Once per run, before any run hook | An instance configured for the run, such as with values resolved from `ctx.deps`; no changing state, no resources |
| `before_run` | Once, as the run starts, for capabilities active then | Run-wide checks, not setup |
| `wrap_run` | Once, around the whole run, for capabilities active when it starts | Wrapping the run (tracing, timing), not setup a mid-run load needs |
| `on_activate` | Each activation, including a mid-run load | Setup that isn't a toolset |
| `on_deactivate` | Run end, also on failure or cancellation, or earlier when it's unloaded or a per-step `DynamicCapability` drops it | Releasing what `on_activate` set up |
| `after_run` | After the run produces a result | Changing the result, not cleanup |
| Owned toolset `__aenter__`/`__aexit__` | Before `on_activate` / after `on_deactivate` | Connections and processes the tools use. Overlapping runs can enter the same toolset. For shared resources, lock the entry count and resource changes, open on first entry and close on last exit. |

The core docs have the details: [Setting up lazily](../../../docs/capabilities/custom.md#lazy-setup).

## Composition Checks

Before treating a capability as done, check how it composes with:

- other capabilities in the same `Agent(..., capabilities=[...])`
- another instance with the same `id`, and other capabilities that set the
  same thing: [capabilities/AGENTS.md](../../../pydantic_ai_slim/pydantic_ai/capabilities/AGENTS.md)
  says when to merge, raise, or stay silent
- toolsets and wrapper toolsets
- `ToolSearch`
- deferred tools and approval flows
- provider-native versus local fallback tools
- streaming/event behavior when the capability emits or wraps events
- A stateful capability, or one that overrides `for_run`, must exercise its
  public `Agent` path with every supported durability capability. Verify that
  durable wrappers resolve the run-local toolset and state. If state cannot
  survive activity, process, or replay boundaries, fail before the first tool
  call and document the incompatibility.

`CodeMode` is a useful reference for wrapper-toolset composition, tool
selection, `ToolSearch` interaction, public docs, and test depth.

### Identify Tools By Kind, Not Name

A capability that needs to recognize another capability's tool (the tool search
tool, `load_capability`, a file reader) matches it by what it is: `isinstance`
on its typed part (`ToolSearchCallPart`, `LoadCapabilityReturnPart`, ...) or
`ToolDefinition.tool_kind`. Never compare `tool_name` against a hard-coded
name: tools can be renamed or prefixed (`PrefixTools`, MCP prefixes), and the
check then silently stops matching. When text names such a tool, use the name
it actually has in the run. If a tool you need to recognize has no kind yet,
propose one in core rather than matching its name.

### Deciding What Two Of It Mean

Every capability answers "what if an agent has two of me?", and the answer is
the default `id` written in the class body -- there is no separate policy to
declare. Pydantic AI reads it: a class-declared `id` means two are one
configuration stated twice, and it merges them field by field; no default `id`
means two are two, kept apart under derived ids. `combine` only needs
overriding when the field-by-field merge cannot express the answer, such as a
budget that should take the *smaller* of two values.

Pick by asking what the capability's toolset registers:

- **Fixed tool names** (`read_file`, `run_command`, `write_plan`) --
  declare a default `id`, *unless* the capability's configuration is an access
  boundary. Two of them could never coexist anyway; they collided on the tool
  name. Declaring the id turns that late, confusing toolset error into a merge,
  which is what lets two packaged harnesses that each carry the capability
  compose.
- **Fixed tool names, but the configuration is an access boundary**
  (`FileSystem` allow/deny patterns, `Shell` command lists, `Memory`'s store
  and namespace) -- the default merge is the wrong answer, because unioning two
  allow-lists *widens* what the agent can reach, and neither author asked for the
  other's paths; merging two `Memory` scopes keeps one tenant's notebook and
  drops the other. Either leave the
  capability anonymous, so two of it keep colliding on the tool name and the
  user has to choose, or declare a default `id` **and** write a `combine` that
  narrows rather than unions. Do not take the default and hope.
- **Names derived from a resource** -- derive the `id` from the same thing, the
  way `StackOne` uses `stackone-{account_id}` and Pydantic AI's `MCP` uses its
  URL. Two resources stay two capabilities; two of one resource collide, which
  is the right answer for a mistake.
- **Hooks that apply one run-wide policy** (a wrap-up, a budget, a run-level
  setting) -- declare a default `id`: this is the "single fixed concern" of
  [Building Custom Capabilities](../../../docs/capabilities/custom.md), and a
  second instance can only repeat or contradict the first. Override `combine` when the field-by-field merge picks
  the wrong value, such as a margin that should take the larger of two.
- **Hooks, guards, observers that compose** (several validators, several
  observers) -- no default `id`. Several per agent is the normal shape, and
  `CombinedCapability` chains them.

### An `id` Is Not A Namespace

A derived `id` keeps two capabilities apart. It does not keep their *tools*
apart, and the two are easy to conflate.

`StackOne(account_id='a')` and `StackOne(account_id='b')` get the ids
`stackone-a` and `stackone-b`, so both survive to the run -- but the tool names
come from StackOne's server, and two accounts on the same provider list the same
ones. The run then fails on the tool name, not the id:

```
UserError: StackOneToolset 'stackone-b' defines a tool whose name conflicts with
existing tool from StackOneToolset: 'bamboohr_list_employees'
```

The `id` is the capability's identity: it names the durable operation, keys the
instructions, and is what `load_capability` asks for. Namespacing tools is a
separate job, and Pydantic AI has a capability for it:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import PrefixTools

from pydantic_ai_harness import StackOne

agent = Agent(
    'openai:gpt-5.6-sol',
    capabilities=[
        PrefixTools(StackOne(account_id='hr-account'), prefix='hr'),
        PrefixTools(StackOne(account_id='crm-account'), prefix='crm'),
    ],
)
```

The model then sees `hr_bamboohr_list_employees` and
`crm_bamboohr_list_employees`, and each routes to its own account.

Record the choice as the `combine` of the capability's entry in `tests/harness/capability_cases.py`;
`test_every_capability_has_a_case` fails until you do. Write the
reason from what the capability actually does, not from what would be
convenient: a reason like "one per rooted directory" is wrong if the toolset's
fixed tool names make two unreachable.

The same entry is what the conformance contracts run: a capability whose
toolset or tool hooks run when a tool is called also declares `calls`, written
in `pydantic_ai_harness.conformance.CALLS` so third-party durable engines run
them too, and
each area in
[Capability Conformance](../../../agent_docs/capability-conformance.md) says
what else the entry must pass.

### Decide From The Record, Not The Text

When a capability treats text differently by who wrote it, it decides from the
record: `effective_authority(part)` for a part, or the `WorkspaceSource` it
built with `WorkspaceSource.from_workspace` when it read a file. It never reads
`.authority` off another object's source, and never looks for a frame tag such
as `<pyai:...>` or `<system>` in text: the text, or a lower-authority author,
can shape both. `tests/test_capability_decides_from_the_record.py` finds those
sites in core's `capabilities/`, the Harness and Pax's `builtin_plugins/`; a new
one fails until it is listed in `DECISION_SITES` with the reason it is safe.
[Capability Conformance](../../../agent_docs/capability-conformance.md) has the
full rules, under "Voice and authority".

## Telemetry

Decide what a capability emits to OpenTelemetry while designing it, not after
review. The question is not whether the code has spans; it is what someone
operating this capability needs to see that core's spans do not already show.

A capability's own decision points are what core cannot report: a guard refusing
a value, a budget stopping a run, a history being rewritten, memory being
injected. Those earn a span. Work core already spans (a model request, a tool
call, an agent run) does not.

Emitting nothing is a legitimate decision. `step_persistence` documents that it
adds no spans because core's `Instrumentation` already covers the run, and
`spend` documents that accrual emits nothing because a span per model request
would grow the trace without recording a decision. Write the reason down. An
undocumented silence is indistinguishable from an oversight.

The house pattern uses three methods of `ctx.instrumentation`, the same ones a user writing their own
capability uses. They do nothing when the run isn't traced, so an uninstrumented run pays nothing. Every span
carries `pydantic_ai.capability.id`, the id of the capability whose hook or tool called them, and
`pydantic_ai.capability.namespace`, its `telemetry_namespace`, so don't add either yourself. Declare
`telemetry_namespace` on the capability class (a `ClassVar`, snake_case, shared by all its instances).
Application code isn't a capability and gets a `UserError`: it uses `logfire.span` or its own tracer.
Attribute keys are recorded as passed, never prefixed, and every key must start with
`pydantic_ai.<namespace>.` or a standard OpenTelemetry namespace (`gen_ai.`, `error.`, `exception.`, `http.`,
`url.`, `server.`, `file.`, `process.`): a key outside them raises a `UserError` at runtime.

```python
# Work that takes time and can fail (a hypothetical `notes` capability, `telemetry_namespace = 'notes'`).
with ctx.instrumentation.open_span(
    'notes search', attributes={'pydantic_ai.notes.backend': backend}, content={'pydantic_ai.notes.query': query}
) as span:
    match = await store.search(query)
    span.set_attribute('pydantic_ai.notes.matched', match is not None)
    if match is not None and ctx.trace_include_content:
        # Content found partway through the span.
        span.set_attribute('pydantic_ai.notes.match_path', match.path)

# A decision that changed the run's course (from `Guardrails`).
ctx.instrumentation.record_decision(
    'guardrail blocked input',
    attributes={'pydantic_ai.guardrail.direction': 'input', 'pydantic_ai.guardrail.action': 'block'},
    content={'pydantic_ai.guardrail.message': message},
)

# An attribute on the tool call's `execute_tool` span, from a tool hook or a tool body.
ctx.instrumentation.annotate_tool_call({'pydantic_ai.notes.truncated': True})
```

Where the tracer comes from:

- Pass the `ctx` of the hook or tool the code runs in.
- Never store a tracer on a backend, store or session that runs can share: a run sharing it would
  trace to another run's tracer. Pass the calling `ctx` into the operation instead.
- A standalone helper that users call outside any run takes `tracer: Tracer | None = None` and falls
  back to `NoOpTracer()`, so it emits the same span shape as the in-run path (`compaction`'s
  `compact_messages`).
- Record from `before_run` or the tool and model request hooks. `for_run` runs before the run's tracing
  settings are final and before its `invoke_agent` span opens, so it can use a tracer or content setting
  the run then drops. In a realtime session, `before_run` also runs before the session span opens.
  `Skills` is a known exception, not a pattern to copy: it records the skills its scan skips from
  `for_run`, where it reads them, so these records sit outside the run's `invoke_agent` span. Recording
  them later would mean `Skills` adding a capability to the run, and that capability would still have to
  pass the checks a per-step `DynamicCapability` makes on what it returns, since one can return `Skills`.
- Replayed work is not exported twice only on Temporal, and only from `wrap_run` on. DBOS and Prefect
  don't report replay to these helpers.

What to record, and where:

- Prefer an attribute on the tool call's span, through `ctx.instrumentation.annotate_tool_call`. It writes to the
  call's `execute_tool` span while `Instrumentation` has it open for that call: in `before_tool_execute`,
  `after_tool_execute`, a `wrap_tool_execute` inside `Instrumentation`, a tool's body and a toolset's
  `call_tool`. Everywhere else, such as `for_run`, `before_run`, `wrap_run`, `before_tool_validate`, or
  a task that outlives the call, it does nothing, and it never hands out the span. Don't call
  `opentelemetry.trace.get_current_span()` directly: in an uninstrumented run it returns whatever span
  the application has open, such as its request span.
- A durable-unit context that did not carry the tracer makes every `ctx.instrumentation` method a no-op: the unit
  is untraced. A unit that carries no capability, such as a tool in a Temporal activity, records its spans
  without `pydantic_ai.capability.id` rather than raising.
- Give a decision its own `ctx.instrumentation.record_decision` when there's no span to put it on, when one span can see
  several decisions (guards in a chain), or when operators should find it by name across capabilities
  (`guardrail blocked input`, `spend budget exhausted`). It is a span that ends at once.
- Open a span for work with its own duration, and give slow setup, such as starting a sandbox or a
  browser, its own child span, so it isn't mistaken for the work that triggered it.
- Work that outlives the tool call or step that started it, such as a background tool or a delegated
  task, opens its span under the run span and passes `links=[Link(...)]` to the `execute_tool` span
  that started it, with `gen_ai.tool.call.id` set. Don't leave it as a child of a span that has ended.
- Record what was acted on and what happened (ids, counts, sizes, outcomes) as plain attributes, so
  a question like "which tool's output is truncated most often" is one query on one attribute.

Content:

- Content is anything that could quote user content, a prompt, tool arguments, a path, or a tenant or
  user id. It goes only through `content=`, which records it only when the run captures content, or
  onto a span only `if ctx.trace_include_content`. A trace has a wider audience than the application
  that produced it.
- Never put content in a span's name or in `logfire.msg`. Logfire does not scrub `logfire.msg`.
- `ctx.instrumentation.open_span` sets `error.type` on an uncaught error. It records the error's message only when the run
  captures content, because an exception message can quote content. A cancellation is not an error, and
  neither is a deferral, an approval request, a skip or a retried model request (`CallDeferred`,
  `ApprovalRequired`, `SkipToolValidation`, `SkipToolExecution`, `SkipModelRequest`, `RetryModelRequest`):
  they leave the status unset and set `pydantic_ai.control_flow` to the exception's class name. A tool's
  `ModelRetry` or `ToolFailed` is an error, as it is on the tool call's `execute_tool` span. For an exception that
  is an expected answer, such as a `FileNotFoundError` from an existence check, catch it inside the span
  and record the outcome as an attribute.
- Raised means failed: let the exception reach `ctx.instrumentation.open_span`, which sets ERROR and `error.type`. A failure
  the capability turns into something the model reads, such as a timeout reported as a tool result,
  leaves the status unset and records `pydantic_ai.<namespace>.outcome`. Never set `error.type` yourself, and
  never on a span whose status is unset.
- Record structured content as JSON, never as a Python `repr` or `str()` of a dict: tool arguments as
  `call.args_as_json_str()`, other values through `pydantic_core.to_json`.
- `content=` and `attributes=` are built even when nothing is recorded, so pass plain values. When
  building a content value costs something or can raise, such as serializing an object a guard returned
  or a message, build it only `if ctx.trace_include_content` and pass `None` otherwise:
  `content={'pydantic_ai.guardrail.arguments': to_json(args, fallback=str).decode()} if ctx.trace_include_content else None`. Don't
  test `span.is_recording()` for this: `record_decision` gives you no span, and a span records when the
  run is traced without content too.

Names:

- Keep span names low-cardinality, starting with the capability's namespace and saying what
  happened (`guardrail blocked input`, `spend budget exhausted`). The variable part is an attribute:
  one span with `pydantic_ai.compaction.strategy`, not one span name per strategy. The one variable part allowed
  is a trailing tool name on a span that mirrors core's `execute_tool {tool_name}`, with the name also
  in `gen_ai.tool.name`. Some existing names (`memory.write`, `repair_tool_arguments`, `loop detected`,
  `compact_messages`) don't follow this; they stay, since dashboards filter on them.
- Name attributes `pydantic_ai.<namespace>.*`, where `<namespace>` is the capability's `telemetry_namespace`,
  chosen once and not necessarily the package (`pydantic_ai.guardrail.action` for `guardrails`,
  `pydantic_ai.spend.limit_usd` for `spend_limits`). OpenTelemetry's naming guidance reserves
  bare top-level namespaces for the conventions themselves, so a `telemetry_namespace` whose first segment
  is one of its registry's (`browser`, `db`, `rpc`, `user`, ...) raises a `UserError`.
  A capability adding an attribute to core's `execute_tool` span uses the same `pydantic_ai.<namespace>.*`
  prefix. `open_span`, `record_decision` and `annotate_tool_call` enforce it for both `attributes` and `content`.
- Reuse an OpenTelemetry semantic-convention attribute where one fits (`gen_ai.conversation.compacted`,
  `process.exit.code`) instead of coining a new name. A span about one tool call names it with
  `gen_ai.tool.name` and `gen_ai.tool.call.id`, never a capability-specific spelling. Its arguments stay
  `pydantic_ai.<namespace>.arguments`, because `gen_ai.tool.call.arguments` is a content attribute reserved
  for the `execute_tool` span. Never set `gen_ai.operation.name` on a capability span: GenAI backends
  count spans that have it as model or agent operations.

Outcome words mirror the capability's own public types. An attribute value or span name that says
what happened uses the words the capability's API already uses for it, such as the
`GuardrailResult` actions (`block`, `replace`, `approve`) or `SubAgents`' `DelegationOutcome`, so an
operator reading a trace and a developer reading the code name the same outcome the same way.

Code that still calls `ctx.tracer.start_span` or `start_as_current_span` predates these functions and
moves onto them in follow-ups; don't copy it.

Document the spans and their attributes in a `## Telemetry` section of both the capability README and
the docs page, and cover them in tests like any other public behavior. List the spans, span attributes
(and which need `include_content`), decisions, `execute_tool` attributes, events and callbacks, and extra
model or network calls. A capability that adds nothing says so in the section and why, for example "its
work is ordinary tool calls, which the core `execute_tool` spans show". `tests/harness/test_docs_parity.py`
requires the heading.

## CI And Dependency Footprint

Most capabilities add a package extra and a test module, which is cheap. Some
pull heavier machinery: a Docker image, an external service that needs a secret
or auth token, a large system binary (a cloud CLI), or live network calls. That
machinery makes CI slower and more failure-prone, and every unrelated PR would
otherwise pay for it on the critical path.

When a capability needs machinery of that weight:

- Keep its runtime dependency behind the capability's own extra, so importing the
  root package never pulls it in (see "Capability Submodules And Exports").
- Scope its expensive CI job to the capability. The `detect` step of the
  `harness-integration-changes` job runs `git diff-tree` over each heavy job's paths,
  between the commit a change was built on and the commit CI runs (for a PR, its
  merge commit's first parent and the merge commit), and the heavy job runs only
  when a PR, merge group or branch push touched them. Run the heavy job
  unconditionally on tags so releases still exercise the live path:
  `if: always() && (github.ref_type == 'tag' || needs.harness-integration-changes.outputs.<name> == 'true')`.
- List on the job's `detect` line every path whose change can change what the
  suite tests: each harness package and `tests/` helper the suite imports, and
  each harness module that the suite's store or backend imports, such as
  `_mongo_driver_info.py` for the MongoDB stores.
  `.github/scripts/test_harness_integration_paths.py` fails when the suite
  imports a harness package or `tests/` helper that the line misses. It does not
  read the store's or backend's own imports, so add those by hand.
- Keep the aggregate `check` job green when the heavy job is skipped but red when
  it runs and fails. `re-actors/alls-green` with
  `allowed-skips: harness-integration-changes, <heavy-job>` does both: a skip does
  not block, a real failure still votes.
- Scope any secret to the step that needs it (not the job `env`) and bind the job
  to a CI `environment` that holds the secret, so checkout and setup steps never
  see it.

The `harness-integration-changes` and `harness-mongodb-integration` jobs in
`.github/workflows/ci.yml` show the path scoping and the `check` wiring. Whether
the heavy job blocks merges (listed in `check`'s `needs`) or only signals is the
capability owner's call; state which in the PR.

## External-Service Assumptions And Refresh

A capability that wraps an external service, image, or CLI (`localstack`,
`modal_sandbox`, `exa`, `macroscope`) depends on facts that live outside this
repo and change on the vendor's schedule: auth requirements, version-gated
behavior, default ports, endpoints, wire formats. When one of those shifts the
capability can break in a way local tests miss (the emulator or API is mocked or
absent). Record the load-bearing assumptions so a future agent can refresh them
deliberately instead of rediscovering them from a failure.

For each such capability, keep a short block -- a module docstring or a comment
near the constants it pins -- that lists each external assumption with the date
it was last verified and a link to the authoritative source, and says how to
re-check it. Before changing auth, version, or protocol handling, re-verify the
relevant assumptions against those sources first. When you confirm one still
holds, bump its date; when it changed, update the code and the date together.

`localstack` is the worked example (verified 2026-07):

- The default `localstack/localstack` image requires `LOCALSTACK_AUTH_TOKEN` to
  start since LocalStack 2026.03.0; a pre-2026.03.0 tag (for example `4.x`) runs
  tokenless. Source: <https://docs.localstack.cloud/aws/getting-started/auth-token/>.
- Edge port `4566`; health at `/_localstack/health`; `localhost.localstack.cloud`
  resolves to `127.0.0.1` (needed for S3 subdomain-style addressing). Source:
  <https://docs.localstack.cloud/aws/capabilities/config/configuration/>.
- The AWS CLI accepts any unambiguous prefix of a global option (`--endpoint`
  for `--endpoint-url`) and the last value wins, so the command guard rejects
  prefixes of forbidden globals, not just exact names. Re-verify against the
  installed `aws` CLI if that guard changes.

## Docs

Each user-facing capability needs docs close to the code. Explain:

- what problem it solves
- minimal usage
- key options
- how it composes with relevant Pydantic AI features
- important safety or execution constraints

Keep examples runnable with the declared extras.
