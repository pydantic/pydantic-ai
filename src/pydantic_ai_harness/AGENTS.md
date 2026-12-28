# Pydantic AI Harness

Rules for the `pydantic-ai-harness` package in `src/pydantic_ai_harness/`. They add to the root
`AGENTS.md`. Test rules are in `tests/harness/AGENTS.md`. Docs page rules are in
`docs/harness/AGENTS.md`. Paths in this file are relative to the repository root.

## Package purpose

`pydantic-ai-harness` is the first-party capability library for Pydantic AI.

Pydantic AI core owns the primitive runtime: agent loop semantics, normalized
messages, model/provider/profile behavior, tool execution semantics, durable
execution primitives, and generic capability hooks.

Harness owns optional, batteries-included compositions built from those
primitives: coding-agent tools, guardrails, memory, context management, repo
tools, verification loops, skills, planning, sub-agents, and other reusable
agent behaviors.

When a change needs new core semantics, stop and propose the Pydantic AI core
change instead of reimplementing core behavior in harness.

## Vocabulary

- **Capability**: an `AbstractCapability` subclass that bundles tools, hooks, instructions, and model settings into a reusable unit. This is the core abstraction of pydantic-ai-harness.
- **Hook**: a lifecycle method on `AbstractCapability` that intercepts agent graph execution (e.g. `before_model_request`, `wrap_run`, `after_tool_execute`)
- **Toolset**: a collection of tools that a capability can provide to the agent
- **Guard**: a type of capability that validates inputs/outputs or controls tool access (e.g. `InputGuardrail`, `OutputGuardrail`)
- **Harness**: this package -- a collection of pre-made capabilities for Pydantic AI.
- **AICA**: AI Code Assistant -- the automated agent that implements issues, reviews plans, and handles PR feedback

## AICA preflight

Before implementing or reviewing a capability change:

1. Read `src/pydantic_ai_harness/agent_docs/index.md`.
2. Read the linked `src/pydantic_ai_harness/agent_docs/` guide for the task.
   For changes to a conversation store or to what reads stored history (`conversation_store/`,
   `conversation_search/`, `memory/` or `step_persistence/` under `pydantic_ai_harness/`), also
   read core's `agent_docs/conversation-storage.md`.
3. Read the public Pydantic AI docs for every integration point you touch:
   - capabilities: <https://pydantic.dev/docs/ai/capabilities/overview/>
   - hooks: <https://pydantic.dev/docs/ai/core-concepts/hooks/>
   - toolsets: <https://pydantic.dev/docs/ai/tools-toolsets/toolsets/>
   - advanced tools: <https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/>
   - agents: <https://pydantic.dev/docs/ai/core-concepts/agent/>
   - testing: <https://pydantic.dev/docs/ai/guides/testing/>
4. Read the `pydantic_ai` source in `pydantic_ai_slim/pydantic_ai/` for exact
   hook/toolset signatures when needed.
5. Use `pydantic_ai_harness.code_mode` as the exemplar for capability shape,
   docs, tests, and public exports until another capability becomes a better
   example. Capabilities live in their own top-level submodule
   `src/pydantic_ai_harness/pydantic_ai_harness/<name>/` (module name = capability
   name; one module per capability or strategy) and are re-exported lazily from
   `src/pydantic_ai_harness/pydantic_ai_harness/__init__.py`, which keeps each
   one's optional dependencies out of the package import. The `experimental` tier
   is retired; ACP is the sole remaining experimental capability (see
   `src/pydantic_ai_harness/agent_docs/capability-authoring.md`, "Capability
   Submodules And Exports").

## Capabilities API reference

When implementing a new capability, reference these docs:

- <https://pydantic.dev/docs/ai/capabilities/overview/> -- main capabilities documentation, usage patterns, built-in capabilities
- <https://pydantic.dev/docs/ai/core-concepts/hooks/> -- lifecycle hooks reference, hook ordering, all hook categories
- <https://pydantic.dev/docs/ai/guides/extensibility/> -- publishing capabilities as packages, spec serialization
- <https://pydantic.dev/docs/ai/tools-toolsets/toolsets/> -- toolset abstraction, building tools for capabilities
- <https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/> -- tool hooks, prepare tools, tool validation
- <https://pydantic.dev/docs/ai/core-concepts/agent/> -- agent configuration, instructions, model settings
- `pydantic_ai_slim/pydantic_ai/capabilities/` -- `AbstractCapability`, hook signatures, and composition behavior
- `pydantic_ai_slim/pydantic_ai/toolsets/` -- `AbstractToolset`, `WrapperToolset`, and `ToolsetTool`

## Capability naming

Follow the naming convention in `src/pydantic_ai_harness/agent_docs/capability-authoring.md` ("Naming
Capabilities"): a noun when the capability names a thing (a tool or faculty the
model uses, a subsystem, a named strategy); an imperative verb phrase when it
acts on the run and one verb phrase states its entire contract. Never invent a
nominalization for an action, and never name a capability after the problem it
solves.

## Telemetry

OpenTelemetry is part of a feature's design, not a follow-up. Every new
capability decides what it emits before it merges, from the point of view of
someone operating a run in production and asking what happened, why the run
changed course, and what it cost.

Emitting nothing is a valid answer when core's own spans already cover the work.
It is an answer to state in the docs, not a step to skip.

The house pattern (`ctx.instrumentation.open_span`, `ctx.instrumentation.record_decision` and
`ctx.instrumentation.annotate_tool_call`, what to record, content, naming) is in
`src/pydantic_ai_harness/agent_docs/capability-authoring.md` "Telemetry".

## Framing tags

A capability that tells the model something mid-conversation, such as a memory, judge feedback or a sub-agent's
task output, defines a `DataCapabilityPart` kind with a `namespace` and `name`, not a tag of its own. The framework
renders every kind in one `<pyai:data kind="namespace.name" ...>` frame, with the kind's declared `attributes`, and
never escapes its body, so don't escape it yourself: text in it that looks like a framework frame, `<pyai:data>`
included, or a tag registered with `register_tag` gets a note naming its author. See <https://pydantic.dev/docs/ai/capabilities/custom/#capability-parts>.

Only text that isn't a capability part, such as a transcript flattened for a second model, writes a tag into
prompt text. It registers the tag once at module level with `pydantic_ai.framing.register_tag()` and renders
it with `pydantic_ai.framing.wrap()`. Registering is what makes core's own data frames, such as a
`<pyai:tool_result>`, neutralize the tag, so a tool result can't close the capability's frame. Use
`neutralize_tags()` for untrusted text placed inside a frame some other way, and run the second model inside
`pydantic_ai.framing.second_model_prompt()`. Do not hand-roll an escaper:
escaping only a frame's own closing tag leaves its opener and the `<system>` voice tag free to forge
structure. Tag names are lowercase snake_case. See
<https://pydantic.dev/docs/ai/capabilities/custom/#framing-data-in-prompt-text>.

## Host access

Reviewers enforce this: a capability that reads or writes files, runs commands, or starts processes does so
through `ctx.workspace`, or through a backend or store the user passes to it explicitly. It never calls
host I/O: `open()`, `Path.read_*`/`write_*`/`exists()`, `os` file calls or `subprocess` (pure path
manipulation with `pathlib` is fine). The workspace capability alone sets where the agent
works, its working directory and its limits, so every capability follows them, and adding a capability to an
app that serves many users can't start touching the server's filesystem or open a path to running code on
it. The exceptions are capabilities whose job is to provide the workspace, such as core's `LocalWorkspace`;
a `working_dir=` option that adds one explicitly, as on `FileSystem`, `Shell` and `Coder`; and `CDPBrowser`,
which may connect to, and launch, a browser on the local machine. No other capability gets an exception. Never
make a local workspace the default when the run has none. New capabilities are reviewed against this rule;
existing ones that don't comply yet are tracked in https://github.com/pydantic/pydantic-ai/issues/16938. See
<https://pydantic.dev/docs/ai/core-concepts/workspace/#why-the-workspace-is-a-separate-capability> and
<https://pydantic.dev/docs/ai/capabilities/custom/#files-and-commands-go-through-the-workspace>.

## Multi-tenancy and per-run scoping

Assume one shared `Agent` serves many users and conversations at the same time, under durable execution, including on
engines that register agents and `@durable_operation` steps once at startup (such as Temporal). A capability must keep
those users apart. If one user's run can see or use another user's data, credentials or state, that is a security bug.

The only exception is a capability that can't work this way by design, such as one driving a single browser. It must
say so in its docs and test the incompatibility (see the Tests section of `agent_docs/review-checklist.md`).

- **Let options vary per run.** Any option that can differ by user, tenant or conversation (address, namespace, scope,
  account, credential, client, profile, per-tenant limit) must accept a callable as well as a fixed value:
  `T | Callable[[RunContext[AgentDepsT]], T | Awaitable[T]]`. Accept only a sync callable where the option is read in
  sync code. Do not ship a tenant option that only takes a fixed value, as `Peers` did before #19261.
- **Call that callable in the right place.** Call it in `for_run` only if it is sync and just reads `ctx.deps`. If it
  may be async or do I/O, call it inside the `@durable_operation` that uses its value, or in `get_tools()` or a tool
  call of the toolset a `DynamicToolset` factory returns. Never call it in the factory itself if it does I/O: engines
  can run the factory in workflow code and again in every durable unit, so it must be deterministic given `ctx.deps`.
- **Take tenant identity from `ctx.deps`.** Use authenticated data the application put there. Never take identity from
  model tool arguments, and never from `ctx.conversation_id` alone, because a UI client can supply it. Use
  `ctx.conversation_id` only as a key within a scope taken from `ctx.deps`.
- **Fail closed.** If a callable returns `None`, `""` or an unexpected type, raise a `UserError` or disable the tools.
  Never fall back to an unscoped default or the process environment.
- **Re-authorize every handle the model supplies** (`run_id`, `ref`, address), on every call. Return the same response
  for "not allowed" and "not found".
- **Keep state that changes during a run in `CapabilityState`.** Never keep it on `self`, including on the copy
  `for_run` returns. That copy's fields hold only configuration resolved for the run.
- **Keep state shared across runs behind a pluggable protocol**, accessed via `@durable_operation`, so the user can back
  it with a persistent store. An in-memory implementation is fine as the default or for tests. A process-local registry
  the user can't replace is not.
- **Do I/O only where a durable engine records it:** in a `@durable_operation`, through `ctx.workspace`, or in the
  `get_tools()` and tool calls of an owned `MCPToolset` or `DynamicToolset` with a stable `id`. Never do I/O in
  `__init__`, `for_run` or a `DynamicToolset` factory, or directly in a hook (including `on_activate` and
  `prepare_tools`), an instruction function or a function tool on a `FunctionToolset`. Hooks and instruction functions
  run in workflow code and again on replay, and DBOS runs those function tools there too. An instruction function that
  needs I/O can itself be a `@durable_operation`. The "Durable execution" section of
  `agent_docs/capability-conformance.md` at the repository root has the full requirements.
- **Test isolation.** If the capability has options that vary per run, run one shared `Agent` for several tenants
  concurrently (`asyncio.gather`). If it is stateful or overrides `for_run`, test it under each supported durability
  wrapper.

## Coding standards

- Python 3.11+ (Pyright and Ruff targets)
- **pyright strict** mode -- no `Any` types, full type annotations
- **ruff**: line-length=120, single quotes, max-complexity=15
- CI enforces 100% branch coverage from combined matrix data.
- Do not run coverage locally unless CI reports a specific coverage gap.
- Investigate a reported gap with focused coverage for the flagged file or test.
- docstrings use single backticks (markdown), not RST double backticks
- no typecasting (`as` in TypeScript, `cast()` in Python) -- use type narrowing instead
- prefer the most generic input types possible (reduce dependency chains)
- don't add comments that restate what the code does
- capabilities that add to or edit message history, instructions or tools follow core's
  `agent_docs/message-history-and-caching.md`: history is append-only (except a model-gated instruction
  whose other side is nothing, which is `on_change='rewrite'`), content goes in the channel
  matching who wrote it, framework records are found by type or metadata, never by their text, and
  what a capability tells the model mid-conversation is a `CapabilityPart` kind (see "Framing tags"), with
  `snake_case` tag names, attributes and no preambles; text that can't be one goes through
  `pydantic_ai.framing.wrap()`/`neutralize_tags()` with the tag registered, never a hand-rolled escaper
- every toolset a capability exposes has a stable `id`, the capability's own by default, as the "Durable
  execution" rules in core's `agent_docs/capability-conformance.md` require and its `toolset_id` contract checks

## Writing style

Applies to docs, READMEs, docstrings, comments, commit messages, and PR text.

- No em-dashes (`—`). Use `--` for an aside or interruption, or split into two
  sentences. Em-dash-heavy prose reads as machine-generated.
- State facts, not sales copy. Cut marketing superlatives and hype ("blazingly
  fast", "battle-tested", "the single most expensive thing you can do",
  "footgun") and editorializing adjectives ("sprawling", "noisy", "silently").
- Avoid absolute claims ("never", "always", "guaranteed") unless they are
  literally true and load-bearing. Name the specific mechanism instead of the
  slogan.
- Use bold sparingly -- for the lead-in term of a list item, not to emphasize
  whole sentences.
- Document the why, the constraints, and the non-obvious. Don't restate what the
  code or signature already says.
- Prefer plain ASCII punctuation over decorative Unicode (arrows, fancy quotes)
  in prose and comments.

## Package management

- Change dependencies only when required. Use `uv` and link an issue.

## Local verification

Run Ruff across the repository. Run Pyright and pytest for the paths that you modify.

```bash
uv run --no-sync ruff format --check .
uv run --no-sync ruff check .
PYRIGHT_PYTHON_IGNORE_WARNINGS=1 uv run --no-sync pyright src/pydantic_ai_harness/pydantic_ai_harness/<capability>/ tests/harness/<capability>/
uv run --no-sync pytest -p no:cacheprovider tests/harness/<capability>
```

CI runs the repository-wide typecheck, test, and combined coverage gates.
Do not run repository-wide Pyright, pytest, or coverage locally.
If CI reports a coverage gap, run coverage only for the flagged file or focused test.

The durable-exec contract manifest (`scripts/durable_exec_contract.json`) records the core
definitions the Harness durable engines (`absurd`, `aws_lambda`, `azure_durable_task`, `pgtask`, `render`) depend on, and
harness-only PRs run `tests/durable_exec/test_durable_exec_contract_manifest.py`, which fails when
an engine change leaves it stale: see
[Core changes that engines depend on](../../pydantic_ai_slim/pydantic_ai/durable_exec/AGENTS.md#core-changes-that-engines-depend-on).
A new Harness durable engine needs no `.github/CODEOWNERS` entry. A change there gets the
`area-review:durable-exec` label when the area labeler judges that it materially affects durable
execution (see "Code owners" in `.github/workflows/AGENTS.md`).

### Workspace and Python versions

```bash
uv sync --locked --all-packages --all-extras --group lint
```

Harness and `pydantic-ai-pax` share the root `uv.lock`, `.venv`, and Pyright
configuration. Every workspace package requires Python 3.11 or newer.

## File structure

The tree is discoverable by listing it; only the conventions that are not are
recorded here.

Each released capability is a self-contained package under
`src/pydantic_ai_harness/pydantic_ai_harness/<capability>/` (naming and exports are covered in the
preflight above), with tests under `tests/harness/<capability>/`. It ships **two**
hand-maintained docs: the `README.md` next to the code (GitHub/PyPI) and the
`docs/harness/<capability>.md` page (the docs site at pydantic.dev/docs/ai/harness).
`docs/harness/AGENTS.md` covers keeping them in sync.

Do not add placeholder template files for new capabilities. Start from the
existing `CodeMode` package shape, then delete what the new capability does not
need.

## Contributing rules for AICAs

- Always link sources for any claims made during research
- Commit messages should summarize the "why", not the "what"
