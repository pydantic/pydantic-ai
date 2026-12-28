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

Reviewers enforce this: every capability must work inside one shared `Agent` serving many users, tenants,
and conversations concurrently. Durable execution engines (Temporal, DBOS, Prefect) register agents,
workflows, and `@durable_operation` steps once at process startup before launching recovery, so
applications cannot construct a fresh `Agent` per user or per request.

Design every capability and its pluggable backends against these rules:

- **Per-run configuration on the field itself.** Any option that can vary per user, tenant, or
  conversation (a tenant namespace, peer address, account or principal ID, credential, storage or source
  scope, browser profile or storage state, provider client, egress policy, secret env, or budget limit)
  must accept either a static value or a per-run callable on that field
  (`T | Callable[[RunContext[AgentDepsT]], T]`, or `Awaitable[T]` when resolved inside an async hook or
  durable operation). Where a pluggable backend reads `RunContext` itself (such as
  `RunScopedHistorySource.for_run(ctx)` from #17385), built-in implementations must still accept a
  per-run callable on their scope option so callers do not need wrapper classes for common cases.
  Static-only tenant options force rewrites once a capability meets a multi-tenant server (as happened
  with `Peers` before #19261).
- **No process-local state or single-process lifecycles.** Keep per-run mutable state in
  `CapabilityState` (not on `self`, which concurrent runs share) and keep cross-run or cross-worker
  state behind a pluggable persistent backend protocol (`PeerNetwork`, `MemoryStore`,
  `ConversationStore`) accessed through `@durable_operation`. Do not store per-tenant queues, timers,
  or live handles in module globals or in-process registries that cannot survive replay or multi-worker
  deployments.
- **Resolve I/O inside durable steps, not `__init__` or `for_run`.** `Agent` construction runs once at
  boot with no user context. `AbstractCapability.for_run(ctx)` runs in workflow code under durable
  engines, so it must stay deterministic and free of I/O or resource acquisition. Resolve database
  lookups, tokens, or network clients inside `@durable_operation`, tool execution, or owned-toolset
  activation (`on_activate`).
- **Fail closed and bind identity server-side.** Derive tenant, user, and scope identifiers from
  `RunContext` (`ctx.deps` or `ctx.conversation_id`) on the server side; do not accept them as
  model-supplied tool arguments. When a per-run callable returns `None`, `""`, or an unexpected type,
  fail closed (raise `UserError` or disable that capability's tools for the run) -- do not fall back to
  an unscoped/all-tenants default or a process environment variable. Treat any opaque ID or handle the
  model passes back (`run_id`, `ref`, peer address) as untrusted input, re-authorize it against the
  calling run's scope on every call, and return the same response for "not allowed" and "not found".
  See `THREAT_MODEL.md` ("Persistent state and tenant identity").
- **Test concurrent tenants and durability.** Any capability with per-run scoping or backend state must
  include (1) a test running one shared `Agent` concurrently across distinct tenants (`asyncio.gather`)
  checking for zero cross-tenant leakage, and (2) a durable execution test (`TemporalDurability` or
  equivalent) checking that per-run `ctx.deps` scoping holds across activity and replay boundaries.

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
