<!-- braindump: rules extracted from PR review patterns -->

# Coding Guidelines

## Code Style

<!-- rule:409 -->
- Keep implementation changes focused on the PR's stated purpose. Allow small, accurate documentation and comment improvements that clarify behavior or rationale, including unchanged behavior in another module. Judge these additions by reader value, correctness, and review burden. Request a separate PR when an addition introduces an independent behavior change, design decision, or substantial review work. A package boundary or label alone does not justify splitting a documentation clarification.
<!-- rule:910 -->
- Wrap code identifiers in backticks in user-facing messages (errors, warnings, logs) — Improves readability and clearly distinguishes code elements from prose, making error messages easier to parse and debug
<!-- rule:193 -->
- Centralize validation at one layer to prevent validation drift when requirements change.
<!-- rule:2 -->
- Extract duplicated logic into shared helpers after 2+ occurrences — refactor existing code rather than creating parallel implementations — Prevents bugs from inconsistent implementations, reduces maintenance burden, and creates single sources of truth for validation, transformation, and schema handling
<!-- rule:341 -->
- Remove commented-out code, unused definitions, and superseded implementations — Version control preserves history; dead code creates confusion about intent, control flow, and which implementation is actually active
<!-- rule:559 -->
- Consolidate duplicate logic across conditional branches using combined conditions, extracted variables, or hoisted shared code — Reduces duplication, makes changes easier to maintain in one place, and clarifies that behavior is intentionally shared across branches
<!-- rule:14 -->
- Don't create single-use helpers: inline the code at its only call site. Three kinds of helper may have a single call site: an arm of a dispatch over part, event or message types, a pass of a multi-pass pipeline, and a helper you extract to bring a function under the cognitive complexity limit. Give each arm of more than one statement, and each pass, its own method or module function, like the `_map_thinking_part` and `_map_compaction_part` arms of `AnthropicModel._map_model_response` in `models/anthropic/__init__.py`. Place a complexity helper as [Extract a method](complexity.md#extract-a-method) says. Never write any of the three as a nested `def` — A single-use helper makes readers jump between definitions without buying reuse — A flat arm per type means a new type adds one arm rather than a nested branch, and complexipy counts a nested `def` toward the enclosing function, so it removes no complexity
<!-- rule:21 -->
- Extract model profile logic into dedicated `{provider}_model_profile()` functions in `profiles/{provider}.py` rather than inline in provider classes — Separates profile definitions from provider implementation, making profiles testable in isolation and easier to maintain across providers
<!-- rule:263 -->
- Extract repeated logic into helper methods or top-level functions when patterns recur (e.g., streaming vs non-streaming handlers, serialization, part types, message mappings, model adapters) — Prevents duplication bugs and makes changes easier to apply consistently across all code paths (like both streaming and non-streaming handlers)
<!-- rule:176 -->
- Scope constants, and helpers called more than once from one class or function, to that class or function rather than module level — Reduces namespace pollution, clarifies intent, and prevents accidental reuse of implementation details not designed for broader use. Exception: place a dispatch arm, a pipeline pass or a complexity helper as the single-use helper rule above says
<!-- rule:345 -->
- Extract duplicated logic (validation, types, activity definitions, transformations) to parent classes or shared utilities — prevents drift and reduces maintenance burden across implementations — Keeping shared code in one place (like `_call_tool_in_activity` in `TemporalWrapperToolset`) prevents inconsistencies when logic evolves across multiple implementations (`TemporalFunctionToolset`, `TemporalMCPServer`, etc.)
<!-- rule:284 -->
- Use `model_dump()` for Pydantic model serialization; reserve `TypeAdapter` with `mode='json'` for collections or external SDKs needing JSON-compatible primitives — Prevents manual dictionary construction errors and ensures consistent serialization; `TypeAdapter.dump_python(mode='json')` guarantees primitive types (dicts/lists/strings) instead of `BaseModel` instances when required by external systems
<!-- rule:499 -->
- Compile static regex patterns at module level as constants — avoids recompilation overhead on repeated calls — Prevents performance degradation when regex-using functions are called frequently, as pattern compilation is expensive

## Type System

<!-- rule:0 -->
- Use `isinstance()` for type checking, not `hasattr()`, `getattr()`, `type(obj).__name__`, or discriminator field checks like `part_kind` — Enables proper type narrowing for static analysis and prevents fragile string-based comparisons that break during refactoring
- Don't use `getattr()`/`setattr()` with a non-literal field name to read or copy fields of our own statically-known types (dataclasses, `BaseModel`s, message/part classes), e.g. looping over `fields()` and copying by name — use explicit attribute access (`merged.foo = merged.foo or other.foo`) — Reflecting over known fields by name defeats Pyright's field-existence and type checks and breaks silently on rename; this does not apply to `getattr(obj, 'name', default)` for genuinely optional or duck-typed attributes whose shape isn't statically known
<!-- rule:142 -->
- Use `Literal` types instead of plain `str` for fixed string value sets in parameters, fields, and return types — Makes valid values explicit in type signatures, enabling static type checkers to catch invalid strings at compile time and improving IDE autocomplete
<!-- rule:809 -->
- Create type aliases for complex types (3+ union branches, `dict[str, Any] | Callable` patterns, multi-value `Literal`s) or types used 2+ times — skip aliases for simple one-off internal types — Reduces duplication and improves readability for complex types while avoiding unnecessary abstraction that obscures simple inline hints
<!-- rule:95 -->
- Use `if TYPE_CHECKING:` blocks for optional dependency types with quoted hints — keeps package installable without all deps while preserving type safety — Prevents runtime import errors when optional dependencies aren't installed while maintaining proper type annotations instead of falling back to `Any`
<!-- rule:513 -->
- Type signatures to match runtime reality — if control flow (e.g., `match`/`case`, API contracts) guarantees only specific types reach a code path, narrow the annotation to exclude impossible types from unions — Prevents confusion, enables better type checking, and documents actual behavior rather than overly permissive signatures that suggest unreachable code paths
<!-- rule:46 -->
- Fix type errors properly instead of using `# type: ignore` or `# pyright: ignore` — use type annotations, narrowing, or `cast()` with explanatory comments — Prevents masking real type errors and makes code safer; when suppressions are genuinely needed (complex generics, tool limits), document with error codes and justification so reviewers understand the safety reasoning
<!-- rule:479 -->
- Remove redundant runtime checks when types already constrain the value — prevents noise and maintains type system trust — Redundant assertions (`assert x is not None` for non-`Optional` types, duplicate `isinstance()` checks, etc.) add visual clutter and imply the type system can't be trusted, making code harder to maintain
<!-- rule:469 -->
- Fix type definitions instead of using `cast()` — adjust generics or remove unnecessary unions to match runtime reality — Prevents masking structural type mismatches that indicate design problems; only use `cast()` when runtime logic guarantees safety but static analysis cannot narrow (e.g., after literal checks or known invariants)
<!-- rule:494 -->
- Don't add `| None` to `TypedDict` fields marked `total=False` or `NotRequired` — optionality is already expressed — Prevents redundant type declarations and makes it clear that omission (not None) is the intended optional behavior
<!-- rule:196 -->
- Remove `| None` from type annotations when values are guaranteed to be initialized or always provided — Prevents false optionality in types, making the API clearer and avoiding unnecessary None-checks that can never trigger
- When a merge, dedup, or conflict check misses a difference because a type's `__eq__` ignores part of its state, fix that `__eq__`, not the checking code — Generic comparison code stays a plain `==`, and every other caller comparing the type gets the corrected answer

## Error Handling

<!-- rule:895 -->
- Raise `ModelRetry` for recoverable tool errors (timeouts, validation failures, missing params) — enables automatic retry with corrected input instead of terminal failure — Distinguishes transient/fixable errors from hard failures, allowing the agent to self-correct rather than propagating error messages to users
<!-- rule:400 -->
- Use `assert` for invariants that should never fail, not `RuntimeError('Internal error')` or `pragma: no cover` — Asserts document assumptions and fail fast in development; `RuntimeError` obscures programming errors as runtime issues and `pragma: no cover` hides untested branches
<!-- rule:32 -->
- Use `!r` format specifier for identifiers in error messages (e.g., `f'Tool {name!r}'` not `f'Tool `{name}`'`) — Provides consistent, unambiguous quoting that clearly delimits values and handles edge cases like empty strings or special characters.
<!-- rule:353 -->
- Fail fast on explicit user config conflicts without API-defined precedence — Clear errors prevent arbitrary overrides
- Fall back gracefully on internal or automatic setting conflicts — Internal fallbacks enable cross-provider compatibility when constraints are inferred or propagated
- Warn when API-defined precedence overrides an explicit user value. This excludes one capability's value overriding another's: the user chose the order (see [capabilities/AGENTS.md](../pydantic_ai_slim/pydantic_ai/capabilities/AGENTS.md)) — Documentation does not replace runtime feedback; warnings identify affected call sites, persist in logs and test suites, and make suppression explicit in source
- Make override warnings actionable by naming the overridden value and what took precedence — Users must be able to change the input that triggered the warning
- Emit an override warning only when code proves the user supplied the overridden value — False positives make warnings untrustworthy and train users to suppress real problems
<!-- rule:337 -->
- Inherit new exception types from existing base exceptions like `UnexpectedModelBehavior` when semantically appropriate — Maintains backward compatibility so user code catching parent exceptions continues to work when new exception types are introduced
<!-- rule:320 -->
- Catch specific exception types instead of bare `except Exception` when failure modes are known — Prevents catching unexpected errors that should propagate, makes debugging easier, and documents expected failure cases
<!-- rule:1104 -->
- Validate input parameters before expensive operations — fail fast to avoid wasted computation — Prevents unnecessary resource consumption and provides faster feedback when invalid inputs are detected
<!-- rule:130 -->
- Trust validated invariants and use defaults over assertions — reduces brittle failures and improves resilience — Assertions crash on unexpected states; defaults and graceful handling keep the system operational when assumptions don't hold, while trusting earlier validation stages avoids redundant defensive checks.

## Naming

<!-- rule:280 -->
- Drop redundant prefixes when context is clear — prefer `ToolConfig.description` over `ToolConfig.tool_description`, `MCPServerTool.label` over `MCPServerTool.server_label` — Reduces noise and improves readability since the class/module name already provides context (e.g., `tool_config.description` is clearer than `tool_config.tool_description`)
<!-- rule:198 -->
- Rename methods/functions when their behavior changes — names must reflect actual scope, return values, and abstraction level — Prevents confusion and bugs when implementation evolves (e.g., `_call_function_tool` handling output tools should become `_call_tool_traced`)
<!-- rule:321 -->
- Use specific parameter/variable names that convey semantic meaning — prefer `toolset_id`, `memory_id`, `config_data` over generic `id`, `name`, `data` — Improves code readability and prevents confusion when multiple IDs or data objects are in scope
<!-- rule:488 -->
- Avoid redundant type suffixes (`Value`, `Type`, `Class`, `_dict`, `_list`, `_str`) when type is clear from annotations or context — Reduces noise and improves readability since Python's type system already documents the type explicitly
<!-- rule:770 -->
- Use `UPPER_CASE` for module constants; prefix with `_` if internal (`_MAX_RETRIES`) — Distinguishes public API from internal implementation details and signals immutability

## Imports

<!-- rule:464 -->
- Place all imports at the top of the file, not inline within functions or test bodies — Ensures imports are visible at module load time, prevents hidden dependencies, and follows Python conventions for clarity and consistency
<!-- rule:77 -->
- Handle optional dependencies: (1) import inside functions to defer requirements, OR (2) use `try`/`except ImportError` at module level with helpful errors directing to install groups like `[web]`, `[bedrock]` — Keeps the package installable without all dependencies while providing clear guidance when optional features are used. Apart from imports under `if TYPE_CHECKING:` and optional ones a module carries on without after catching `ImportError`, all of a module's module-level imports must be installed by one extra that requires one of them, since an SDK release can stop installing a package its SDK used to bring in: `tests/test_extra_imports.py` enforces it from the installed metadata
<!-- rule:141 -->
- Remove unused imports — reduces dependency bloat and keeps the module namespace clean — Prevents accidental dependencies, reduces cognitive load when reading code, and avoids circular import issues
<!-- rule:223 -->
- Remove duplicate imports — keep only one declaration per imported item — Prevents confusion, reduces file size, and avoids potential issues if imports have side effects

## Testing

<!-- rule:432 -->
- Remove tests when redundant, obsolete, or duplicative — each test should verify distinct, valuable behavior that currently exists — Reduces maintenance burden and keeps test suite focused on actual behavior; prevents false confidence from tests covering non-existent code paths or duplicating coverage without verifying edge cases
<!-- rule:97 -->
- Avoid `# pragma: no cover` — write tests instead. Only use for truly untestable code (defensive guards, platform branches, optional deps unavailable in CI) — Coverage pragmas hide gaps in test coverage; proper tests prevent regressions and document expected behavior, while pragmas should only mark code paths that cannot be executed in testing environments
- Write nothing after a `# pragma: ...` marker on its line — no trailing prose, no second `#` comment (tooling directives like `# pyright: ignore[...]` are the exception). When the exclusion needs a rationale, put it on its own comment line above the statement — Keeps the marker itself machine-readable and uniform across the codebase, while the reason stays visible to the next reader

## Documentation

<!-- rule:390 -->
- Use provider-prefixed model identifiers (`{provider}:{model}`) and platform-specific formats (e.g., AWS Bedrock requires `us.anthropic.claude-{model}-{version}:0`) — Prevents misconfiguration and API errors by matching exact identifier formats required by each platform, ensures consistency across docs and code

## General

<!-- rule:449 -->
- Update Python dependencies with `uv` so the dependency change also updates `uv.lock`. Use `make sync` to regenerate the lockfile when needed. `make install` installs the existing lockfile and development hooks; it does not regenerate `uv.lock`. Investigate unrelated lockfile changes before committing.
<!-- rule:717 -->
- Override profile properties in model/provider classes, not in shared profile functions — Prevents provider-specific logic from leaking into shared utilities like `anthropic_model_profile()` that multiple providers (OpenAI, Bedrock, etc.) depend on — keeps profiles reusable and avoids cross-provider bugs
<!-- rule:-3 -->
- Check `pydantic_ai/_utils.py` for an existing shared helper or typeguard before writing a new one — it's the canonical home for cross-module utilities (e.g. `is_str_dict` narrows `Any` to `dict[str, Any]`, `is_set` for `Unset` sentinels, `guard_tool_call_id`) — Prevents duplicating helpers that already exist and keeps narrowing/validation logic consistent across the package

## Topic Guides

Check these when working in specific areas:

- **[Code Simplification & Idioms](code-simplification.md)**: When refactoring code for clarity or looking to simplify complex patterns
- **[Documentation](documentation.md)**: When writing or reviewing documentation, comments, docstrings, examples, or other user-facing text
- **[Design Principles](philosophy/principles.md)**: Before proposing or reviewing a new feature, public API, default change or design choice with more than one reasonable option, and to decide when to ask a maintainer instead
- **[API Design & Interfaces](api-design.md)**: When designing or modifying public APIs, parameters, or class interfaces
- **[Async & Concurrency](concurrency.md)**: When spawning tasks, using task groups or cancel scopes, creating locks/events/streams, writing async context managers or generators, crossing a thread or event-loop boundary, or testing any of it
- **[Capability Conformance](capability-conformance.md)**: When adding a capability, changing what one contributes (tools, tool hooks, instructions, parts it enqueues, a workspace), or reviewing a PR that does
- **[Conversation Storage](conversation-storage.md)**: When changing `Conversation`, `ConversationStore` or a backend, editing a run's history from framework code, or changing how a harness capability stores or searches conversations
- **[Message History & Prompt Caching](message-history-and-caching.md)**: When enqueuing, editing, or rendering messages, contributing instructions or tools, wrapping content in tags, or converting history to or from a UI protocol; also when compacting history, showing the model state that changes, or reviewing any of it (its "This check" section, and the [architecture](message-history/architecture.md), [compaction](message-history/compaction.md), [capability state](message-history/capability-state.md) and [failure classes](message-history/failure-classes.md) pages)
- **[Agent Loop, Run and Output](agent-loop.md)**: When changing how a run starts, steps, retries, streams, pauses or ends, how tool calls and output are processed under `end_strategy`, or the run methods and their results
- **[Instrumentation](instrumentation.md)**: When changing what a run exports to OpenTelemetry (spans, attributes, events, metrics, content flags, `InstrumentationSettings`, `RunContext.instrumentation`), or reviewing a PR that does
- **[Pydantic Evals](evals.md)**: When changing `pydantic_evals`, its docs or tests, a span or attribute name that evals reads, or the spec loader in `pydantic_ai/_spec.py`
- **[Pydantic Graph](graph.md)**: When changing `pydantic_graph`, its docs or tests, or how `pydantic_ai` builds and drives its agent graph
- **[Tools, Toolsets and MCP](tools-and-mcp.md)**: When changing how a tool is defined, listed, validated, called or deferred, a toolset or wrapper, the MCP client, a native tool or a common tool
- **[Pydantic AI Slim Architecture](pydantic-ai-slim.md)**: When changing agents, tools, output, message history, providers, profiles, capabilities, toolsets, UI adapters, or durable execution
- **[UI Adapters](../pydantic_ai_slim/pydantic_ai/ui/AGENTS.md)**: When changing the AG-UI or Vercel AI adapter, the event streams, the web chat UI, what a client may send, or what is sent to it
- **[Provider Adapters](provider-adapters.md)**: When changing anything under `models/`, `providers/`, `profiles/`, `embeddings/` or `images/`, or `_model_errors.py`, `_fallback.py` or `direct.py`, or reviewing a pull request that changes any of them
- **[Cognitive Complexity](complexity.md)**: When pre-commit or CI reports a function's cognitive complexity, or before you add a branch to a function that is already over the limit
<!-- /braindump -->
