# API Design & Interfaces

> Rules for designing public APIs, managing visibility, backward compatibility, and API patterns

**When to check**: When designing or modifying public APIs, parameters, or class interfaces

## Rules

### Start from a baseline

- Before proposing a design, check what Claude Code and other agent frameworks and tools do for the same problem, and treat that as the sane baseline: state where the proposal matches it and why it differs where it does. An approach users already know from those tools is the default to beat, not to rediscover.

### Compatibility impacts

- Treat previously valid user code that now needs modification as a compatibility impact.
- Preserve compatibility unless the bridge retains incorrect behavior, creates a permanent legacy-only API, or makes the contract contradictory.
- When no valid bridge exists, identify the exact exception in `docs/version-policy.md`.
- Without an applicable exception, deprecate the old behavior before removal or wait for a major release.
- Treat non-underscore symbols on public modules and classes as public by default. A missing docstring alone does not make a symbol internal.
- Treat additions to released public unions as compatibility-relevant changes. Inspect attributes common to prior arms and exhaustive consumers.
- Do not add semantically false fields only to preserve a union's previous structural shape.
- For every permitted compatibility impact, add the `compatibility impact` label and a release note.
- Add a `[!WARNING]` PR section that names affected code, the policy exception, and the migration.
- Add an exact API-check waiver when the deterministic compatibility gate reports the permitted change: a `.github/api-compatibility-waivers/<fingerprint>.json` file, named by the fingerprint the gate reports, holding `against` (the release tag the gate compared with), `reason`, and `pull_request` (your PR's URL). The waiver still counts when a release ships before your PR merges: the gate accepts a waiver against an older release while the release it compares with doesn't hold the file. If that release already holds the file, replace its contents with this PR's waiver.
- Treat model-name `Literal` aliases (listed under `model_name_literals` in `.github/api-compatibility-allowlist.json`; add one there when the gate reports a change to it) as autocompletion aids. The gate passes changes to their `Literal` string members, and any change whose new value is nothing but string `Literal`s, such as an SDK type replaced by a curated `Literal`; any other change to them still needs a waiver. An arm the new value drops that isn't a string `Literal`, such as `str |` or that SDK type, counts as removed names. Removing a name from an alias without a `str |` arm is a permitted compatibility impact: add the `compatibility impact` label and a release note. Code that passes the removed name stops type-checking.
- Treat registry constants (listed under `growing_collections` in `.github/api-compatibility-allowlist.json`, such as Pax's `SETTING_FIELDS` and `STRING_SETTINGS`, or `CAPABILITY_TYPES`) as growing: the gate passes a change that only adds entries to the `dict` or `set` literal, or, for a comprehension over a single tuple or list literal like `CAPABILITY_TYPES`, only adds items to that sequence. Removing an entry or changing an entry's value still needs a waiver, as does changing a comprehension's key, value or filter, and removing a setting needs a deprecation first. List another registry there when adding entries to it is never a compatibility impact.
- Change the `description` of a `Field(...)` default without a waiver: the gate passes a value change whose two sides are calls to the bare name `Field` with the same positional arguments and the same keywords, in the same order, apart from `description`. Any other change still needs a waiver, including a switch to `pydantic.Field`.

<!-- rule:146 -->
- Prefix implementation details with underscore (`_`) and exclude them from `__all__` to avoid accidental public API commitments.
<!-- rule:29 -->
- Export commonly-used types and classes from top-level `pydantic_ai` package — hides internal structure and simplifies user imports — Makes the public API easier to use and allows internal refactoring without breaking user code that would otherwise depend on specific submodule paths
<!-- rule:124 -->
- Use `_: KW_ONLY` marker before optional fields in dataclasses/Pydantic models — Prevents breakage when adding parameters — callers can't accidentally pass defaults positionally, ensuring backward compatibility when fields are added or reordered
<!-- rule:56 -->
- Prefer instance methods when accessing `self` attributes or enabling polymorphism; use module-level functions when no instance state is needed — Reduces unnecessary coupling and parameter passing while enabling proper polymorphism; extract shared logic to private top-level helpers to avoid duplication across classes
<!-- rule:491 -->
- Keep old names as deprecated aliases when renaming public API elements — prevents breaking existing code — Maintains backward compatibility so users can migrate gradually rather than experiencing immediate breakage when upgrading
<!-- rule:775 -->
- Return new collections from transform functions instead of mutating inputs to prevent surprising side effects. Exceptions: performance-critical paths or functions named `update_*`/`*_inplace`.
<!-- rule:367 -->
- Don't access or modify private attributes (`_prefixed`) — use public APIs, properties, or constructor parameters — Prevents breakage when internal implementation changes and ensures compatibility with library updates
<!-- rule:72 -->
- Promote settings to base classes (`ModelSettings`, embedding settings) when 2-3+ providers support them; maintain backward compatibility with automatic mapping from new common fields to legacy provider-prefixed fields — Prevents API duplication across provider-specific subclasses (e.g., `OpenAIEmbeddingSettings`, `CohereEmbeddingSettings`) while preserving backward compatibility when refactoring provider-prefixed parameters (e.g., `cohere_`, `openai_`) to shared fields
- Never change a shared default, public signature, or abstraction to accommodate one new feature — if a new type only behaves correctly once an existing public default is rewritten, the new type's design is wrong — Fix the new code instead, or split the shared change into its own PR with maintainer sign-off, so one caller's needs don't silently change behavior for every existing user
<!-- rule:302 -->
- Keep `NativeToolReturnPart.content` flat and non-redundant — avoid duplicating part fields, repeating `return_value` data, single-key wrappers, or unnecessary lists — Reduces API surface area, prevents inconsistencies between duplicate fields, and simplifies consumption for both users and AI assistants
<!-- rule:265 -->
- Use `'provider:model'` format (e.g., `'openai:gpt-4'`, `'anthropic:claude-3'`) and `infer_model()` for instantiation — Ensures consistent model reference syntax across code, docs, and CLI; provides unified instantiation interface that prevents fragmentation
<!-- rule:1187 -->
- When an upstream API or protocol removes a capability we already expose, make the option that configured it warn and degrade; reserve `UserError` for a requested operation that can't return a result — Raising on an option that used to work converts an upstream removal into a breaking change on our side, which the [version policy](../docs/version-policy.md) rules out for minor releases — The `raise UserError('... is not supported ...')` precedents in `models/` are not a counter-example: each one has raised since the surface was introduced, so no working code ever started failing. The test is whether the application can carry on without the capability. An unapplied log level or a sampling handler the server can no longer invoke leaves the application working, so warn and continue. An operation with nothing to return — a call the server can't run, an output mode the model can't produce — has no degraded form, so it raises.
