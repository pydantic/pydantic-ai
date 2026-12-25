<!-- braindump: rules extracted from PR review patterns -->

# `docs/` guidelines

Follow the general [documentation guidance](../agent_docs/documentation.md). These rules cover published Markdown under `docs/`.

## Links and structure

- Use reference-style links for API elements: `[ElementName][module.path.ElementName]`. They provide hover documentation and API navigation on the published site.
- Write the project name as `Pydantic AI`.
- Use admonitions (`!!! note`, `!!! warning`) for callouts, not blockquotes or GitHub alerts.
- Keep provider-specific configuration and behavior in `docs/models/{provider}.md` and `docs/api/models/{provider}.md`. General guides use a minimal provider-agnostic example and link to the provider page.
- In provider feature tables, use a `Notes` or `Provider Support Notes` column for variations, limitations, and special values. Use the standard labels `Full feature support` and `Limited parameter support`, and put unsupported variants in the `Unsupported` column.

## Security claims

Follow the [security claims rules](../agent_docs/documentation.md#security-claims). They apply to every user-facing text, including docstrings that render as API pages. The cases that keep coming up in `docs/`:

- `Shell(allowed_commands=...)` validates the first token, and `harness/shell.md` warns "Best-effort, not a security boundary", so it does not run those commands "and nothing else".
- `workspace-custom.md` says "Authority doesn't limit what the agent can do. Use tool approval or a sandbox for that.", so per-path authority is not per-path "trust".
- `BubblewrappedWorkspace` says it is "**not a security boundary** and **not a sandbox for untrusted code or untrusted agents**", and points at the hosted sandboxes, whose own pages do call them sandboxes.
- `capabilities/custom.md` says a capability's `authority` ceiling covers what it sends mid-conversation, its instructions and the tool definitions from `get_toolset`, but not tools added through `get_wrapper_toolset` or tool return values, so "everything a capability adds" claims more than the ceiling gives.

## Examples

- Keep code examples executable unless they require external services, credentials, or non-deterministic behavior. Use mocks or fixtures when they keep the example representative.
- Put example-level exclusions on the fence rather than adding tooling suppressions to pedagogical code. A `test="skip"` needs a reason, inline as `test="skip - <reason>"` or in a `<!-- test="skip": <reason> -->` comment on the line above the fence (enforced by `tests/test_docs_skip_reasons.py`). Examples that are linted are also type-checked with pyright; opt one out with `typecheck="skip - <reason>"` only when no natural fix exists, such as a deliberate type error or an uninstalled dependency.
- An example that builds a module-level `Agent` without running it should say so with `run_agent="<variable>"` on its fence. The example's test then runs that agent with a `TestModel` that calls no tools and the prompt `'Hello'` (or `run_prompt="..."`), which fails on what construction skips, like capability and toolset conflicts. Its output is not compared with anything. Opt out with `run_agent="skip - <reason>"` when the agent can't run here, such as one that needs a real sandbox, directory or priced model. Keep backticks out of the reason: a backtick in a fence's info string stops Markdown from opening the code block. `test_examples_that_build_an_agent_run_it` enforces this, for every agent an example builds: `run_agent` runs one of them, so any other one still has to run. `AGENTS_NOT_RUN_ALLOWLIST` in `tests/test_docs_agents_run.py` counts the unrun agents on each page not yet fixed. The counts may only go down, so lower a page's count when you fix one of its examples, and remove the page at zero.
- Use `{gateway_toggle="skip"}` for examples that use features unavailable through Pydantic AI Gateway. Keep the marker on unsupported examples even when the renderer does not automatically toggle explicit provider constructors; see the [renderer contract](https://github.com/pydantic/unified-docs/blob/877c3a80f635bd100b86599c76e1873f3983ec57/README.md#gateway-toggle-examples).
- Check Google examples against Google Cloud support before allowing Gateway variants. Mark Gemini API-only examples with `{gateway_toggle="skip"}`. Link to [Google model guidance](models/google.md) when documenting Gateway support.
- Keep `gateway_toggle` separate from `test` and `lint` metadata. The flag controls rendered Gateway variants and does not suppress example checks.
- Combine parameter variations when one example plus notes preserves every meaningful difference. Split examples when use cases, prerequisites, or constraints differ.
- Use examples that demonstrate a credible user task or decision without introducing complexity unrelated to the feature.

## Rendered previews

- Use a rendered preview when you need to check documentation visuals, links, or other rendered behavior.
- On a Pydantic AI pull request, apply `trigger:docs-preview` to request navigation validation and a rendered preview from unified-docs. Dispatch removes the label; re-add it after source changes.
- Read the separate `pydantic-docs[bot]` navigation and preview reports. Verify their reported SHAs match the head you want to inspect.
- Use the preview's **this commit** link to inspect that source head. The stable **latest** link points to the latest deployed preview and can lag behind source changes.
- Fork PRs receive navigation validation only. If you need a rendered preview, ask a maintainer to arrange one for the reviewed fork head.
- On a unified-docs renderer pull request, use its separate `trigger:docs` label for Docs Self-Preview. It builds the site and posts its rendered URL.

<!-- /braindump -->

# Front pages: `docs/index.md` and `README.md`

The docs index and repository README tell the same story on two surfaces. Keep their shared wording and code examples synchronized while preserving the markup each renderer needs:

- `docs/index.md` uses relative links, tabs (`=== "..."`), numbered annotations (`(1)!`), and MkDocs-only markup.
- `README.md` uses absolute documentation links, `###` sections instead of tabs, and plain one-line `#` comments instead of annotations.
- Mirrored code examples remain code-identical; only comments, annotations, link forms, and fence attributes may differ.
- README snippets that cannot run in the documentation test environment are excluded by `tests/test_examples.py`, not by fence attributes, so README fences remain compatible with GitHub rendering.
- When the shared tagline or Harness framing changes, check `docs/harness/index.md` and `src/pydantic_ai_harness/README.md` too.

# Pax front pages: `docs/harness/pax.md` and `src/pydantic_ai_pax/README.md`

The Pax page and the Pax README tell the same story on two surfaces, and `tests/pax/test_docs_parity.py` holds them together. Edit both:

- The page uses relative links; the README uses absolute documentation links and keeps its badges. A relative link in the README resolves against `src/pydantic_ai_pax/`, not `docs/`, so `../cli.md` would point at nothing on GitHub, and PyPI does not resolve relative links at all.
- Both name models themselves rather than by alias. The page is in `EXEMPT_PAGES` of `tests/test_docs_model_aliases.py` because it documents Pax's own default model and the `account@model` syntax with real Codex IDs, which an alias would misstate. A code block is the one place on the page where an alias is allowed, since the parity test resolves aliases there and nowhere else.
- Code blocks and prose both stay identical: a command a reader copies, and the wording around it, must be the same on both.
- Nothing regenerates either one.

# Model names

- Name models with an alias from [`model_aliases/aliases.json`](model_aliases/aliases.json), never a model ID. Chat models use `<provider>:<tier>`, with the tiers `small`, `medium`, `large`, and `xlarge`; every chat provider defines all four. Realtime, image generation, embedding, and transcription models use `<provider>:realtime`, `<provider>:image`, `<provider>:embedding`, and `<provider>:transcription`.
- Pick a chat tier by the model's role in the example: `medium` for a generic example, `small` for a cheap side task such as a simple judge, and `large` or `xlarge` when the example needs a more capable model.
- `{{ openai:medium }}` resolves to the full model string, as in `Agent('{{ openai:medium }}')` or `gateway/{{ openai:medium }}`. `{{ openai:medium.name }}` resolves to the bare model name, as in `OpenAIResponsesModel('{{ openai:medium.name }}')`, `openai-chat:{{ openai:medium.name }}`, or `model_name='{{ openai:medium.name }}'` in example output.
- Aliases stand only for models served under their provider's own IDs. Third-party catalogs, such as OpenRouter, Snowflake, or Heroku, keep their own model IDs.
- Don't name or describe the aliased model in prose, labels, or comments, since the alias can move. Write "an OpenAI model", not the model's name.
- The exceptions are pages about specific models or versions, such as provider pages under `models/` or the changelog. `tests/test_docs_model_aliases.py` fails on model IDs anywhere else; register an exception in its `EXEMPT_PAGES` or `EXEMPT_DIRS`, with the reason.
- To move the docs to a new model, edit only `model_aliases/aliases.json`, following [`model_aliases/AGENTS.md`](model_aliases/AGENTS.md), then run `make update-examples` to refresh example output that depends on the model, such as costs; it keeps the aliases. The docs site and `tests/test_examples.py` resolve the aliases. The READMEs that `tests/test_docs_parity.py`, `tests/harness/test_docs_parity.py` and `tests/pax/test_docs_parity.py` compare with docs pages keep concrete model IDs, since GitHub can't resolve aliases; update them when those tests fail.
