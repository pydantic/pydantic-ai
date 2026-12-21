# native_tools/ Guidelines

Before you add a native tool or change how one is offered to a model, read [Tools, Toolsets and MCP](../../../agent_docs/tools-and-mcp.md). The wire mapping of a native tool lives in the model's own module; [Provider Adapters](../../../agent_docs/provider-adapters.md) covers it.

## Adding a new native tool

- Native tools that represent a cross-provider feature should have a corresponding capability extending `NativeOrLocalTool` in `capabilities/` — capabilities are the primary user-facing API for enabling provider-adaptive tool features on agents
  - Local fallback (e.g., `WebSearch`, `WebFetch`): capability falls back to a function tool on providers without native support
  - Subagent fallback (e.g., `ImageGeneration`, `XSearch`): capability delegates to a subagent running another provider's model via `fallback_subagent_model`
- Keep provider-specific tools with no credible cross-provider abstraction as native tools wrapped in `NativeTool`; don't add a thin provider-agnostic capability until the feature has support or meaningful fallback semantics across providers
- Put portable options directly on the native tool. Put provider-only options in a tool-specific `provider_settings` `TypedDict` whose closed keys, one per model class (e.g. `'openrouter'` for `OpenRouterModel`), each map to a model-specific `TypedDict`. Each adapter reads only its own entry. Keep existing public fields and model-setting alternatives for backward compatibility.
- A setting that restricts what the tool may do never goes in `provider_settings`: other adapters skip those entries, so the restriction would silently stop applying. Keep it top level and list it in `restricting_settings`
- Provider support must be documented in three places: the tool class docstring 'Supported by' list, `docs/native-tools.md` provider table, and field-level docstrings for provider-specific semantics
- When a tool field maps directly to a provider API field name, prefer that name — users may have provider docs open alongside pydantic-ai docs
- Validate mutual exclusivity and limits in `__post_init__` — fail fast with clear messages (e.g., 'Cannot specify both allowed_x_handles and excluded_x_handles')
- Native tool names in pydantic-ai must round-trip through provider APIs — if the API uses a different function name (e.g., xAI sends `x_keyword_search` not `x_search`), preserve the original name when replaying history
- Give each subclass its own `kind`. Subclassing registers the class in `NATIVE_TOOL_TYPES` under that `kind`, and a second class with the same `kind` replaces the first without an error.
- Override `unique_id` when a request can carry more than one instance of the tool, as `MCPServerTool` does.
- Add a tool that cannot work with default arguments to `NATIVE_TOOLS_REQUIRING_CONFIG`, so the CLI does not offer it by name.

## Changing an adapter's support for a tool

- An adapter that cannot apply a restricting setting reports it through `Model.unsupported_native_tool_settings`, so the tool is treated as unsupported. An adapter may skip a setting that only tunes results.
- When an adapter gains or loses a field, update the field's 'Supported by' list and the parameter table in `docs/native-tools.md` in the same PR.
- A native tool is not in any toolset, so `requires_approval` and `ApprovalRequiredToolset` do not apply to it. `MCPServerTool` is sent to OpenAI Responses with `require_approval='never'`.
