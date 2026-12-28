# Tools, Toolsets and MCP

Read this before changing how a tool is defined, listed, validated, called or shown to the model: `tools.py`, `_function_schema.py`, `_json_schema.py`, `_json_schema_keywords.py`, `tool_manager.py`, `toolsets/`, `mcp.py`, `_mcp.py`, `_mcp_apps.py`, `_mcp_compat.py`, `_tool_search.py`, `native_tools/` and `common_tools/`.

Other guides own the neighbouring code. Read the one that matches the change:

- How tool calls are ordered, run and turned into history under `end_strategy` (`_tool_execution.py`): [Agent Loop, Run and Output](agent-loop.md).
- A provider's schema transformer (`profiles/`, `providers/`) or its native tool wire mapping (the model's own module, `models/<provider>.py` or `models/<provider>/`): [Provider Adapters](provider-adapters.md). This guide owns the base classes those build on.
- What a tool definition, tool return or tool change puts into history: [Message History & Prompt Caching](message-history-and-caching.md).
- A durable engine's wrapping of a toolset: [durable_exec/AGENTS.md](../pydantic_ai_slim/pydantic_ai/durable_exec/AGENTS.md).
- `_ssrf.py` and `common_tools/web_fetch.py`: the `url-fetch` review check in `.github/pr-review-checks/prompts/url-fetch.md`.

Directory rules are in [toolsets/AGENTS.md](../pydantic_ai_slim/pydantic_ai/toolsets/AGENTS.md) and [native_tools/AGENTS.md](../pydantic_ai_slim/pydantic_ai/native_tools/AGENTS.md).

last checked: 2026-12-22 @ a46b2ff2587cbf30d73cebf10bcf65f140bb7b5f

## What the area is for

The area turns Python functions, MCP servers and provider-run tools into one thing the loop can use: a `ToolDefinition` the model is shown, a validator for the arguments the model sends, and a way to run the call or defer it. Everything that adds tools (an agent's own functions, a capability, an MCP server, code mode) does it through a toolset, and every call goes through `ToolManager`.

## How it's built

- **Definition.** `Tool` (`tools.py`) wraps a function. `function_schema()` (`_function_schema.py`) builds the pydantic-core validator and the JSON schema from the signature and docstring. `ToolDefinition` is the serializable record sent to a model: name, schema, `kind` (`'function'`, `'output'`, `'external'`, `'unapproved'`), `tool_kind`, `defer_loading`, `return_schema`, `toolset_id`, `capability_id`. `ToolDefinition.defer` is true for `'external'` and `'unapproved'`.
- **JSON schema.** `JsonSchemaTransformer` (`_json_schema.py`) walks a schema and lets a subclass rewrite each node through `transform()`. `InlineDefsJsonSchemaTransformer` inlines `$ref`s. Provider subclasses live with their provider: `OpenAIJsonSchemaTransformer` and `GoogleJsonSchemaTransformer` in `profiles/`, `AnthropicJsonSchemaTransformer` and `BedrockJsonSchemaTransformer` in `providers/`. `_json_schema_validation.py` serves only `StructuredDict(validate=True)` output, not tool arguments.
- **Toolsets.** `AbstractToolset` (`toolsets/abstract.py`) is the contract: `id`, `for_run`, `for_run_step`, `__aenter__` / `__aexit__`, `get_instructions`, `get_tools`, `call_tool`, `get_tool_for_tool_def`, `apply`, `visit_and_replace`. Leaves list and call tools themselves: `FunctionToolset`, `ExternalToolset`, `MCPToolset`. `CombinedToolset` merges children, and its `get_tool_for_tool_def` skips a `PrefixedToolset` over a plain `MCPToolset` when the name lacks its prefix. `WrapperToolset` delegates to `wrapped`, except `id` (`None`), `get_tool_for_tool_def` (the default, which lists through `get_tools`) and `tool_name_conflict_hint` (the default). `FilteredToolset` and `PreparedToolset` (and `DeferredLoadingToolset`, `IncludeReturnSchemasToolset`, `SetMetadataToolset` built on it) override `get_tools`; `ApprovalRequiredToolset` overrides `call_tool`; `PrefixedToolset` and `RenamedToolset` override both, to map names back. `DynamicToolset` holds the toolset a factory returns and manages its lifecycle.
- **Per run and per step.** Each run, the agent builds its toolset (a `CombinedToolset` of its toolsets, wrapped for `prepare_tools` and the capabilities' wrapper toolsets, then joined with the output toolset), calls `for_run()` on it, then enters it. `ToolManager.for_run_step()` calls `for_run_step()` on the toolset, lists tools with `get_tools()`, checks tool kinds, drops tools superseded through `unless_tool_kind`, and carries retry counts to the next step.
- **A call.** `ToolManager.handle_call()` is `validate_tool_call()` then `execute_tool_call()`. Validation resolves the name, runs the validate hooks, the tool's `args_validator` and `args_validator_func`. Execution runs the execute hooks around `toolset.call_tool()`. Failures leave as `ToolRetryError` (a retried `ToolReturnPart`) or `ToolFailedError`; deferrals leave as `CallDeferred` or `ApprovalRequired`.
- **MCP client.** `MCPToolset` (`mcp.py`) wraps a FastMCP `Client`. It accepts a URL, a script path, a transport, an in-process server or a pre-built `Client`. `_mcp_compat.py` reads MCP model fields by either spelling, because the code runs on two SDK generations (see below). `_mcp.py` maps MCP sampling messages to and from Pydantic AI messages. `_mcp_apps.py` holds the two records that ride on `ToolReturnPart.metadata`, `'mcp_app'` (MCP Apps) and `'mcp_result'` (result `_meta` and user-only blocks), and their binary redaction, and never imports `mcp`.
- **Native tools.** An `AbstractNativeTool` subclass (`native_tools/`) is a request for a tool the provider runs. Subclasses register by `kind` in `NATIVE_TOOL_TYPES`. Each model class declares which it supports and maps them in its own module. `NativeOrLocalTool` capabilities choose between the native tool and a local fallback.
- **Tool search.** A tool with `defer_loading=True` is hidden until revealed. Reveals come from provider-native search (`NativeToolSearch*Part`), from the local `search_tools` tool (`ToolSearch*Part`), or, for a deferred capability's own tools, from loading the capability. Search reveals are read back from history by `parse_discovered_tools()`.
- **Common tools.** `common_tools/` holds ready-made function tools over third-party APIs (DuckDuckGo, Tavily, Exa) and the local fallbacks for native tools (`web_fetch`, `x_search`, `image_generation`).

## External surfaces

Check a claim about any of these against the installed SDK types, the spec page or a cassette before you rely on it. The SDK versions below reflect the 2026-12-10 survey. The `last checked` date tracks repository changes.

- **MCP SDK generations.** `pydantic-ai-slim[mcp]` requires `fastmcp-slim[client]>=3.3.0,!=4.2.6,!=4.2.7,!=4.2.8,!=4.2.9,<5` (`pydantic_ai_slim/pyproject.toml`). FastMCP 3 runs on MCP SDK v1, whose model fields are camelCase. FastMCP 4 runs on MCP SDK v2, whose fields are snake_case. The workspace locks FastMCP 4.2.10 and `mcp` 2.3.0 (`uv.lock`), and FastMCP 3 is tested in its own CI job (#13721). 4.2.6–4.2.9 are excluded because they keep a stdio server alive after the toolset is dropped (#15162, cap in #15177); 4.2.10 fixed the leak (#15175).
- **MCP protocol versions.** `mcp` 2.3.0 lists the handshake revisions `2024-11-05`, `2025-03-26`, `2025-06-18`, `2025-11-25` and one modern revision, `2026-07-28` (`mcp_types/version.py`). A modern session has no `initialize` handshake: `Client.initialize_result` is `None`, there is no `logging/setLevel`, a server sends `list_changed` only while it handles a request, or on a `subscriptions/listen` stream the client opened, which `MCPToolset` does not open (#16369), and a server asks for sampling or elicitation by ending the tool call with an `InputRequiredResult` ([docs/mcp/client.md](../docs/mcp/client.md)).
- **MCP tool results.** `structuredContent` is a JSON object; a server should also send it as serialized JSON in a text block; a client should validate it against `outputSchema`; a tool execution error is a result with `isError: true` and a protocol error is a JSON-RPC error (<https://modelcontextprotocol.io/specification/2025-11-25/server/tools>).
- **MCP tool names.** The spec says names SHOULD be 1 to 128 characters from `A-Z a-z 0-9 _ - .` (same page). OpenAI function names allow `a-z A-Z 0-9 _ -` up to 64 characters (`openai/types/shared_params/function_definition.py`). No adapter rewrites a tool definition's name; Bedrock sanitizes only the tool-call names it replays from history (`BedrockConverseModel._map_tool_call`, `_utils.sanitize_tool_name`, #4713). When OpenAI Chat/Responses, Anthropic or Bedrock Converse over HTTP rejects a tool definition's name with a 400, `_model_errors.invalid_tool_name_hint` names the offending tools in `ModelHTTPError.hint`, with their user-chosen `toolset_id` and the rename remedy (#17155). The hint set is every definition in the request, unfiltered — it may name a withheld or `tool_choice`-filtered tool, on a request that already failed — and `OpenAIChatModel` subclasses share the Chat create site, so they get the hint too when their 400 uses OpenAI's field path. Each recognized wording is pinned by a recorded 400; an unrecognized one keeps the plain error.
- **Tasks.** FastMCP 3 runs a client-requested task with `call_tool(task=True)` (SEP-1686). FastMCP 4 uses the `fastmcp-tasks` extension (SEP-2663), which the `mcp-tasks` extra installs (#6738).
- **Skills.** The Skills extension (`io.modelcontextprotocol/skills`, SEP-2640) needs protocol revision `2026-07-28`; its client side (`fastmcp.skills.SkillsClientExtension`, `Client.list_skills`, `Client.get_skill`) is in FastMCP 4.1.2 and later, and FastMCP 3 has none. The `mcp-skills` extra installs it with PyYAML.
- **Provider-run MCP.** `MCPServerTool` maps to the OpenAI Responses `mcp` tool with `require_approval='never'` (#3101), to Anthropic's `mcp_servers` with the `mcp-client-2025-04-04` beta, to xAI and to Google Interactions. Anthropic's mapping takes no `headers` and no `description` (#17153).

## Invariants and decided rules

Each rule names its source. A PR that changes one changes documented behavior.

### Tool definitions and names

- Tool names are unique across an agent's toolsets. `CombinedToolset` raises `UserError` on a conflict and names the fix through `tool_name_conflict_hint`; nothing renames silently (`CombinedToolset._merge_tools`, #2024).
- A prepare function may change or drop tool definitions. It cannot add or rename tools (#2024), and the tool keeps its `capability_id` when the function builds a new `ToolDefinition` (#14374).
- Only an `id` chosen by the user is stamped on `ToolDefinition.toolset_id`. A derived id, such as an MCP server's hostname, stays out of tool definitions, durable step names and unmasked telemetry (#10791).
- An id in angle brackets (`'<agent>'`, `'<output>'`) names a role the framework fills. User toolsets do not return one (`AbstractToolset.id`).
- `ToolDefinition.tool_kind` must name a defined `ToolKind` whose argument and content shapes fit the tool. The check runs when a run collects its tools, so a stored definition still loads after the kind's module is gone (#9710).
- `ToolAnnotations` are facts the tool's author states. They are not part of the tool schema a model receives; a realtime session acts on `long_running=True` per provider (see [long-running tools](../docs/realtime/tools.md#long-running-tools)). An unset one never changes behavior, and an MCP server's annotations are that server's statements, mapped only to `read_only`, `destructive`, `idempotent` and `open_world` (#6344).
- `FunctionToolset`'s `strict`, `include_return_schema`, `durable`, `ui_visibility` and `max_retries` reach a `Tool` that leaves them unset; its `sequential`, `requires_approval` and `defer_loading` reach every tool when `True`; its `metadata` merges under the tool's (`FunctionToolset.add_tool`, #12378, #12572, #13214).
- A transformer refuses a schema node that is not an object or boolean with a `UserError` that names the path. The check runs when the transformer is built, not on `ToolDefinition`, so one bad MCP tool does not fail a whole `tools/list` (#8620).
- A tool with `unless_tool_kind` is left out only in favor of a tool that stays, counting tools hidden by deferred loading, so a reveal never changes the answer mid-run (#10673).

### Validation, retries and deferral

- `args_validator` receives the tool's positional arguments intact, including positional-only parameters and `*args` (#16231). See `test_args_validator_positional_only_tool` and `test_args_validator_var_positional_tool` in `tests/test_tools.py`.
- Exhausting tool retries raises `ToolRetriesExceeded`. Exhausting output retries raises `OutputRetriesExceeded` (#15863).
- Retries are counted per tool name, in `ToolManager`, against the tool's own `max_retries`. A step carries a failed tool's count forward and clears it when the tool succeeds (`ToolManager.for_run_step`).
- `ModelRetry` and argument `ValidationError` become a retried tool return and spend the budget. A `ValidationError` the tool body raises is currently handled the same way, which #16349 questions. `ToolFailed` becomes a failed tool return and spends none (#5585). Any other exception ends the run unless a capability's `on_tool_execute_error` recovers it.
- Each stage of a call gets its own copy of the arguments (#16654). Arguments re-validate to the same value across a durable boundary (#13434, #14767, #15809). A revealed `SecretBytes` does only where its parameter's schema fixes one `val_json_bytes` mode, which `dump_json_parameters` encodes it with; elsewhere its bytes go as they are (#15810, #17084). Hatchet leaves out the computed fields a model with `extra='forbid'` rejects, and only those, before it re-validates (`FunctionSchema.without_rejected_computed_fields`, #18429).
- A function tool's validators reset `force_download` on every `FileUrl` in the arguments, at any depth, because the model chose them (#18437); an output function's arguments get the same (#18704). Only a caller whose files are its own passes `function_schema(resets_file_url_force_download=False)`, as durable capability operations do.
- Function tool calls in one batch have unique `tool_call_id`s; a duplicate raises `UnexpectedModelBehavior` before any call runs (#8782).
- `prepare_tools` governs every tool the availability gate admits, and tools are re-resolved when capability availability moves mid-step (#8071).
- `max_tool_concurrency` is enforced in `ToolManager`, with a fresh limiter per run unless the caller shares one (#7007).
- `tool_calls_limit` counts deferred calls approved inline (#16107). When runs share a `RunUsage`, the limit counts calls still in flight as well as completed calls (#17852). A definition gate tool call counts as two in its batch's check, because it also runs the call it names, so a batch that can't fit both runs none of its calls (`_ToolCallProcessor._limit_weight`, #18974).
- A call may be deferred only after its arguments validate: from `args_validator`, `after_tool_validate`, `wrap_tool_validate` after its handler returned, `before_tool_execute` or the tool body. Earlier (`before_tool_validate`, `on_tool_validate_error`) is a `UserError` (#6897, #6951).
- `requires_approval=True` and external tools defer declaratively through `ToolDefinition.defer`. Two places apply that gate: the graph, before it executes a step's calls (`_ToolCallProcessor._collect_deferred_calls`), and `ToolManager.handle_call()` (#6324). `validate_tool_call()` then `execute_tool_call()`, and `toolset.call_tool()`, do not check it: they run a `requires_approval=True` tool unapproved and raise for an external tool, deferring neither, so a nested dispatcher dispatches through `handle_call()`.
- `ApprovalRequired` for an external tool is a `UserError`: the run cannot approve a call it does not execute (#12958).
- Approvals, questions and external results share one deferred pipeline (#12757), and the approver is shown the validated arguments in `DeferredToolRequests.validated_args` (#13693).
- A tool with `defer_loading=True` is callable only after the model was shown it. The first refusal per tool per run is free; later ones spend the tool's retries (#7271).
- A function tool the model was given that leaves the run is recorded in `ToolAvailabilityDeltaPart.tools_removed`, every model is told in a note, and a call to it is refused without running, the first refusal free like other availability refusals (#16804). The record lives in history, so a restart records the same removals once. A reveal in a message `sanitize_messages` marked as the client's does not lift a withdrawal (`removed_tool_names`). Unloading a deferred capability records its tools the same way, and a reload reveals them again (#16593). Under Code Mode, IPython Code Mode or Tool Bridge no removal is recorded.
- Callers that pass `wrap_validation_errors=False` (nested dispatch, such as code mode) get raw exceptions and leave retry state untouched (`ToolManager.validate_tool_call`).

### Toolset contract

- A deferred capability enters its toolsets when it loads: an unused one starts none, and a failed connection is a load failure (#15792, `tests/test_deferred_capability_toolsets.py`).
- `for_run()` is called once per run before `__aenter__`; `for_run_step()` at each step. A toolset that returns a new instance from `for_run_step()` owns the lifecycle of what it replaced (`AbstractToolset.for_run_step`, #13326).
- A wrapper that changes names pushes a name layer with `with_tool_name_layer()` so the inner tool's `prepare` reads its own retry count (#10219).
- Instructions a wrapper passes on keep the id of the toolset that wrote them (#10909).
- `get_tool_for_tool_def()` must return the same tool `get_tools()` would, without side effects a second listing would not have. Durable engines call it inside a durable unit (#8455).
- A capability lowered with `with_authority()` has its toolset wrapped in a `DefinitionAuthorityToolset` (`lower_definitions`), so its tools are offered through a gate tool. A capability without an `id` names its gate after its toolset's `id`, else its class name, because the key it is registered under differs every run (#18471).
- `lower_definitions` also tells each leaf of a toolset below `'operator'` its authority through `AbstractToolset._note_lowered_owner()`, and `MCPToolset` keeps the lowest (#18914). A toolset that builds its leaves later must pass the authority on: `DynamicToolset` keeps it, copies it into its `for_run` and `visit_and_replace` copies, and tells each toolset its factory builds (#19236).
- A deferred capability's wrapper toolset always applies, but a tool it adds is not listed until the capability loads. A wrapper that only moves the agent's tools behind tools of its own (Code Mode, IPython Code Mode, Tool Bridge) is skipped until then (`DeferredWrapperToolset`, #18531).
- A capability's wrapper toolset runs `for_run`, `for_run_step`, `get_tools` and its instructions under a context attributed to the capability; the toolset it wraps gets an unattributed one (`capability_wrapper_toolset`, #18455).

### MCP client

- Tool errors follow `tool_error_behavior`: `'retry'` (default) raises `ModelRetry`, `'failed'` raises `ToolFailed`, `'error'` propagates (#5325). A protocol-level `McpError` is retried even under `'failed'`, alone or in an `ExceptionGroup` (#6787). A group that holds anything else is re-raised unchanged, so a cancellation is never swallowed (#6004).
- Structured content is preferred over content blocks when every assistant-visible block is text, or none is left after audience filtering; a single-key `{'result': ...}` object is unwrapped (#2854, #16525).
- Content blocks are split by `annotations.audience`: blocks with no audience or with `'assistant'` form the return value, blocks for `'user'` only are kept for the application, and blocks with an empty audience are dropped from both. Application `_meta` and user-only blocks ride on `ToolReturn.metadata['mcp_result']`, a private wire record read through `get_mcp_tool_result_metadata()`. The record is stored as one JSON string: a server controls how deep `_meta` nests, pydantic-core's serialization depth limit depends on the platform, and a string keeps that nesting out of every serializer and parser message history goes through. Never store server-controlled values there as nested containers. A result with neither keeps its bare return shape (#16525).
- Arguments to an MCP tool are checked only to be an object (`TOOL_SCHEMA_VALIDATOR`). The server validates them.
- Entering is reference counted, and exit is shielded so it closes the session inside a cancelled scope (#15651). The session opens on the first enter, or on the first request when `tools=` is given (#15520). On FastMCP 4 the client is entered and exited by one holder task, so a session whose opener and closer are different long-lived tasks still closes (#19104, #19255). A close that is interrupted still clears the session state, so the next enter reconnects (#18384).
- An HTTP status error raised while connecting carries only the status and the URL's origin, and its request is rebuilt with only the method and origin, so the path, query and credentials do not reach logs or UI clients (`_status_error_at_origin`, #18435, #18758).
- The tool list is cached while the toolset is entered and dropped by `notifications/tools/list_changed`; a listing in flight when the notification arrives is not cached (#14563, #16415). A pre-built `Client` gets no invalidation handler.
- Handlers that FastMCP keeps alive hold the toolset weakly, and a kept-alive stdio session connects without the ambient `RunContext` or `user_id`, so a dropped toolset stops its server (#14666, #14889).
- `auth` or `headers` given as a function makes the toolset a template: each run connects through its own copy, and the template never connects (#10846).
- `MCPToolset` leaves server instructions off by default, because the model reads them with the application's (`'operator'`) authority. With an `id` they use `on_change='append'` (#4123, #10791). The `MCP` capability includes them by default, at the capability's authority, which `with_authority()` lowers (#14457). Below `'operator'`, the server's tool definitions carry the capability's authority as `ToolDefinition.description_authority`, so the definition gate offers them through one gate tool whose definition is framework text, and states their catalog in the capability's lowered instructions instead (#14985, #16536).
- MCP sampling requests and their reported usage count against the serving run's limits (#15227). Before sampling, a request is reserved against `request_limit`, counting requests in flight in the run and in other runs sharing its `RunUsage`, and the token limits are checked (#18372); the token, cost and per-request input limits are checked after recording usage. See `test_in_process_sampling_counts_in_the_run_usage_and_limits` and `test_concurrent_sampling_stops_at_the_request_limit` in `tests/test_mcp.py`.
- A sampling request's `systemPrompt` is the server's text. When a capability below `'operator'` connects the server, a request served in a run sends it to the sampling model as framed data at that capability's authority, found in the run's toolsets for each request, the lowest authority winning when capabilities share the toolset (`_sampling_owner`, #18897). Outside a run, or in a durable unit whose `tool_manager` is `None` (a Temporal activity), there is nothing to look in, so such a request with a system prompt is refused with a `UserError`; one without a system prompt is served (`_sampling_request`, #18914, #19236). A request with a system prompt served in a run whose toolsets don't hold the `MCPToolset`, such as another agent's run whose tool calls it directly, is refused the same way: no capability in that run connects the server, so `_sampling_owner` finds none to hold the prompt to (#19293, #19330).
- `MCPSamplingModel` raises `ModelFeatureUnsupportedError` when asked to use tools, rather than dropping them (#15494).
- Sampling on a kept-alive stdio session runs in the run that is making requests when there is exactly one (#15398).
- A tool whose `_meta.ui.visibility` omits `'model'` is not listed to the model; `call_tool_for_app()` refuses a tool that omits `'app'` (#9862, #10190). The MCP Apps record rides on `ToolReturnPart.metadata['mcp_app']` with no opt-in flag (#10179).
- `MCP(include_skills=True)` is off by default. `MCP.for_run` resolves the run's toolset copy once, gives it to the server's tools, and lists the skills through it (`skill_capabilities` in `_mcp_skills.py`): one deferred capability per skill, id `<server id>/<skill>`, plus a `read_mcp_skill_file` tool, all reading over the session the run holds for its tools. `SKILL.md` is read in `on_activate` and becomes the skill's instructions, at the `MCP` capability's authority; a failed read becomes the instructions' text rather than an error. Other files are read only from a loaded skill (`ctx.loaded_capability_ids`) and only when the run's listing names them with a matching size and SHA-256 digest; `"dynamic"` skills are offered only with `include_skills={'allow_dynamic': True}`, and their files are read from the skill's folder by path, unchecked except for the `SKILL.md` frontmatter. A skill's id is its URI's path as written, with `:` as `%3A`, so every skill the spec allows gets one. The client declares the extension through `SkillsMCPToolset._client_extensions`, so only a toolset the capability builds can list skills. Durable execution is refused.
- `load_mcp_toolsets()` ignores unknown config keys and never honours them (#1374).
- Removed v1 names (`MCPServerStdio`, `MCPServerSSE`, `MCPServerStreamableHTTP`, `MCPServerHTTP`, `load_mcp_servers`) raise with a pointer to the replacement (#12035).

### Native tools

- A model that cannot apply one of a tool's `restricting_settings` treats the tool as unsupported: the local fallback runs, or an `optional` tool is left out, or the request raises (#10451).
- Provider-only options live in `provider_settings`, keyed by model class (#7633). A setting that restricts the tool stays top level.
- A native tool is a hard requirement unless `optional=True` (#5143).
- Usage of a fallback subagent counts toward the run's usage and `UsageLimits` (#14154).

### JSON schema

- `$ref` inlining is bounded by `MAX_INLINED_SCHEMA_VALUES` and raises `InlinedSchemaTooLargeError` (#12377).
- A local JSON-pointer `$ref` token is matched as written first, and percent-decoded only when no name matches it, so a name that spells `%XX` literally keeps resolving. `resolve_json_pointer(..., as_written=True)` checks a `$ref` a provider will match by its spelling (`definition_key`, #13009).
- Never respell a `$ref` that goes out. When inlining keeps one that only matches percent-decoded, copy the definition under the `$ref`'s spelling: a new name for the `$ref` can decode to a different definition (#18375).
- `InlineDefsJsonSchemaTransformer` and its subclasses drop each `discriminator.mapping` entry that would no longer name the definition it named in the input, and keep `propertyName`, which `TestModel` reads (#20448). Other inlining transformers leave `mapping` as written, as does `StructuredDict` when built: Fish Audio compares a stored tool schema with a new one, `mapping` included.
- `StructuredDict(validate=True)` matches schema `pattern`s with pydantic-core's linear-time regex engine, never Python's `re` (`_json_schema_validation.py`, #14456).

## Known failure classes

Bugs cluster in these classes, and some of those listed are still open. A PR in the area says which ones it could touch.

- **A schema the provider rejects, or a transformer that mishandles a keyword**, the largest class: `$ref` under a keyword the walk skipped (#10588, #10859, #13953, #14044), JSON-pointer refs and `definitions` (#9643), percent-encoded `$ref`s (#13009), boolean `$defs` (#10714), provider quirks (#10653, #10671, #10987), unbounded inlining (#12377).
- **Arguments that change between stages or across a durable boundary**: #12029, #13434, #14767, #15809, #15810, #16225.
- **Toolset state shared where it should not be**: `add_tool()` writes toolset defaults onto a shared `Tool` (#12617), a `CombinedToolset` entered twice loses its first exit stack (#15824), deferred capability toolsets entered every step (#15346), a factory's toolset never given `for_run()` / `for_run_step()` (#11266).
- **MCP lifecycle, cancellation and leaks**: exit in a cancelled scope (#8682), a dropped stdio toolset that keeps its server (#14651, #14829, #15162), `logging/setLevel` on a server without it (#16499), a response hook left on a user's `http_client` (#16366), a session never closed when different tasks open and close it (#19104), a close interrupted before it cleared the session state (#18384).
- **MCP list caching**: a `list_changed` lost mid-listing (#14553, #16407), no refresh on `2026-07-28` servers that use `subscriptions/listen` (#16369), cached lists a caller can mutate (#7477, #7505).
- **MCP sampling**: wrong run or limiter (#14908, #15389, #15087), usage not counted (#15224, #16010, #16038), `MCPSamplingModel` dropping tools or raising on typed text (#14774, #15668), concurrent requests passing `request_limit` together (#10142, #18372), a lowered server's system prompt sent in the application's voice (#18897, #18914, #19236, #19330).
- **Secrets in error text**: an MCP connect error that carried the server's full URL (#18435, #18758).
- **MCP result mapping**: `return_schema` keeps the `{'result': ...}` wrapper the value loses (#16400), MCP Apps input lost across a durable engine (#16623).
- **Native tool history round-trip and mapping**: #8582, #10182, #11762, #10284, #16951, #9736, #15148.
- **Deferred calls, approval and resume**: cut-off deferred calls (#14120), calls deferred while running (#14322, #14940), an approval-gated tool run after deny then approve (#15850), validated arguments missing on some paths (#13690, #13700).
- **Tool search**: non-Latin queries (#15835), unpaired replay (#13489), a native hit that defers a tool on the next run (#16780).
- **A permission filter that does not run**: a tool resolved while its capability was inactive (#7305).
- **Docs that disagree with an adapter**: a `docs/native-tools.md` row that claims more than the adapter applies (#6156, #17153).

## Guardrail tests

- Every schema transformer is walked, and the keywords the walk enters are pinned: `tests/test_json_schema_conformance.py::test_transformer_modules_lists_every_defining_module`, `::test_walked_keywords_are_the_keywords_the_walk_enters`, with the JSON Schema Test Suite under `tests/json_schema_test_suite/`.
- Each `provider_settings` option of the tools listed in its `settings_types` reaches its adapter's request: `tests/models/test_native_tool_settings_support.py::TestProviderSettings::test_every_declared_option_is_covered`. A new tool's settings type must be added there.
- Supported native tools and the transformer per route: `tests/profiles/test_resolution_matrix.py`.
- MCP SDK generations: `tests/test_mcp.py::test_compat_readers_name_real_sdk_v2_fields`, `::test_is_mcp_sdk_v2_reads_the_installed_distribution_version`, and the `test-fastmcp-3` job in `.github/workflows/ci.yml`, which reruns the MCP modules on FastMCP 3.
- MCP lifecycle: `tests/test_mcp.py` `test_exit_in_cancelled_scope_closes_session`, `test_run_cancelled_by_scope_closes_session`, `test_tools_list_changed_during_list_tools_is_not_lost`, `test_auth_function_gives_each_concurrent_run_its_own_session`, `test_session_closes_after_overlapping_runs_of_long_lived_tasks`, `test_lazy_reconnect_after_interrupted_close`, and the `test_kept_alive_stdio_sampling_*` tests.
- MCP sampling authority: `tests/test_mcp.py` `test_a_lowered_capabilitys_server_system_prompt_is_framed_data`, `test_a_lowered_capabilitys_server_is_refused_sampling_outside_a_run`, `test_a_toolset_a_lowered_capability_builds_in_the_run_is_refused_sampling_outside_a_run`, `test_a_lowered_capabilitys_server_is_refused_sampling_in_another_agents_run`, and the durable cases in `tests/durable_exec/test_durable_mcp_sampling.py`.
- Tool removals: `tests/test_tool_removal.py`, including `test_withdrawn_tool_is_recorded_announced_and_refused`.
- MCP errors: `tests/test_mcp.py` `test_call_tool_converts_bare_mcp_error_to_model_retry`, `test_call_tool_unwraps_real_exception_group_to_model_retry`, `test_tool_failed_preserves_structured_error_content`.
- Retry counts through wrappers: `tests/test_wrapped_tool_retries.py`. Availability and superseded tools: `tests/test_tool_availability.py`, `tests/test_unless_tool_kind.py`.
- A new public dataclass, a toolset included, has at most one positional parameter (existing wrappers are grandfathered in `_KW_ONLY_ALLOWLIST`): `tests/test_public_interface_contracts.py::test_new_public_dataclasses_are_keyword_only`.
- Definitions durable engines depend on: `scripts/durable_exec_contract.json`, checked by `tests/durable_exec/test_durable_exec_contract_manifest.py`.
- URL guard: `tests/test_ssrf.py`, including `test_matches_iana_special_purpose_registries`.

No test checks that a wrapper forwards every `AbstractToolset` method or that `docs/native-tools.md` matches the adapters. Review covers those. Whether a tool name fits a provider's limits is checked only after the provider rejects it: `tests/models/test_error_categories.py` pins the hint's wording cases, and each provider test file records one real 400 (#17155).

## This check

A reviewer of a PR that touches the area verifies:

1. **Every toolset method.** A change to one of `get_tools`, `call_tool`, `get_instructions`, `get_tool_for_tool_def`, `for_run`, `for_run_step`, `__aenter__` / `__aexit__`, `apply` or `visit_and_replace` on a toolset says what the others do. A new wrapper that renames tools reverses the name in `call_tool` and pushes a name layer.
2. **Entered state.** New state on a toolset is safe when two runs share the instance and when the toolset is entered twice. State that must differ per run comes from `for_run()`.
3. **Both call paths.** A change to validation, deferral or retries behaves the same through the graph (`_tool_execution.py`) and through `ToolManager.handle_call()`, and is tested with `wrap_validation_errors=False` when a nested dispatcher can reach it.
4. **Retry accounting.** The PR says which failures spend the tool's budget. `ToolFailed`, deferrals and the first availability refusal spend none.
5. **Tool list stability.** A change that adds, removes or alters a tool mid-run records it in history or says why a re-render is acceptable. State the model was shown does not live only on a toolset instance or in a `ContextVar`. See "Message history invariant: restart from any point" in [pydantic_ai/AGENTS.md](../pydantic_ai_slim/pydantic_ai/AGENTS.md).
6. **Both MCP SDK generations.** MCP model fields are read through `_mcp_compat` or built from wire aliases, never by one spelling. A branch on `MCP_SDK_V2` or on `initialize_result is None` has a test for each side.
7. **MCP lifecycle.** A change to connecting, caching or handlers is tested for exit inside a cancelled scope, for a toolset dropped without exit on stdio, and for a notification that arrives during the request it invalidates.
8. **Untrusted server input.** Text an MCP server or a fetched page controls (instructions, tool descriptions, annotations, results, resource links) is not fetched and not used to grant approval unless the user opted in, and is not promoted to instructions except where it already is: `MCPToolset(include_instructions=True)`, and the `MCP` capability and the harness capabilities whose `include_instructions` forwards the server's instructions, which include them by default at the capability's authority; an MCP server's sampling `systemPrompt`, which reaches the sampling model as a system prompt only when the connecting capability is at `'operator'` (#18897, #18914); and the definition gate's catalog of tool definitions written below `'operator'`, such as a lowered `MCP` capability's, whose tool descriptions and input schemas go out as framed data in the lowered instructions (#14985, #16536). A PR adds no new path.
9. **External facts.** A claim about the MCP spec, FastMCP or a provider's tool API cites the SDK type, the spec page or a cassette. A new MCP feature says which protocol revisions and which FastMCP majors have it.
10. **Native tool contract.** A new or changed native tool follows [native_tools/AGENTS.md](../pydantic_ai_slim/pydantic_ai/native_tools/AGENTS.md): support documented in three places, restricting settings listed, names that round-trip.
11. **Schema changes.** A change to `_function_schema.py` or `_json_schema.py` shows the schema before and after for one tool, and names the provider transformers that consume the changed node.
12. **Docs.** User-visible changes update `docs/tools.md`, `docs/tools-advanced.md`, `docs/toolsets.md`, `docs/deferred-tools.md`, `docs/native-tools.md`, `docs/common-tools.md` or `docs/mcp/`, and this file when a rule above moves.
13. **Related work.** A PR that adds or changes public API names the open PRs, issues and features that touch the same concept, found by searching its API words, or says none were found and where it searched. Flag a proposal that adds a second way to do what a wrapper toolset, a capability or a `ToolDefinition` field already does.

## Needs a human

- New public surface: a `ToolDefinition` or `ToolAnnotations` field, an `AbstractToolset` method, a toolset class, an `MCPToolset` argument, a native tool class or a common tool.
- A change to a default: `max_retries`, `tool_error_behavior`, `cache_tools`, `include_instructions`, `init_timeout`, `read_timeout`, `prefer_tasks`, structured content preference.
- A change to the FastMCP or `mcp` version bounds, or dropping an SDK generation.
- Support for a new MCP protocol revision, transport, or server-to-client request (sampling with tools, elicitation modes, roots).
- Anything that trusts server-controlled data: instructions on by default, approval decided from `annotations`, following resource links, validating or coercing results by `outputSchema`.
- The authority of tool-definition text. #15983 records the decided direction: it takes its author's authority, so tools defined in code stay native whatever their capability's authority, and definitions that arrive as data from an author below `'operator'` go through a bridge (#14985, #16536). Do not build on today's behavior.
- A new native tool with no cross-provider story, or a new entry in `NATIVE_TOOLS_REQUIRING_CONFIG`.
- Sanitizing or rewriting tool names, which changes the names recorded in history.
- A new place where a tool call can be approved, denied or deferred.

## Canary rule

Every `WrapperToolset` subclass listed in `toolsets/__init__.py`'s `__all__` has a docstring that ends with a `See [toolset docs](../toolsets.md...) for more information.` line. A PR that adds a public wrapper without that line breaks this rule; a reviewer who read this file flags it.
