<!-- braindump: rules extracted from PR review patterns -->

# pydantic_ai_slim/pydantic_ai/ Guidelines

For non-trivial changes to this package, also read [Pydantic AI Slim Architecture](../../agent_docs/pydantic-ai-slim.md). For changes to the run loop, run results or output processing (`_agent_graph.py`, `_tool_execution.py`, `run.py`, `result.py`, `_run_context.py`, `_output.py`, `output.py`, and the others in that guide's scope), also read [Agent Loop, Run and Output](../../agent_docs/agent-loop.md). For anything that adds to, edits, or renders message history, instructions or tools, also read [Message History & Prompt Caching](../../agent_docs/message-history-and-caching.md). For changes to `Conversation`, `ConversationStore` or how a run's history is appended to or replaced (`conversation.py`, `conversation_store.py`, `_run_conversation.py`, `_conversation_marks.py`, `_appended_messages.py`), also read [Conversation Storage](../../agent_docs/conversation-storage.md). For changes to tools, toolsets, MCP or native tools, also read [Tools, Toolsets and MCP](../../agent_docs/tools-and-mcp.md). For changes to the AG-UI and Vercel AI adapters or the web chat UI (`ui/`), also read [UI Adapters](ui/AGENTS.md). For changes to what a run exports to OpenTelemetry (`_instrumentation.py`, `_telemetry.py`, `capabilities/instrumentation.py`, `models/instrumented.py`, and the others in that guide's scope), also read [Instrumentation](../../agent_docs/instrumentation.md).

## API Design

<!-- rule:587 -->
- Add capability flags to model profile classes instead of inline `isinstance()` checks — prevents scattered feature detection logic — Centralizing feature support as boolean flags (e.g., `bedrock_supports_prompt_caching`) in profile classes makes capability detection maintainable and prevents duplicating provider/model type checks across usage sites.
<!-- rule:716 -->
- Configure provider-specific API features in `Provider.model_profile()`, not in model profile functions — model profiles should contain only intrinsic model characteristics — Keeps provider-agnostic model traits separate from provider-specific API behaviors, enabling models to work consistently across different providers
<!-- rule:264 -->
- Store provider-specific metadata in structured `provider_details` or `provider_metadata` fields, not in `id`, `content`, or `args` — Prevents semantic field overloading and enables consistent provider behavior interpretation while keeping main fields normalized across providers
<!-- rule:17 -->
- In `_otel_*.py` modules, implement only spec-defined features — no custom additions from internal concepts or other standards — Prevents spec drift and ensures compatibility with external tooling that expects standard-compliant telemetry data
<!-- rule:266 -->
- Store provider metadata (`provider_details`, `provider_name`, `id`, `signature`) in dedicated `provider_metadata` fields, not encoded in string fields — Prevents data loss during JSON serialization/deserialization cycles across storage, UI exchange, and provider round-trips — structured metadata survives where encoded strings lose type information
<!-- rule:987 -->
- Extend `WrapperToolset` for cross-cutting toolset behavior — don't modify base classes or individual toolset implementations — Composable wrappers (like `ApprovalRequiredToolset`, `DeferredLoadingToolset`) apply features to any toolset without coupling or duplication

## Type System

<!-- rule:185 -->
- End exhaustive `if`/`elif` chains with `else: assert_never(value)` for typed unions — Catches unhandled union variants at type-check time when unions are extended, preventing runtime errors from missing cases
<!-- rule:60 -->
- Avoid `Any` type annotations — use `Union`, `Protocol`, `TypeVar`, or schema-derived types for precision — Precise types catch bugs at type-check time and improve IDE autocomplete; when `Any` is unavoidable due to external constraints, document expected structure in docstrings
<!-- rule:238 -->
- Use `TypedDict` or dataclass instead of `dict[str, Any]` when structure is known — Enables static type checking, eliminates `cast()` calls, provides runtime validation, and self-documents expected structure

## Code Style

<!-- rule:552 -->
- Consolidate methods with duplicated logic using helpers, delegation, or type overloads — Reduces maintenance burden and prevents bugs from divergent implementations of the same control flow
<!-- rule:41 -->
- Order required fields before optional fields in dataclasses — Python requires non-default args before defaults — This prevents syntax errors since Python's dataclass implementation enforces that fields without defaults must precede fields with defaults

## General

<!-- rule:40 -->
- Use keyword-only params (place `*` after first 1-2 positional args) for optional/config parameters — Prevents breakage when adding parameters and eliminates positional argument confusion in functions with multiple optional parameters
<!-- rule:71 -->
- Prefix provider-specific fields with `{provider}_` in `ModelSettings` subclasses and profiles — prevents confusion about which provider supports which parameters — Clear provider namespacing prevents users from assuming a field works across providers when it's actually provider-specific, reducing API misuse
<!-- rule:894 -->
- Consolidate `try`/`except` blocks catching the same exception into one block — reduces duplication and simplifies control flow — When multiple operations throw the same exception type with similar handling logic, merging the try blocks prevents code duplication and makes error handling easier to maintain and update consistently.


<!-- /braindump -->

## Framing tags

- Render every framework tag that goes into prompt text (`<system>`, `<pyai:tool_result>`, `<pyai:context>`, …) with `_framing.frame()` (or `frame_tags()` around a body that isn't a string), never a hand-built string. The body goes in as written, with no marker attribute. Text from a user, tool or file that resembles a frame gets a note from `prepare_messages`, never an escape. See "One voice tag" in `agent_docs/message-history-and-caching.md`. `tests/test_framing.py` fails on hand-built tag literals and non-snake_case tag names.
- A new core data frame is a private `_framing.framework_tag(name)` constant (rendered as `<pyai:name>`) added to `_framing.DATA_FRAME_TAGS`, so copies of it get lookalike notes. Don't add values to `DataTag`: it stays the public set `wrap()` accepts for extensions, and core itself writes only `'assistant_thinking'` of it. `'system'` is the only voice tag. Code outside core, Pydantic AI Harness included, uses the public `pydantic_ai.framing` module instead: it registers each of its tags once at module level with `register_tag()` and renders them with `wrap()`, which escapes the body, and runs a second model over a transcript inside `second_model_prompt()`. Keep `pydantic_ai.framing` to `wrap`, `open_tag`, `close_tag`, `neutralize_tags`, `register_tag`, `second_model_prompt`, `DataTag`, `RegisteredTag`, `render_history_as_data` and `HISTORY_AS_DATA_NOTE`; its rendering functions take data tags only and refuse `'system'`, which only core renders, through the private `_framing` functions. The tag constants stay private.

## Recording a model's settings on its span

Every model kind (chat, embedding, image generation, realtime, transcription) follows one rule for recording its settings on a span. Embedding, image generation and transcription spans follow it today. Realtime doesn't apply `UNRECORDED_SETTINGS` yet (#16776). Chat spans record no settings dict at all:

- Always record a small fixed set of standard settings as their OpenTelemetry attributes, such as `gen_ai.request.max_tokens` (`MODEL_SETTING_ATTRIBUTES` in `_instrumentation.py`). Each one must be a number or a flag, never text.
- Always record the operational settings through `_instrumentation.operational_setting_attributes()`: those that carry no content and have no `gen_ai.request.*` attribute in the OpenTelemetry GenAI conventions, such as `timeout`, `languages` or `diarize`. They go in our own `pydantic_ai.request.*` namespace, as the OpenTelemetry naming guidance asks of custom attributes. Add a new one to the shared `OPERATIONAL_SETTING_ATTRIBUTES`, never to one model or profile. Its value must be a number, a flag, one of the fixed strings `_ALLOWED_TEXT_VALUES` lists for it (such as a timestamp granularity, `'word'` or `'segment'`) or, for a setting in `_LANGUAGE_CODE_SETTINGS`, a BCP-47 language tag or a list of them: any other string could be free text, so it's dropped (the tag's shape is a filter, not a proof).
- Record a settings dict only through `_instrumentation.recorded_settings()`, which returns it only with `include_content=True` and without the `UNRECORDED_SETTINGS`. A provider's setting can carry a prompt or other content, and a settings dict has no schema that tells those keys apart. Chat model spans record no settings dict, only the standard attributes above. A kind may gate the dict further (image generation also needs `include_model_request_parameters`), but never record more.
- Never record the `UNRECORDED_SETTINGS` (`extra_headers`, `extra_body`, `extra_query`, `google_image_config`), even with `include_content`. Add a setting that can hold a secret, like a webhook URL or its auth header, or that passes a raw dict through to the provider's request or client config, to that set instead of handling it in one model kind. The set matches top-level keys only, so it can't reach a secret nested inside another setting.
- Don't add a per-model or per-profile list of settings to record or to hide: one shared rule keeps the privacy decision in one place, and an override can only widen what is recorded.

## Message history invariant: restart from any point

- **Restarting from any point in a message history must reproduce the model's world model faithfully**. Cut the history at any message boundary: after a request, after a response, after a tool call that is still pending or deferred, after a compaction, after a rewind or fork. A new run from that prefix must show the model the same world: the same instructions, tools, conversation state, trust levels and pending work it had at that point.
- **The world model is the history plus the conversation's state** (`Conversation`, `ConversationStore`; see [Conversation Storage](../../agent_docs/conversation-storage.md)). Anything the model has been told, and anything that must outlive a run, belongs there. It never lives only in memory that the original process had. Examples that break on restart: an authority level lowered mid-run but not recorded, a tool list that changed without a recorded delta, or state the model was shown that a capability keeps only on its instance or in a `ContextVar`.
- **Run-scoped state is not part of it**. A restart is a new run. Caches and values that can be recomputed may reset, as long as what the model is shown comes out the same.
- **Test it.** A change that adds to, edits or renders history, or that records state the model sees, needs a test that restarts from each relevant point and checks that the model is shown the same instructions, tools, state and pending work as in the original run at that point: `assert_restart_reproduces_every_request` in `tests/restart_replay.py` does this for what a restart rebuilds from `message_history` (see the [tests guide](../../tests/AGENTS.md#restarting-from-any-point)). [Message History & Prompt Caching](../../agent_docs/message-history-and-caching.md) has the rules that keep this true: history is append-only, request-scoped is not request-only, and canonicalize on send.
