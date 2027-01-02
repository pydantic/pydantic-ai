# Message History: What It Is and How It's Built

> How the message history is shaped, how a request is made from it, and where voice, authority and caching come in. The rules are in [Message History & Prompt Caching](../message-history-and-caching.md); this page is the map they apply to.

**When to read**: Before changing `messages.py`, `_framing.py`, `framing.py`, `_canonical_system.py`, `_parts_manager.py`, `_instructions.py`, `_system_prompt.py`, `_capability_parts.py`, `_compaction_*.py`, `_cache_health.py`, `Model.prepare_messages`, or the Harness `compaction/`, `warn_on_cache_busts/` or `tool_output_limits/` packages, or when reviewing a PR that does.

## What the area is for

The message history is three things at once, and every change in this area has to keep all three:

1. **The model's picture of the world.** What happened, in order, and who said each thing. A model treats operator text, user text and tool output differently, so getting the author wrong changes behavior and can hand a lower-trust author operator rights.
2. **The provider's prompt-cache key.** Providers cache the prefix of a request they saw before. A request that doesn't repeat the previous one's cache-relevant blocks byte for byte pays for everything after the first change, silently, and on Anthropic models that bind thinking to its prefix it's a 400 error instead.
3. **The durable record of a conversation.** It's serialized with `ModelMessagesTypeAdapter`, stored, sent to UI clients and back, replayed by durable engines and continued by later runs, possibly on another provider.

## Scope and neighbors

- **In scope**: the part types and history shape (`messages.py`, including `repair_messages` and `sanitize_messages`); voice and authority (`_framing.py`, `framing.py`, `CapabilityPart` and its sources, `_capability_parts.py`); instructions and system prompts (`_instructions.py`, `_system_prompt.py`); the projection from history to request in `Model.prepare_messages`; prompt caching (`Caching`, `CachePoint`, `_cache_health.py`); compaction ([compaction.md](compaction.md)); capability state ([capability-state.md](capability-state.md)); streamed-response assembly (`_parts_manager.py`); and the Harness `compaction/`, `warn_on_cache_busts/` (with its deprecated alias `cache_stability/`) and `tool_output_limits/` packages.
- **Owned elsewhere, checked against this doc**: provider rendering in each adapter's `_map_messages` ([`models/AGENTS.md`](../../pydantic_ai_slim/pydantic_ai/models/AGENTS.md), [Provider Adapters](../provider-adapters.md)); UI adapters ([`ui/AGENTS.md`](../../pydantic_ai_slim/pydantic_ai/ui/AGENTS.md)); realtime ([`realtime/AGENTS.md`](../../pydantic_ai_slim/pydantic_ai/realtime/AGENTS.md)); conversation objects and stores; durable replay ([`durable_exec/AGENTS.md`](../../pydantic_ai_slim/pydantic_ai/durable_exec/AGENTS.md)).

## History shape

A history is a `list[ModelMessage]`, alternating `ModelRequest` (what we send) and `ModelResponse` (what the model returned). Each holds typed parts, discriminated by `part_kind`; serialization goes through `ModelMessagesTypeAdapter`, and every part must survive a dump and load unchanged.

Request parts, by who wrote them:

| Part | Author | Reaches the model as |
|---|---|---|
| `SystemPromptPart` | the operator's code or config | the system channel; mid-conversation, a system message or the `<system>` fallback. `scope='request'` limits it to one request; `dynamic_ref` and `context_id` tie it to the function that re-evaluates it |
| `InstructionPart` (not a part of the history; recorded in `ModelRequest.instructions`) and `InstructionBaselinePart` / `InstructionDeltaPart` | the operator, through `instructions=`, capabilities and toolsets | the instructions; an appended change as a `<pyai:context>` or `<pyai:context_diff>` element |
| `UserPromptPart` | the user, including files they attach | the user channel |
| `ToolReturnPart`, `NativeToolReturnPart` | a tool | the tool result channel; files a model can't take there ride a user turn in `<pyai:tool_result>` |
| `RetryFeedbackPart` (and the deprecated `RetryPromptPart`) | the framework, quoting the model's own output | fenced user text, except `'no_output'` feedback, which is the framework's own words in system voice |
| `CapabilityPart` subclasses (`DataCapabilityPart`, `InstructionCapabilityPart`) | whatever their `source` says | rendered by the framework by effective authority: system voice only at `'operator'`, otherwise framed data on the user channel |
| `ToolAvailabilityDeltaPart`, `CapabilityLoadDeltaPart`, `ModelSettingsDeltaPart` | the framework | records of a change: a tool or capability that became available, or a setting that changed. Rendered (or dropped) per adapter in `prepare_messages` |

Response parts are what the model produced: `TextPart`, `ThinkingPart`, `ToolCallPart`, `NativeToolCallPart` / `NativeToolReturnPart`, `FilePart`, `SpeechPart` and `CompactionPart`. Provider-signed or encrypted data on them (thinking signatures, encrypted reasoning, compaction items) is replayed only to a system that can verify it: see `_canonical_system.py` and `Model.accepts_server_state`.

Three helpers keep a history sendable, and none of them is allowed to move the cached prefix of a history that was already valid:

- `repair_messages` / `_clean_message_history` drop orphaned tool results, synthesize a return for each dangling call (`metadata={'pydantic_ai_synthesized_tool_return': True}`) and merge adjacent compatible messages. It runs before every request and is idempotent.
- `sanitize_messages` strips, with its default options, what an untrusted client must not supply: instruction records, every `CapabilityPart`, non-HTTP file URLs, `force_download`, `TextContent.metadata` on user prompts (only its reserved `__pydantic_ai__` key on tool return content), uploaded files and workspace refs, and it lowers system prompts to user-authority framed data. The UI adapters call it on what a client sends back, with two limits: under `manage_system_prompt='client'` the frontend's system prompts and request-level `instructions` are kept, and a `message_history` the application passes to a run is trusted and not sanitized, so sanitize it explicitly if it came from a client. Sanitizing does not make provider state safe: `ModelResponse.provider_response_id`, the `conversation_id` and `container_id` keys of `provider_details`, and `ModelResponse.state` are kept as sent, and the resume path and provider settings reach the state they name with the server's provider credentials. A client-sent ID is not proof that the client owns that state: see [Loading untrusted history](../../docs/message-history.md#loading-untrusted-history).
- `post_compaction_window` returns the part of the history after the latest compaction boundary, which every fold over the history (instructions, loaded capabilities, state) starts from.

## How a request is made from the history

In `_agent_graph.py`:

Before the step's request exists, `UserPromptNode` re-runs each dynamic system prompt (`_system_prompt.reevaluate_dynamic_system_prompts`): a rewrite-mode one replaces its part, an `on_change='append'` one appends a new statement when its value changed. In a run that starts by running tool calls left in the history, `CallToolsNode` re-runs them after those calls, as it builds the request with their results. Then, for each attempt at the request:

1. **Hooks.** `before_model_request` (and `wrap_model_request` around it) may enqueue parts into history with `ctx.enqueue`, or change what this one request sends by assigning `request_context.messages` (request-only; see the rules).
2. **Recorders** (`_record_instructions_and_settings`). The current instructions are resolved (`_instructions.resolve_sourced_instructions`) and compared with what the history says the model last received. `update_instruction_history` keeps the instruction prefix of the current *window* and appends an `InstructionDeltaPart` for each changed `on_change='append'` block; a rewrite-mode change or a compaction opens a new window with an `InstructionBaselinePart`. `update_loaded_instruction_history` and `update_lowered_instruction_history` do the same for a loaded deferred capability's instructions and for instructions below `'operator'` authority, which never enter the prefix. Model-setting changes are recorded as `ModelSettingsDeltaPart`s, tools that appear mid-run as `ToolAvailabilityDeltaPart`s.
3. **Pick the model** (`prepare_model_request`). These hooks may change the attempt's model, settings, tools or messages for this attempt only; this is where `ModelFallback` or a sticky redirect picks the model that serves it, so everything after runs for that model.
4. **Compact** (`_compact_attempt`), on the `CompactionView` of the attempt as the hooks left it, when a compaction was requested (`RunContext.request_compaction`, `Agent.compact_history`) or the model rejected the attempt for overflowing its context window, and a capability handles `compact_history`. The Harness strategies run earlier, in their own `before_model_request`. See [compaction.md](compaction.md).
5. **Prepare** (`_prepare_attempt`). The capabilities' model wrappers are applied, then `_clean_message_history` repairs the history, then `Model.prepare_messages` projects it into the shape every adapter maps: it folds instruction state, renders capability parts by effective authority, places or drops request-scoped prompts, wraps mid-conversation system prompts in `<system>` where the profile has no inline system role, adds lookalike notes and the announcement, breaks chat-template special tokens where the profile says to, orders tool results by their calls and remaps tool call ids to the profile's length. Its docstring is the full list.
6. **Map.** The adapter's `_map_messages` turns the prepared messages into the provider's request, with the cache points the `cache` setting asks for.

The history stores what happened, typed; everything the model reads is computed from it on every request by steps 5 and 6. That's why rendering must be a pure function of the stored parts: the same history must give the same bytes, whether it lived on the server, went through a UI client or was replayed by a durable engine.

## Voice and authority

- **Three authorities**: `'operator'`, `'user'` and `'none'` (`messages.Authority`). Every `CapabilityPart` carries a `source` (`OperatorSource`, `UserSource`, `ToolResultSource`, `ModelSource`, `WorkspaceSource`, `CapabilitySource`), and the part reaches the model with the lowest of its source's authority, its kind's and the enqueuing capability's ceiling (`_capability_parts.effective_authority`). Authority is only ever lowered on the way, never raised. A capability's `with_authority()` lowers its instructions too (#14457).
- **Voice follows authority**: only `'operator'` content is rendered in system voice. Below it, an instruction part is downgraded to the user turn or to framed data, and data parts are framed with a note naming the author (`_capability_parts.render_capability_part`).
- **Operator text is typed**: an `InstructionCapabilityPart`'s content is `LiteralString | OperatorText`, and `OperatorText.from_workspace` / `WorkspaceSource.from_workspace` are the only ways to build workspace-derived operator text, so authority comes from the workspace's `authority`, not the capability (#11836, #11837).
- **Frames**: `<system>` is the one voice tag. Data frames the framework writes carry the reserved `pyai:` prefix. Content is never escaped or rewritten (except chat-template control tokens on a profile with `may_tokenize_special_tokens_in_content`, which `prepare_messages` breaks in the outgoing copy, since a note can't stop the tokenizer): text that resembles a frame gets a note (`_framing.lookalike_frame_note`), and the model is told once what notes mean (`lookalike_note_announcement`, sent per the `framing_announcement` setting, #11813, #12661).
- **Per-model rendering** is profile-driven: `supports_inline_system_prompts`, `needs_sealed_system_blocks`, `supports_request_scoped_system_prompts`, `may_tokenize_special_tokens_in_content` and the adapter flags described in the rules. Each was chosen by a live probe and is a measured trade-off.
- **Identity is not authority**: who the user is (a `user_id`, a session) never raises what their text may do.

## Caching

- `Caching` (`capabilities/caching.py`) sets the unified `cache` setting (`CacheConfig`); each adapter translates it into its provider's cache points, placing one after the static instructions and one after the appending instruction blocks (#7560, #11351). Provider-specific settings win when both are set. `CachePoint` in user content is the manual marker.
- Prefix stability is a property of the whole pipeline above, not of `Caching`: deterministic instruction assembly (static, then append-mode, then rewrite-mode dynamic), append-only history, deterministic projection and canonical serialization (compact tool-call args, tool results in call order).
- `_cache_health.py` judges each response's cache read against the conversation's established prefix, per `conversation_id`, and classifies a collapse (retention expiry, compaction, model switch). Core `Instrumentation` reports it as span attributes and events (#6534); Harness `WarnOnCacheBusts` raises it as a warning. Each keeps its own marks.

## Harness capabilities in this area

- `compaction/`: the history-editing strategies (see [compaction.md](compaction.md)).
- `warn_on_cache_busts/`: `WarnOnCacheBusts`, `CacheBustWarning`, `CacheNotEnabledWarning`. `cache_stability/` is its deprecated import path.
- `tool_output_limits/`: `ToolOutputLimits` shapes a tool's return once, when it's produced (truncate, spill to a store, page), which is how a large result is kept out of history without rewriting it later. It never reduces `load_capability` or `search_tools` returns (#11446) and keeps `ToolReturn.tools` (#15462).

## Sources

The decisions behind this design are recorded in the PRs that made them: `CapabilityPart` #11935; lookalike notes instead of escaping #11813; lookalike notes, not escaping, for `register_tag` tags in a capability part's body #17191, #17212; `framing_announcement` #12661; `on_change='append'` #8188; request-scoped system prompts #9711; unified caching #7560; cache health #6534; `compact_history` #11454; `canonical_system` #11504; lowered instructions #14457; model-gated instructions on a switch #13764, #14438.
