"""C3, the role-site guard: every place the library builds a system or developer message is reviewed.

`scan_role_site_lines` parses the library's source and finds each place that creates model-visible text in the system or
developer voice. `ROLE_SITES` lists them with the reason each is safe. A new site fails
`test_role_sites_are_classified` until it is listed with a reason, which a reviewer checks. See "Voice and
authority" in `agent_docs/capability-conformance.md`.

These are unit tests: the scan reads the library's source, so no provider request and no VCR cassette is involved.
"""

from __future__ import annotations

import pytest

from .manifests import Exempt, assert_classified
from .role_sites import (
    ROLE_LITERAL,
    SYSTEM_CHANNEL,
    SYSTEM_FRAME,
    SYSTEM_PART,
    Site,
    scan_role_site_lines,
    scan_source,
    scan_source_lines,
)

CORE = 'pydantic_ai_slim/pydantic_ai/'
HARNESS = 'src/pydantic_ai_harness/pydantic_ai_harness/'

_MAPS_PREPARED = (
    "maps a `SystemPromptPart` that `prepare_messages` already rendered: a capability part below 'operator' arrives "
    'as framed user text (`render_capability_part`), never as a `SystemPromptPart`'
)
_LIFTS_PREPARED = _MAPS_PREPARED.replace('maps', 'lifts', 1)
"""`_MAPS_PREPARED` for a function that lifts the prepared `SystemPromptPart` out of the history."""
_SENDS_PREPARED = (
    "sends the system prompt lifted from the request, made of the agent's instructions and its `SystemPromptPart`s, "
    "which `prepare_messages` already rendered: a capability part below 'operator' arrives as framed user text "
    '(`render_capability_part`), never in it'
)
_UI_DUMP = (
    "dumps the application's own system parts as a message for the UI client; model-visible only if the client sends "
    "it back, and the adapter drops a client's system messages unless the operator chose `manage_system_prompt='client'`"
)
_UI_LOAD = (
    "loads a client's system message as a `SystemPromptPart`; the adapter strips these on the way to the model unless "
    "the operator chose `manage_system_prompt='client'`, the documented opt-in"
)

_REASONING_EVENT = (
    "the AG-UI reasoning-message start event, whose role is the constant `REASONING_MESSAGE_ROLE` (`'reasoning'`): "
    'a UI event, not a system or developer message'
)
ROLE_SITES: dict[Site, str] = {
    (CORE + '_system_voice.py', 'system_voice', SYSTEM_PART): (
        'the typed constructor core renderers build system-voice text with: its content is a string literal or '
        '`OperatorText` its caller vouched for, and each caller is listed here with its reason'
    ),
    # The operator's own prompts and what core renders from capability parts by authority.
    (CORE + '_system_prompt.py', 'resolve_system_prompts', SYSTEM_PART): (
        "the agent's own static prompts and `@agent.system_prompt` functions: operator-authored"
    ),
    (CORE + '_system_prompt.py', 'resolve_system_prompts#2', SYSTEM_PART): (
        'the dynamic `@agent.system_prompt` result, with the ref it re-evaluates by: operator-authored'
    ),
    (CORE + '_system_prompt.py', 'resolve_system_prompts#3', SYSTEM_PART): (
        'the result of a static `@agent.system_prompt` function, run once: operator-authored'
    ),
    (CORE + '_system_prompt.py', 'reevaluate_dynamic_system_prompts', SYSTEM_PART): (
        'a dynamic `@agent.system_prompt` function run again: operator-authored'
    ),
    (CORE + '_system_prompt.py', '_reevaluate_request_parts', SYSTEM_PART): (
        'a dynamic `@agent.system_prompt` function run again: operator-authored'
    ),
    (CORE + '_capability_parts.py', 'render_capability_part', SYSTEM_PART): (
        "the system part of an operator-authority capability part (`effective_authority(part) == 'operator'` is "
        "checked in this function); below it the content is framed user text, and the note is the framework's fixed "
        'wording about the frame (`_note`), naming the author by an id the operator configured'
    ),
    (CORE + '_capability_parts.py', '_framed', SYSTEM_PART): (
        "the note before a capability part rendered below 'operator', written by `_note` or, for a `StatePart`, "
        "`_state_note`: fixed framework sentences, the part class's own `note`, the state key and the author named "
        'from its source; it qualifies the content and never vouches for it, and the content itself stays in the '
        'framed user body'
    ),
    (CORE + '_capability_parts.py', '_render_state_part', SYSTEM_PART): (
        "a `StatePart` with `effective_authority(part) == 'operator'` (checked in this function), as a system "
        'message like an instruction change: the operator-authored value or change inside a `<pyai:context>` or '
        "`<pyai:context_diff>` element, and the framework's fixed supersession and withdrawal sentences; below it the "
        'statement is framed user text via `_framed`'
    ),
    (CORE + '_capability_parts.py', 'lowered_instruction_statement', SYSTEM_PART): (
        "the framework's fixed 'no longer applies' note naming the capability by its configured id; the lowered "
        "block's own text goes out as a capability part at its authority, framed user text"
    ),
    (CORE + 'models/__init__.py', '_project_instruction_state', SYSTEM_PART): (
        "restates a loaded capability's instruction block until the compaction that ends the load; a block below "
        "'operator' is handled before it, by `is_lowered_statement` and `_project_lowered_statement`"
    ),
    (CORE + 'models/__init__.py', '_project_instruction_state#2', SYSTEM_PART): (
        'restates an instruction change (an `InstructionDeltaPart`) in the current window; a change below '
        "'operator' is handled before it, by `is_lowered_statement`"
    ),
    (CORE + 'models/__init__.py', '_insert_instruction_restatement', SYSTEM_PART): (
        "restates the request's own instructions after a provider compaction item: the text is "
        '`model_request_parameters.instruction_parts`, the same prefix the request already sends, which holds only '
        "'operator' instructions, since a capability's instructions below 'operator' go into history as framed data"
    ),
    (CORE + 'models/__init__.py', '_tool_change_announcement', SYSTEM_PART): (
        "the framework's fixed announcement of removed tools: only names matching `[A-Za-z0-9_-]{1,64}` (#15747) are "
        'stated, so no toolset- or server-chosen text beyond an identifier reaches system voice'
    ),
    (CORE + 'models/__init__.py', '_tool_availability_announcement', SYSTEM_PART): (
        "the framework's fixed announcement for one tool-availability delta: only names matching "
        '`[A-Za-z0-9_-]{1,64}` (#15747) are stated, and any other revealed tool is counted, so no '
        'toolset- or server-chosen text beyond an identifier reaches system voice'
    ),
    (CORE + 'models/__init__.py', '_request_parts_without_load_deltas', SYSTEM_PART): (
        "the framework's fixed note for an unload from application code (`capability_unload_notes`): fixed wording "
        'and an id that must look like a capability id and be unchanged by `neutralize_tags`, never free text; '
        "`sanitize_messages` resets `unloaded` on client load-delta parts, so client history can't trigger it"
    ),
    (CORE + 'models/__init__.py', '_translate_retry_parts.translate', SYSTEM_PART): (
        "system voice only when `_retry_feedback_speaks_for_the_harness`: `'no_output'` feedback whose content is one "
        'of the fixed texts the agent loop writes; everything else becomes user text'
    ),
    (CORE + 'models/__init__.py', '_translate_retry_parts.translate', SYSTEM_FRAME): (
        'the same fixed no-output feedback, `<system>`-tagged user text in the standing run '
        '(`_retry_feedback_speaks_for_the_harness`)'
    ),
    (CORE + 'models/__init__.py', 'Model._native_tool_parts_as_tool_calls', SYSTEM_PART): (
        "the framework's fixed `NATIVE_TOOL_HISTORY_ANNOUNCEMENT` with the first response with another provider's "
        'native tool calls; a fixed line that quotes no one. The calls themselves are assistant tool calls, and their '
        'results tool returns'
    ),
    (CORE + 'models/__init__.py', 'Model._insert_inline_announcement#2', SYSTEM_PART): (
        "the framework's own announcement (`lookalike_note_announcement`) next to the first statement of state, where "
        'the system prompt would otherwise have it; a fixed line that quotes no one'
    ),
    (CORE + 'models/__init__.py', '_state_statements', SYSTEM_PART): (
        "marks the system parts an 'operator' statement of state rendered (`_render_state_part`) as state's, with the "
        'same text; never raised'
    ),
    (CORE + 'models/__init__.py', '_with_plain_state_statements', SYSTEM_PART): (
        "the same text an 'operator' statement of state rendered in system voice (`_render_state_part`), returned "
        'as the public part type once `prepare_messages` no longer needs its private mark; never raised'
    ),
    (CORE + 'models/__init__.py', '_wrapped_system_prompt', SYSTEM_FRAME): (
        'degrades a mid-conversation `SystemPromptPart` to `<system>`-tagged user text on a model without inline '
        'system messages; same text and authority as the part, never raised'
    ),
    # The framing primitives.
    (CORE + '_framing.py', 'system_frame', SYSTEM_FRAME): (
        'the primitive that wraps text as a `<system>` block, the body as written: it does not escape a `<system>` tag '
        'in it, so what reaches it is operator-resolved or framework text, and lookalike notes cover copied tags; '
        'its callers are the sites listed from `models/__init__.py`'
    ),
    (CORE + '_framing.py', 'system_frame#2', SYSTEM_FRAME): (
        'the unsealed branch of the same primitive: the `<system>` frame from `frame(SYSTEM_TAG, body)`, the body as '
        'written and not escaped'
    ),
    (CORE + '_framing.py', 'lookalike_note_announcement', SYSTEM_FRAME): (
        "the framework's fixed announcement of how `<system>` blocks look on this model; no interpolated content"
    ),
    (CORE + '_framing.py', '_system_lookalike_note', SYSTEM_FRAME): (
        "the framework's fixed note about a lookalike block; it names the sealed tag and the author it derived, "
        'never the lookalike text'
    ),
    # Handing a conversation to another model as data.
    (CORE + '_history_data.py', '_finished', ROLE_LITERAL): (
        'the `role` attribute of an escaped data element in a history handed to another model, not a role on the '
        "wire; it is `'system'` only for a system prompt, or an instruction or capability part at 'operator', and only "
        "when the caller passes `include_system`, and a `describe` relabeling can't give it (`_relabeled` refuses any "
        'role outside `PartRole`)'
    ),
    # Sampling for an MCP server.
    (CORE + '_mcp.py', 'map_from_mcp_params', SYSTEM_PART): (
        "UNVERIFIED: an MCP server's own `systemPrompt` for the sampling completion it asked for, run on the "
        "operator's `sampling_model` with no tools and none of the agent's history, and answered to the server; the "
        'text is below operator authority but never joins the agent conversation'
    ),
    # Realtime.
    (CORE + 'realtime/_session.py', 'RealtimeSession._refresh_instructions', SYSTEM_FRAME): (
        "re-resolved agent instructions, delivered as an append; capabilities below 'operator' are left out of a "
        "session's instructions (`_warn_lowered_instructions_not_sent` in `agent/__init__.py`)"
    ),
    (CORE + 'realtime/_session.py', 'RealtimeSession._replay_instruction_changes', SYSTEM_PART): (
        'replays instruction changes this session already delivered through `_refresh_instructions`'
    ),
    (CORE + 'realtime/_session.py', 'RealtimeSession._refresh_instructions#2', SYSTEM_FRAME): (
        'the same changed instructions, framed as plain text for a model without system messages '
        '(`supports_system_messages` unset)'
    ),
    (CORE + 'realtime/_session.py', '_pending_message_text', SYSTEM_FRAME): (
        'tags a `SystemPromptPart` the operator sent or enqueued; a capability part was rendered by authority first '
        '(`render_capability_part`), so a part below operator is user text'
    ),
    (CORE + 'realtime/_session.py', 'RealtimeSession._system_voice_context', SYSTEM_FRAME): (
        "the library's own note ahead of lookalike text, or the announcement of what notes mean, as system-voice "
        'context where the profile has `supports_system_messages`; the text it precedes stays user text'
    ),
    (CORE + 'realtime/_session.py', 'RealtimeSession._system_voice_context#2', SYSTEM_FRAME): (
        'the same note or announcement, framed as `<system>` text for a model without system messages '
        '(`supports_system_messages` unset), as a standard run delivers a system prompt there'
    ),
    (CORE + 'realtime/_session.py', '_wire_user_content', SYSTEM_FRAME): (
        'tags the note `render_capability_part` puts before a capability part below operator, '
        "fixed framework wording naming the author by an id the operator configured; the part's content stays in the "
        'framed user body'
    ),
    (CORE + 'realtime/_utils.py', 'SystemPromptText.__new__', SYSTEM_FRAME): (
        'tags the system-prompt text `_pending_message_text` and `_refresh_instructions` produce'
    ),
    (CORE + 'realtime/_utils.py', 'seed_retry_feedback_text', SYSTEM_FRAME): (
        'only feedback that `_retry_feedback_speaks_for_the_harness` (fixed no-output texts) is tagged; the rest is '
        'user text'
    ),
    (CORE + 'realtime/openai.py', 'OpenAIRealtimeConnection.send', ROLE_LITERAL): (
        "sends `SystemPromptText` (the operator's mid-session prompt) as a system item; other text is a user item"
    ),
    (CORE + 'realtime/openai_live.py', 'OpenAILiveConnection._send_text', ROLE_LITERAL): (
        "the `developer` role only for `SystemPromptText` (the operator's); typed text is a user message"
    ),
    (CORE + 'realtime/openai_live.py', 'OpenAILiveConnection._send_input', ROLE_LITERAL): (
        "the `developer` role only for `NoteContext` (the library's own lookalike note or announcement, built by "
        '`_system_voice_context`), asking for no response; the text it precedes is sent as a user message'
    ),
    (CORE + 'realtime/openai.py', 'OpenAIRealtimeConnection._send_text', ROLE_LITERAL): (
        "the role is `'system'` only when `send` passes `SystemPromptText` (the operator's mid-session prompt), and "
        "`'user'` for other text"
    ),
    (CORE + 'realtime/_openai_protocol.py', '_message_item', ROLE_LITERAL): (
        "`role` is typed `Literal['user', 'assistant', 'system']`; only `_seed_request_items` passes `'system'`, for a "
        '`SeededNote` with `system_role`'
    ),
    (CORE + 'realtime/_openai_protocol.py', '_seed_request_items', ROLE_LITERAL): (
        "a `system` item only for a `SeededNote` with `system_role`: the library's own lookalike note or announcement, "
        'added by `wrap_seeded_system_prompts` / `announce_seeded_notes` and never stored; a replayed system prompt is a '
        '`SeededNote` without `system_role`, seeded as user text; the text a note describes stays a user item'
    ),
    (CORE + 'realtime/_utils.py', '_seeded_note', SYSTEM_FRAME): (
        "tags the library's own lookalike note or announcement, or a system prompt of seeded history (trusted, like "
        "a standard run's) replayed where it was sent, as `<system>` text; user or tool text stays outside it"
    ),
    (CORE + 'providers/_claude_agent_sessions.py', '_frame', ROLE_LITERAL): (
        "`role` is typed `Literal['user', 'assistant']`: it relays the user and assistant messages of the request "
        '`AnthropicModel` built, never a system or developer message'
    ),
    (CORE + 'realtime/google.py', '_seed_turns', ROLE_LITERAL): (
        "`'user'` for a request and `'model'` for a response: seeded system prompts are wrapped as framed user text "
        '(`wrap_seeded_system_prompts`)'
    ),
    (CORE + 'realtime/openai_live.py', '_seed_item', ROLE_LITERAL): (
        "`role` is typed `Literal['user', 'assistant', 'developer']`; `'developer'` comes only from a `SeededNote` with "
        "`system_role` (the library's own note or announcement) and from `replay_input_items`' announcement"
    ),
    (CORE + 'realtime/openai_live.py', 'replay_input_items', ROLE_LITERAL): (
        "builds the library's fixed announcement of what lookalike notes mean as a `developer` item, only to find and "
        'keep it when a replay is cut to its caps'
    ),
    (CORE + 'realtime/google.py', 'GoogleRealtimeModel._config', SYSTEM_CHANNEL): (
        "the session's instructions, resolved from the agent and left without capabilities below 'operator'"
    ),
    (CORE + 'realtime/elevenlabs_agents.py', 'ElevenLabsAgentsRealtimeModel._requested_overrides', SYSTEM_CHANNEL): (
        "the `conversation_config_override.agent.prompt.prompt` override: the session's instructions, resolved from "
        "the agent (`session_instructions`) and left without capabilities below 'operator', like the other realtime "
        "providers'; the override only applies when the operator enabled it on the ElevenLabs agent"
    ),
    # Provider adapters.
    (CORE + 'models/anthropic/__init__.py', 'AnthropicModel._append_model_request_turns', ROLE_LITERAL): (
        'the mid-conversation `system` entries, built from `SystemPromptPart`s, request-scoped prompts and an '
        'effort change: ' + _MAPS_PREPARED
    ),
    (CORE + 'models/anthropic/__init__.py', 'AnthropicModel._append_model_request_turns#2', ROLE_LITERAL): (
        'a `system` entry with no content that carries a reasoning-effort change: no text'
    ),
    (CORE + 'models/anthropic/__init__.py', 'AnthropicModel._append_model_request_turns#3', ROLE_LITERAL): (
        'the request-scoped prompts, resent with every request: ' + _MAPS_PREPARED
    ),
    (CORE + 'models/anthropic/__init__.py', 'AnthropicModel._messages_create_params', SYSTEM_CHANNEL): _SENDS_PREPARED,
    (CORE + 'models/anthropic/__init__.py', 'AnthropicModel._count_message_tokens', SYSTEM_CHANNEL): (
        'counts the prompt the request sends: ' + _SENDS_PREPARED
    ),
    (CORE + 'models/bedrock.py', 'BedrockConverseModel._messages_create', SYSTEM_CHANNEL): _SENDS_PREPARED,
    (CORE + 'models/bedrock.py', 'BedrockConverseModel.count_tokens', SYSTEM_CHANNEL): (
        'counts the prompt the request sends: ' + _SENDS_PREPARED
    ),
    (CORE + 'models/cohere.py', 'CohereModel._map_messages', ROLE_LITERAL): _LIFTS_PREPARED,
    (CORE + 'models/cohere.py', 'CohereModel._map_user_message', ROLE_LITERAL): _MAPS_PREPARED,
    (CORE + 'models/decision.py', '_request_entry', SYSTEM_CHANNEL): (
        "labels a system part as `{'system': ...}` material in a decision question's history for a judge model to "
        'assess, not as a role; what the model is asked comes from `instructions`'
    ),
    (CORE + 'models/google.py', 'GoogleModel._build_content_and_config', SYSTEM_CHANNEL): _SENDS_PREPARED,
    (CORE + 'models/google.py', 'GoogleModel.count_tokens', SYSTEM_CHANNEL): (
        'counts the prompt the request sends: ' + _SENDS_PREPARED
    ),
    (CORE + 'models/google_interactions/__init__.py', 'GoogleInteractionsModel._build_request', SYSTEM_CHANNEL): (
        'the request instructions, joined: operator-resolved agent instructions'
    ),
    (CORE + 'models/groq.py', 'GroqModel._map_messages', ROLE_LITERAL): _LIFTS_PREPARED,
    (CORE + 'models/groq.py', 'GroqModel._map_user_message', ROLE_LITERAL): _MAPS_PREPARED,
    (CORE + 'models/huggingface.py', 'HuggingFaceModel._map_messages', ROLE_LITERAL): _LIFTS_PREPARED,
    (CORE + 'models/huggingface.py', 'HuggingFaceModel._map_user_message', ROLE_LITERAL): _MAPS_PREPARED,
    (CORE + 'models/mistral.py', 'MistralModel._map_messages', ROLE_LITERAL): _LIFTS_PREPARED,
    (CORE + 'models/mistral.py', 'MistralModel._map_user_message', ROLE_LITERAL): _MAPS_PREPARED,
    (CORE + 'models/xai.py', 'XaiModel._map_messages', ROLE_LITERAL): _LIFTS_PREPARED,
    (CORE + 'models/xai.py', 'XaiModel._map_request_parts', ROLE_LITERAL): _MAPS_PREPARED,
    (CORE + 'models/openai/_chat_model.py', 'system_prompt_message', ROLE_LITERAL): (
        'the one helper that builds an OpenAI Chat system or developer message; its callers pass a prepared '
        '`SystemPromptPart` or an instruction'
    ),
    (CORE + 'models/openai/_responses_model.py', 'OpenAIResponsesModel._map_model_request', ROLE_LITERAL): (
        _MAPS_PREPARED
    ),
    (CORE + 'models/openai/_chat_model.py', 'system_prompt_message#2', ROLE_LITERAL): (
        'the same helper, building the system message for the default role: its callers pass a prepared '
        '`SystemPromptPart` or an instruction'
    ),
    (CORE + 'models/openai/_chat_model.py', 'OpenAIChatModel._map_messages', ROLE_LITERAL): (
        "the agent's instruction parts in the profile's system prompt role: operator-resolved text, the same that would "
        'go in a top-level system prompt'
    ),
    (CORE + 'models/openai/_chat_model.py', 'OpenAIChatModel._map_user_message', ROLE_LITERAL): (
        "a `SystemPromptPart` in the profile's system prompt role, as `prepare_messages` left it"
    ),
    (CORE + 'models/__init__.py', 'Model._announce_in_standing_prompt', SYSTEM_PART): (
        "the framework's own announcement (`lookalike_note_announcement`), a fixed line that quotes no one"
    ),
    (CORE + 'models/__init__.py', 'Model._lookalike_note', SYSTEM_PART): (
        "the framework's note about a lookalike (`lookalike_frame_note`): it names the source, tool or capability, and "
        "doesn't carry the lookalike's text"
    ),
    (CORE + 'models/__init__.py', 'Model._insert_inline_announcement', SYSTEM_PART): (
        "the framework's own announcement (`lookalike_note_announcement`), a fixed line that quotes no one"
    ),
    (CORE + 'models/openai/_responses_model.py', 'OpenAIResponsesModel._responses_text_config', ROLE_LITERAL): (
        "`role` is the profile's `openai_system_prompt_role`; the content is the agent's instructions, moved into an "
        'input message so a `json_object` request can name JSON: operator-resolved, the same text as the top-level '
        '`instructions`'
    ),
    (CORE + 'models/openai/_responses_model.py', 'OpenAIResponsesModel._relocate_instructions', ROLE_LITERAL): (
        "`role` is the profile's `openai_system_prompt_role`; moves the agent's instruction parts into leading input "
        'messages, the same text that would go in the top-level `instructions`'
    ),
    (CORE + 'models/openai/_responses_model.py', 'OpenAIResponsesModel._map_additional_tools', ROLE_LITERAL): (
        'UNVERIFIED: `developer` role for an `additional_tools` item: tool definitions. An `MCPToolset` can fill a '
        "definition's description and schema from a remote server, and tool visibility does not check who wrote them"
    ),
    (CORE + 'models/openai_decisions.py', '_Conversation._request_part', ROLE_LITERAL): (
        "a decision question's conversation: `SystemPromptPart`s that `prepare_messages` rendered, and "
        "`developer` for harness retry feedback (the application's fixed no-output text only)"
    ),
    (CORE + 'models/openai_decisions.py', '_Conversation._message', ROLE_LITERAL): (
        "the one helper that appends a decision conversation message; its callers pass `'system'` for a prepared "
        "`SystemPromptPart`, `'developer'` for harness retry feedback and `'assistant'` for the model's own text"
    ),
    (CORE + 'models/openai_decisions.py', '_Conversation._request_part#2', ROLE_LITERAL): (
        "`developer` for harness retry feedback: the application's fixed no-output text only"
    ),
    (CORE + 'models/instrumented.py', 'InstrumentationSettings._request_otel_messages', ROLE_LITERAL): (
        'builds the OTel record of a request that observers read; nothing here is sent to the model'
    ),
    (CORE + 'models/xai.py', 'XaiModel._map_builtin_tool_return_part', ROLE_LITERAL): (
        "`role=ROLE_TOOL` with the tool's encrypted content: a tool message, never a system or developer one"
    ),
    (CORE + 'mcp.py', 'MCPToolset.get_prompt', ROLE_LITERAL): (
        "relays an MCP server's prompt messages with the `user` or `assistant` role the server set (the MCP "
        'protocol has no system role); the result is returned to the caller, not sent to the model by the library'
    ),
    (CORE + 'models/openrouter.py', 'OpenRouterModel._map_model_settings_delta', ROLE_LITERAL): (
        'a `system` entry with empty content that carries a reasoning-effort setting: no text'
    ),
    # UI adapters.
    (CORE + 'ui/ag_ui/_adapter.py', '_flush_system_content', ROLE_LITERAL): _UI_DUMP,
    (CORE + 'ui/ag_ui/_adapter.py', '_dump_system_prompt_part', ROLE_LITERAL): _UI_DUMP,
    (CORE + 'ui/ag_ui/_adapter.py', '_dump_retry_part', ROLE_LITERAL): (
        "dumps harness `'no_output'` feedback in its system voice for the UI client; a client's system messages are "
        "dropped on the way back unless the operator chose `manage_system_prompt='client'`"
    ),
    (CORE + 'ui/ag_ui/_thinking_0_11.py', 'handle_thinking_start', ROLE_LITERAL): _REASONING_EVENT,
    (CORE + 'ui/ag_ui/_thinking_0_11.py', 'handle_thinking_delta', ROLE_LITERAL): _REASONING_EVENT,
    (CORE + 'ui/ag_ui/_thinking_0_11.py', 'handle_thinking_end', ROLE_LITERAL): _REASONING_EVENT,
    (CORE + 'ui/_adapter.py', 'system_prompt_from_payload', SYSTEM_PART): _UI_LOAD,
    (CORE + 'ui/_adapter.py', 'system_prompt_from_payload#2', SYSTEM_PART): _UI_LOAD,
    (CORE + 'ui/vercel_ai/_adapter.py', 'VercelAIAdapter._dump_request_message', ROLE_LITERAL): _UI_DUMP,
    (CORE + 'ui/vercel_ai/_adapter.py', 'VercelAIAdapter._dump_request_ui_messages', ROLE_LITERAL): (
        'wraps the segments `_dump_request_message` produced, a `system` one included, as UI messages: ' + _UI_DUMP
    ),
    # Harness.
    (HARNESS + 'browser_use/_model.py', '_map_messages', SYSTEM_PART): (
        "UNVERIFIED: maps the browser-use sub-agent's own `SystemMessage` 1:1; browser-use keeps page state in user "
        'messages, which was not checked against its source (the package is not installed here)'
    ),
    (HARNESS + 'conversation_search/_fts.py', '_keys_fingerprint', SYSTEM_PART): (
        "builds a fixed `'probe'` message only to fingerprint how the search index derives its keys; it is never sent"
    ),
    (HARNESS + 'conversation_search/_fts.py', '_keys_fingerprint#2', SYSTEM_PART): (
        'builds a fixed request-scoped probe only to fingerprint how the search index renders its words; it is never '
        'sent'
    ),
    (HARNESS + 'conversation_search/_fts.py', '_keys_fingerprint#3', SYSTEM_PART): (
        'builds a fixed probe of a compaction summary only to fingerprint how the search index derives its keys; it '
        'is never sent'
    ),
    (HARNESS + 'tool_output_limits/_payload.py', 'measure', SYSTEM_PART): (
        'builds a throwaway request only to estimate tokens of `text`; it is never sent'
    ),
}
"""Every site the scan finds, with the reason it is safe, which a reviewer can check against the code.

A function with several sites of one kind lists them as `function`, `function#2`, `function#3`, in source order, so when
one gains a `#N` entry the ordinals shifted: recheck every reason listed for that function against the code.

A new site fails `test_role_sites_are_classified` until it is listed. Before listing it, confirm that only the operator's
own text, or text the framework wrote, can reach it: anything lower must arrive as framed data or on the tool channel,
never in this voice. A function that builds the message from a `SystemPromptPart` a capability rendered earlier belongs
in the list with that reason.

A reason says which text reaches the site and why only the operator's does, or what else makes it harmless. Start
it with `KNOWN: <issue>` for a site where text below `'operator'` is known to reach the system voice, and with
`UNVERIFIED: <why>` for one that was listed without confirming it is safe: both are debts, not approvals.
"""


def test_role_sites_are_classified():
    sites = scan_role_site_lines()
    # A `#N` key names a position, not code, so an unlisted site is reported with the line it is on.
    described = {site: f'{site[0]}:{line} {site[1]} {site[2]}' for site, line in sites.items()}
    unlisted = sorted(described[site] for site in sites.keys() - ROLE_SITES.keys())
    assert not unlisted, 'Add each site to `ROLE_SITES` with its reason:\n' + '\n'.join(unlisted)
    assert_classified(
        sites,
        {site: Exempt(reason) for site, reason in ROLE_SITES.items()},
        complete_walk=True,
        table_name='ROLE_SITES',
    )


@pytest.mark.parametrize(
    'source, expected',
    [
        ('def f():\n    return SystemPromptPart(content="x")', {('m.py', 'f', SYSTEM_PART)}),
        ('def f():\n    return messages.SystemPromptPart("x")', {('m.py', 'f', SYSTEM_PART)}),
        ("def f():\n    return {'role': 'system', 'content': x}", {('m.py', 'f', ROLE_LITERAL)}),
        ("def f(op):\n    return {'role': 'developer' if op else 'user'}", {('m.py', 'f', ROLE_LITERAL)}),
        ("def f():\n    return EasyInputMessageParam(role='developer', content=x)", {('m.py', 'f', ROLE_LITERAL)}),
        ('def f():\n    return ChatCompletionSystemMessageParam(content=x)', {('m.py', 'f', ROLE_LITERAL)}),
        ('def f():\n    return system(x)', {('m.py', 'f', ROLE_LITERAL)}),
        ('def f(role):\n    return EasyInputMessageParam(role=role, content=x)', {('m.py', 'f', ROLE_LITERAL)}),
        ("def f(role):\n    return {'role': role}", {('m.py', 'f', ROLE_LITERAL)}),
        ("def f():\n    return {'role': 'user'}", set[Site]()),
        ("def f():\n    return g(role='assistant')", set[Site]()),
        (
            'def f():\n    a = SystemPromptPart("x")\n    return [a, SystemPromptPart("y")]',
            {('m.py', 'f', SYSTEM_PART), ('m.py', 'f#2', SYSTEM_PART)},
        ),
        ("def f():\n    return ChatSystemMessage(role='system', content=x)", {('m.py', 'f', ROLE_LITERAL)}),
        ("class C:\n    def f(self):\n        return self.m('system', x)", {('m.py', 'C.f', ROLE_LITERAL)}),
        ('def f():\n    return client.create(system=prompt)', {('m.py', 'f', SYSTEM_CHANNEL)}),
        ('def f():\n    return client.create(system=params.system)', {('m.py', 'f', SYSTEM_CHANNEL)}),
        ('def f(system):\n    return client.create(system=system)', {('m.py', 'f', SYSTEM_CHANNEL)}),
        ("def f():\n    return {'system_instruction': x}", {('m.py', 'f', SYSTEM_CHANNEL)}),
        ('def f():\n    config.system_instruction = x', {('m.py', 'f', SYSTEM_CHANNEL)}),
        ("def f(x):\n    return [(('agent', 'prompt', 'prompt'), x)]", {('m.py', 'f', SYSTEM_CHANNEL)}),
        ("def f(x):\n    return [(('agent', 'prompt', 'llm'), x)]", set[Site]()),
        ('def f():\n    return _FrameworkNote(content=x)', {('m.py', 'f', SYSTEM_PART)}),
        ('def f(role):\n    return system_prompt_message(role, x)', {('m.py', 'f', ROLE_LITERAL)}),
        ('def f():\n    return system_frame(x, sealed=False)', {('m.py', 'f', SYSTEM_FRAME)}),
        ('def f():\n    return frame(SYSTEM_TAG, x)', {('m.py', 'f', SYSTEM_FRAME)}),
        ("def f():\n    return frame('system', x)", {('m.py', 'f', SYSTEM_FRAME), ('m.py', 'f', ROLE_LITERAL)}),
        ("def f():\n    return f'{SEALED_SYSTEM_OPEN}{x}'", {('m.py', 'f', SYSTEM_FRAME)}),
        # Not sites: a provider name, an `OMIT` reset, a comparison, an `isinstance` check and a data tag.
        ('def f():\n    return g(system=self.system)', set[Site]()),
        ('def f():\n    return g(system=OMIT)', set[Site]()),
        ("def f(m):\n    return m['role'] == 'system'", set[Site]()),
        ('def f(p):\n    return isinstance(p, SystemPromptPart)', set[Site]()),
        ("def f():\n    return frame('tool_result', x)", set[Site]()),
    ],
)
def test_the_scan_detects(source: str, expected: set[Site]):
    assert scan_source('m.py', source) == expected


def test_the_scan_gives_each_site_its_line():
    source = 'def f():\n    a = SystemPromptPart("x")\n    return [a, SystemPromptPart("y")]'
    assert scan_source_lines('m.py', source) == {('m.py', 'f', SYSTEM_PART): 2, ('m.py', 'f#2', SYSTEM_PART): 3}
