from __future__ import annotations as _annotations

from ..native_tools import WebSearchTool
from . import ModelProfile, merge_profile
from .anthropic import AnthropicModelProfile, anthropic_model_profile


def claude_agent_model_profile(model_name: str) -> ModelProfile:
    """Get the model profile for Claude models used on the user's logged-in Claude account, through Claude Code.

    Claude Code sends the Messages API request itself, from a system prompt, tool list and settings fixed when its
    session starts, so the request features it doesn't let a client control are turned off: cache breakpoints (it
    places its own), mid-conversation and request-scoped system messages, forced tool choice, Anthropic's server-side
    tools other than web search, which Claude Code's own `WebSearch` tool serves, file and container IDs, and
    Anthropic's batch, thread, compaction, inference geo and fast mode features. Supported document bytes returned by tools
    travel beside the tool results, since the live MCP bridge only carries text and images.

    Native (JSON schema) output is turned on for every model: Claude Code answers it with its `StructuredOutput` tool.
    Function tools reach Claude Code over MCP, which has no strict mode, so a tool's `strict` isn't sent.

    Claude Code turns thinking off with its own `--thinking disabled` flag, including on the models whose API takes
    `{'type': 'between_tools'}` for that instead.
    """
    return merge_profile(
        anthropic_model_profile(model_name),
        AnthropicModelProfile(
            # Claude Code places its own cache breakpoints, with its own TTL; it drops the client's `cache_control`.
            supports_cache=False,
            supports_auto_cache=False,
            supported_cache_retentions=(),
            # Claude Code takes the system prompt once, as a file when the session starts (the SDK's `SystemPromptFile`).
            supports_inline_system_prompts=False,
            supports_request_scoped_system_prompts=False,
            # Effort is an option Claude Code starts with, which a later request in the session can't change.
            supports_mid_conversation_effort=False,
            # Claude Code has no `tool_choice` setting: it always lets the model choose.
            supports_forced_tool_choice=False,
            supports_forced_tool_choice_with_thinking=False,
            # Claude Code takes the schema as a flag when it starts, and whatever model it runs can follow it.
            supports_json_schema_output=True,
            # Function tools reach Claude Code as tools of an in-process MCP server, and MCP tool definitions have no
            # strict mode, so `strict` is left out and Pydantic AI validates the arguments, as on other models without it.
            anthropic_supports_strict_tool_definition=False,
            # Claude Code's automatic compaction is turned off, and it exposes no on-demand compaction to a client.
            supports_compaction_on_demand=False,
            # Claude Code's own `WebSearch` tool serves web search; its other server-side tools aren't exposed.
            supported_native_tools=frozenset({WebSearchTool}),
            # The tool list is fixed when the session starts, from the in-process MCP server's `tools/list`.
            tool_addition_mode=None,
            tool_deferral_mode=None,
            # Claude Code sends one Messages request per turn itself: no batches, threads, inference geo or fast
            # mode reach it from the client, nor file or container IDs.
            anthropic_supports_message_batches=False,
            anthropic_supports_message_threads=False,
            anthropic_supports_inference_geo=False,
            anthropic_supports_fast_speed=False,
            anthropic_accepts_file_and_container_ids=False,
            # Claude Code starts with the task budget as an option (`test_claude_code_takes_the_anthropic_task_budget`).
            anthropic_supports_task_budgets=True,
            # The recovery this enables retries with `thinking.block_binding`, which Claude Code has no flag for.
            anthropic_binds_thinking_blocks=False,
            # Token counting isn't supported at all (`count_tokens` raises), so it never sends server tools.
            anthropic_count_tokens_accepts_server_tools=False,
            # Claude Code turns thinking off with `--thinking disabled`, whatever the model's API takes for it.
            anthropic_disables_thinking_with_between_tools=False,
        ),
    )
