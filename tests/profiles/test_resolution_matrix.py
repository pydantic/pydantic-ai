"""Regression matrix for resolved `ModelProfile` flags across providers, gateways, and routing.

Captures the resolved `Provider.model_profile(model_name)` output for every interesting
(provider, model_name) combination — every gateway (OpenRouter, Azure, Vertex), every
inference provider (Cerebras, Groq, Together, etc.), and every cross-provider routing case
(Bedrock-Anthropic, OpenRouter-Google, etc.).

The snapshots are the comparison artifact: any change to a provider profile, an upstream
profile, or `merge_profile()` semantics that affects a resolved flag must show up as a
diff here. The PR author then has to confront the diff and decide whether each delta is
intentional. Without this matrix, a one-line tweak to an upstream profile can silently
change behavior on a downstream routing case (e.g. an OpenAI profile change quietly
flipping a flag for the Azure-OpenAI route), and nobody on the PR is thinking about that.

Provider classes that do `merge_profile(fallback, upstream, override)` (3-layer) are the
densest here, because they have the most layers where an ordering change can silently
invert a flag.

The `_normalize` helper strips canonical default values (everything in `DEFAULT_PROFILE`
plus the subclass defaults), so each snapshot shows only the deltas the provider/gateway
is opinionating about. Snapshots stay scannable — a real diff stands out.

To regenerate after an intentional change: `pytest tests/profiles/test_resolution_matrix.py --inline-snapshot=fix`.
"""

from __future__ import annotations

from datetime import date, timedelta
from textwrap import dedent
from typing import Any, Literal

import pytest

from pydantic_ai import ModelDeprecation
from pydantic_ai._json_schema import InlineDefsJsonSchemaTransformer
from pydantic_ai.exceptions import UserError
from pydantic_ai.native_tools import (
    SUPPORTED_NATIVE_TOOLS,
    AdvisorTool,
    CodeExecutionTool,
    ComputerTool,
    FileSearchTool,
    ImageGenerationTool,
    MCPServerTool,
    MemoryTool,
    WebFetchTool,
    WebSearchTool,
)
from pydantic_ai.native_tools._tool_search import ToolSearchTool
from pydantic_ai.profiles._family import ModelProfileFunc
from pydantic_ai.profiles.deepseek import deepseek_model_profile
from pydantic_ai.profiles.google import GoogleJsonSchemaTransformer
from pydantic_ai.profiles.inclusionai import inclusionai_model_profile
from pydantic_ai.profiles.minimax import minimax_model_profile
from pydantic_ai.profiles.nvidia import nvidia_model_profile
from pydantic_ai.profiles.openai import (
    OpenAIJsonSchemaTransformer,
    _GptOssInlineDefsJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
    _GptOssJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
    openai_model_profile,
)
from pydantic_ai.profiles.stepfun import stepfun_model_profile
from pydantic_ai.profiles.tencent import tencent_model_profile
from pydantic_ai.profiles.thinkingmachines import thinkingmachines_model_profile
from pydantic_ai.profiles.xiaomi import xiaomi_model_profile
from pydantic_ai.providers import Provider, infer_provider_class

from .._inline_snapshot import snapshot
from ..conftest import try_import

with try_import() as anthropic_imports:
    from pydantic_ai.providers.anthropic import AnthropicJsonSchemaTransformer, AnthropicProvider

with try_import() as bedrock_imports:
    from pydantic_ai.providers.bedrock import (
        BedrockJsonSchemaTransformer,
        BedrockProvider,
        # Name the concrete transformer in profile snapshots.
        _BedrockAnthropicJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
        _BedrockGlm53JsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
        _BedrockJsonSchemaTransformerWithoutContains,  # pyright: ignore[reportPrivateUsage]
        _BedrockMiniMaxJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
    )

with try_import() as cohere_imports:
    from pydantic_ai.providers.cohere import CohereProvider

with try_import() as google_imports:
    from pydantic_ai.providers.google import GoogleProvider

with try_import() as groq_imports:
    from pydantic_ai.providers.groq import (
        GroqProvider,
        _GroqQwenBestEffortOutputJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
        _GroqQwenStrictOutputJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
    )

with try_import() as huggingface_imports:
    from pydantic_ai.providers.huggingface import HuggingFaceProvider

with try_import() as mistral_imports:
    from pydantic_ai.providers.mistral import MistralProvider

with try_import() as xai_imports:
    from pydantic_ai.providers.xai import XaiProvider

with try_import() as openai_imports:
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.models.openrouter import OpenRouterModel
    from pydantic_ai.profiles.openai import (
        _OpenAIJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.providers.alibaba import AlibabaProvider
    from pydantic_ai.providers.azure import (
        AzureProvider,
        _AzureGrokJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.providers.bedrock_mantle import BedrockMantleProvider
    from pydantic_ai.providers.cerebras import CerebrasProvider
    from pydantic_ai.providers.crusoe import CrusoeProvider
    from pydantic_ai.providers.deepseek import DeepSeekProvider
    from pydantic_ai.providers.fireworks import FireworksProvider
    from pydantic_ai.providers.gateway import gateway_provider
    from pydantic_ai.providers.github import GitHubProvider  # pyright: ignore[reportDeprecated]
    from pydantic_ai.providers.github_copilot import GitHubCopilotProvider
    from pydantic_ai.providers.heroku import HerokuProvider
    from pydantic_ai.providers.litellm import LiteLLMProvider
    from pydantic_ai.providers.meta import MetaProvider
    from pydantic_ai.providers.moonshotai import MoonshotAIProvider
    from pydantic_ai.providers.nebius import NebiusProvider
    from pydantic_ai.providers.ollama import OllamaProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openai_chatgpt import OpenAIChatGPTProvider
    from pydantic_ai.providers.openai_codex import OpenAICodexProvider
    from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
    from pydantic_ai.providers.openrouter import (
        OpenRouterProvider,
        # OpenRouter installs its own Google transformer; importable so inline_snapshot can name it.
        _OpenRouterGoogleJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
        _OpenRouterInlineDefsJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
    )
    from pydantic_ai.providers.otari import OtariProvider
    from pydantic_ai.providers.ovhcloud import OVHcloudProvider
    from pydantic_ai.providers.sambanova import SambaNovaProvider
    from pydantic_ai.providers.sarvam import SarvamProvider
    from pydantic_ai.providers.snowflake import SnowflakeProvider
    from pydantic_ai.providers.stav import StavProvider
    from pydantic_ai.providers.together import TogetherProvider
    from pydantic_ai.providers.vercel import VercelProvider
    from pydantic_ai.providers.vllm import VLLMProvider

# Canonical defaults — matches `DEFAULT_PROFILE` on both dataclass v1 and TypedDict v2.
# Defined locally so the test is stable across the migration: anything matching these
# values gets stripped from the snapshot, leaving only the non-default fields.
_CANONICAL_DEFAULTS: dict[str, Any] = {
    # Top-level `ModelProfile` defaults
    'supports_tools': True,
    'supports_text_output': True,
    'supports_tool_return_schema': False,
    'supports_json_schema_output': False,
    'supports_json_object_output': False,
    'supports_image_output': False,
    'supports_inline_system_prompts': False,
    'supports_request_scoped_system_prompts': False,
    'supports_mid_conversation_effort': False,
    'default_structured_output_mode': 'tool',
    'prompted_output_template': dedent(
        """
        Always respond with a JSON object that's compatible with this schema:

        {schema}

        Don't include any text or Markdown fencing before or after.
        """
    ),
    'native_output_requires_schema_in_instructions': False,
    'json_schema_transformer': None,
    'default_cache_retention': None,
    'supports_thinking': False,
    'thinking_always_enabled': False,
    'thinking_enabled_by_default': False,
    'supports_forced_tool_choice': True,
    'supports_forced_tool_choice_with_thinking': True,
    'thinking_tags': ('<think>', '</think>'),
    'mimics_assistant_message_formatting': False,
    'ignore_streamed_leading_whitespace': False,
    'supported_native_tools': SUPPORTED_NATIVE_TOOLS,
    # OpenAIModelProfile subclass defaults
    'openai_chat_thinking_field': None,
    'openai_chat_send_back_thinking_parts': 'auto',
    'openai_chat_thinking_requires_field_on_tool_calls': False,
    'openai_supports_strict_tool_definition': True,
    'openai_unsupported_model_settings': (),
    'openai_system_prompt_role': None,
    'openai_chat_supports_multiple_system_messages': True,
    'openai_chat_streaming_repeats_usage_totals': False,
    'openai_chat_completion_tokens_omit_reasoning': False,
    'openai_chat_supports_web_search': False,
    'openai_chat_audio_input_encoding': 'base64',
    'openai_chat_supports_file_urls': False,
    'openai_supports_encrypted_reasoning_content': False,
    'openai_supports_reasoning': False,
    'openai_supports_reasoning_effort_none': False,
    'openai_chat_function_tools_require_reasoning_off': False,
    'openai_responses_rejects_cut_off_reasoning': False,
    'openai_responses_rejects_cut_off_previous_response': False,
    'openai_supports_minimal_reasoning_effort': True,
    'openai_responses_supports_reasoning_mode': False,
    'openai_responses_supports_reasoning_context': False,
    'openai_responses_requires_function_call_status_none': False,
    'openai_supports_phase': False,
    'openai_supports_prompt_cache_breakpoints': False,
    'openai_responses_supports_prompt_cache_diagnostics': False,
    'openai_responses_stable_instructions_as_input': False,
    'openai_responses_tool_choice_accepts_additional_tools': False,
    'openai_chat_supports_document_input': True,
    # AnthropicModelProfile subclass defaults
    'anthropic_supports_fast_speed': False,
    'anthropic_max_strict_tools': 20,
    'anthropic_max_strict_optional_parameters': 24,
    'anthropic_max_strict_union_parameters': 16,
    'anthropic_supports_adaptive_thinking': False,
    'anthropic_supports_effort': False,
    'anthropic_supports_xhigh_effort': False,
    'anthropic_supports_dynamic_filtering': False,
    'anthropic_disallows_budget_thinking': False,
    'anthropic_disallows_sampling_settings': False,
    'anthropic_default_code_execution_tool_version': '20250825',
    'anthropic_supported_code_execution_tool_versions': ('20250825',),
    'anthropic_supports_task_budgets': False,
    # GoogleModelProfile subclass defaults
    'google_supports_tool_combination': False,
    'google_supports_server_side_tool_invocations': False,
    'google_supported_mime_types_in_tool_returns': (),
    'google_supports_thinking_level': True,
    'google_supports_minimal_thinking_level': True,
    'google_supports_strict_tool_definition': False,
    # GrokModelProfile subclass defaults
    'grok_supports_builtin_tools': False,
    'grok_reasoning_efforts': frozenset(),
    # GroqModelProfile subclass defaults
    'groq_always_has_web_search_builtin_tool': False,
    # BedrockModelProfile subclass defaults
    'bedrock_supports_tool_choice': False,
    'bedrock_tool_result_format': 'text',
    'bedrock_send_back_thinking_parts': False,
    'bedrock_supports_prompt_caching': False,
    'bedrock_supports_tool_caching': False,
    'bedrock_supported_media_kinds_in_tool_returns': frozenset({'image'}),
    'bedrock_thinking_variant': None,
    'bedrock_supports_stop_sequences': True,
}


def _normalize(profile: Any) -> dict[str, Any]:
    """Reduce a `ModelProfile` `TypedDict` to a dict of non-default fields.

    Strips keys whose value matches `_CANONICAL_DEFAULTS`, so each snapshot
    shows only what the provider/gateway actually contributes.
    """
    return {k: v for k, v in profile.items() if k not in _CANONICAL_DEFAULTS or v != _CANONICAL_DEFAULTS[k]}


# =============================================================================
# Direct labs — single-layer profile functions (no gateway merging)
# =============================================================================


@pytest.mark.skipif(not anthropic_imports(), reason='anthropic not installed')
def test_anthropic_claude_sonnet_4_6():
    profile = AnthropicProvider.model_profile('claude-sonnet-4-6')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'json_schema_transformer': AnthropicJsonSchemaTransformer,
            'mimics_assistant_message_formatting': True,
            'drops_carried_thinking': True,
            'default_cache_retention': timedelta(seconds=300),
            'supports_thinking': True,
            'thinking_tags': ('<thinking>', '</thinking>'),
            'forced_tool_choice_disables_thinking': True,
            'anthropic_computer_tool_version': 'computer_20251124',
            'supported_native_tools': frozenset(
                {
                    AdvisorTool,
                    CodeExecutionTool,
                    ComputerTool,
                    MCPServerTool,
                    MemoryTool,
                    ToolSearchTool,
                    WebFetchTool,
                    WebSearchTool,
                }
            ),
            'anthropic_supports_adaptive_thinking': True,
            'anthropic_supports_max_effort': True,
            'anthropic_disallows_temperature_with_top_p': True,
            'anthropic_restricts_sampling_with_thinking': True,
            'anthropic_supports_dynamic_filtering': True,
            'anthropic_disables_thinking_with_between_tools': False,
            'anthropic_distrusts_system_after_tool_result': False,
            'needs_sealed_system_blocks': True,
            'anthropic_disallows_top_effort_when_thinking_disabled': False,
            'anthropic_supports_effort': True,
            'anthropic_default_code_execution_tool_version': '20260120',
            'anthropic_binds_thinking_blocks': False,
            'anthropic_max_output_tokens': 128000,
            'anthropic_rejects_max_tokens_beyond_context_window': False,
            'anthropic_supported_code_execution_tool_versions': ('20250825', '20260120'),
            'default_framing_announcement': 'always',
            'tool_deferral_mode': 'standalone',
            'supports_cache': True,
            'supported_cache_retentions': ('5m', '1h'),
            'anthropic_enforces_strict_schema_limits': True,
            'supports_compaction_on_demand': True,
            'compaction_instructions': 'replaces_prompt',
            'supports_auto_cache': True,
        }
    )


@pytest.mark.skipif(not anthropic_imports(), reason='anthropic not installed')
def test_anthropic_claude_opus_4_7():
    profile = AnthropicProvider.model_profile('claude-opus-4-7')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'json_schema_transformer': AnthropicJsonSchemaTransformer,
            'mimics_assistant_message_formatting': True,
            'drops_carried_thinking': True,
            'default_cache_retention': timedelta(seconds=300),
            'supports_thinking': True,
            'anthropic_supports_fast_speed': True,
            'thinking_tags': ('<thinking>', '</thinking>'),
            'forced_tool_choice_disables_thinking': True,
            'anthropic_computer_tool_version': 'computer_20251124',
            'supported_native_tools': frozenset(
                {
                    AdvisorTool,
                    CodeExecutionTool,
                    ComputerTool,
                    MCPServerTool,
                    MemoryTool,
                    ToolSearchTool,
                    WebFetchTool,
                    WebSearchTool,
                }
            ),
            'anthropic_supports_adaptive_thinking': True,
            'anthropic_supports_dynamic_filtering': True,
            'anthropic_supports_max_effort': True,
            'anthropic_supports_effort': True,
            'anthropic_supports_xhigh_effort': True,
            'anthropic_disallows_temperature_with_top_p': False,
            'anthropic_restricts_sampling_with_thinking': True,
            'anthropic_disallows_budget_thinking': True,
            'anthropic_disables_thinking_with_between_tools': False,
            'anthropic_distrusts_system_after_tool_result': False,
            'needs_sealed_system_blocks': False,
            'anthropic_disallows_top_effort_when_thinking_disabled': False,
            'anthropic_disallows_sampling_settings': True,
            'anthropic_default_code_execution_tool_version': '20260120',
            'anthropic_supported_code_execution_tool_versions': ('20250825', '20260120'),
            'anthropic_binds_thinking_blocks': False,
            'anthropic_max_output_tokens': 128000,
            'anthropic_rejects_max_tokens_beyond_context_window': False,
            'anthropic_supports_task_budgets': True,
            'tool_deferral_mode': 'standalone',
            'supports_cache': True,
            'supported_cache_retentions': ('5m', '1h'),
            'anthropic_enforces_strict_schema_limits': True,
            'supports_compaction_on_demand': True,
            'compaction_instructions': 'replaces_prompt',
            'supports_auto_cache': True,
        }
    )


@pytest.mark.skipif(not anthropic_imports(), reason='anthropic not installed')
def test_anthropic_claude_haiku_4_5():
    profile = AnthropicProvider.model_profile('claude-haiku-4-5')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'json_schema_transformer': AnthropicJsonSchemaTransformer,
            'mimics_assistant_message_formatting': True,
            'drops_carried_thinking': True,
            'default_cache_retention': timedelta(seconds=300),
            'supports_thinking': True,
            'thinking_tags': ('<thinking>', '</thinking>'),
            'anthropic_computer_tool_version': 'computer_20250124',
            'anthropic_supports_max_effort': True,
            'anthropic_disallows_temperature_with_top_p': True,
            'anthropic_restricts_sampling_with_thinking': True,
            'forced_tool_choice_disables_thinking': True,
            'anthropic_disables_thinking_with_between_tools': False,
            'anthropic_distrusts_system_after_tool_result': False,
            'needs_sealed_system_blocks': False,
            'anthropic_disallows_top_effort_when_thinking_disabled': False,
            'anthropic_binds_thinking_blocks': False,
            'anthropic_max_output_tokens': 64000,
            'anthropic_rejects_max_tokens_beyond_context_window': False,
            'supported_native_tools': frozenset(
                {
                    AdvisorTool,
                    CodeExecutionTool,
                    ComputerTool,
                    MCPServerTool,
                    MemoryTool,
                    ToolSearchTool,
                    WebFetchTool,
                    WebSearchTool,
                }
            ),
            'tool_deferral_mode': 'standalone',
            'supports_cache': True,
            'supported_cache_retentions': ('5m', '1h'),
            'anthropic_enforces_strict_schema_limits': True,
            'supports_compaction_on_demand': False,
            'supports_auto_cache': True,
        }
    )


@pytest.mark.skipif(not anthropic_imports(), reason='anthropic not installed')
def test_anthropic_claude_3_5_sonnet_legacy():
    """Older model — no structured output, no tool search."""
    profile = AnthropicProvider.model_profile('claude-3-5-sonnet-20240620')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': AnthropicJsonSchemaTransformer,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'supports_thinking': True,
            'mimics_assistant_message_formatting': True,
            'drops_carried_thinking': True,
            'default_cache_retention': timedelta(seconds=300),
            'thinking_tags': ('<thinking>', '</thinking>'),
            'anthropic_supports_max_effort': True,
            'anthropic_disallows_temperature_with_top_p': False,
            'anthropic_restricts_sampling_with_thinking': True,
            'forced_tool_choice_disables_thinking': True,
            'anthropic_disables_thinking_with_between_tools': False,
            'anthropic_distrusts_system_after_tool_result': False,
            'needs_sealed_system_blocks': False,
            'anthropic_disallows_top_effort_when_thinking_disabled': False,
            'anthropic_binds_thinking_blocks': False,
            'anthropic_max_output_tokens': None,
            'anthropic_rejects_max_tokens_beyond_context_window': True,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, MCPServerTool, MemoryTool, WebFetchTool, WebSearchTool}
            ),
            'supports_cache': True,
            'supported_cache_retentions': ('5m', '1h'),
            'anthropic_enforces_strict_schema_limits': True,
            'supports_compaction_on_demand': False,
            'supports_auto_cache': True,
            'deprecation': ModelDeprecation(
                source_url='https://platform.claude.com/docs/en/about-claude/model-deprecations#deprecation-history',
                retirement_date=date(2025, 10, 28),
                replacement='claude-sonnet-5-5',
            ),
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openai_gpt_5_4():
    profile = OpenAIProvider.model_profile('gpt-5.4')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_image_output': True,
            'json_schema_transformer': _OpenAIJsonSchemaTransformer,
            'supports_inline_system_prompts': True,
            'supports_thinking': True,
            'supported_native_tools': frozenset(
                {
                    CodeExecutionTool,
                    ComputerTool,
                    FileSearchTool,
                    ImageGenerationTool,
                    MCPServerTool,
                    ToolSearchTool,
                    WebSearchTool,
                }
            ),
            'openai_supports_encrypted_reasoning_content': True,
            'openai_supports_reasoning': True,
            'openai_responses_supports_reasoning_context': True,
            'openai_supports_reasoning_effort_none': True,
            'openai_supports_minimal_reasoning_effort': False,
            'openai_responses_compact_supports_conversation_fields': False,
            'openai_responses_supports_max_reasoning_effort': False,
            'delegates_unprompted': True,
            'reinterprets_malformed_inputs': True,
            'omits_handoff_evidence': True,
            'ignores_stated_runtime_constraints': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'openai_supports_phase': True,
            'tool_addition_mode': 'with_definitions',
            'tool_deferral_mode': 'with_tool_search',
            'supports_cache': False,
            'supports_audio_file_input': False,
            'openai_responses_supports_audio_input': False,
            'supported_cache_retentions': (),
            'openai_chat_supports_allowed_tools': True,
            'openai_supports_batch_api': True,
            'openai_responses_rejects_cut_off_reasoning': True,
            'openai_responses_rejects_cut_off_previous_response': True,
            'openai_responses_background_items_expire': True,
            'may_tokenize_special_tokens_in_content': False,
            'supports_compaction_on_demand': True,
            'compaction_instructions': 'system_prompt',
            'openai_chat_function_tools_require_reasoning_off': True,
            'rejects_unpaired_tool_calls': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize('model_name', ['gpt-5.4-nano', 'gpt-5.4-nano-2026-03-17'])
def test_openai_gpt_5_4_nano(model_name: str):
    """gpt-5.4-nano resolves gpt-5.4's profile minus native `tool_search`, which OpenAI rejects on it with a 400, and
    minus the native `computer` tool, which OpenAI doesn't offer on it.

    OpenAI has deprecated gpt-5.4-nano, and not gpt-5.4, so only gpt-5.4-nano's profile carries a `deprecation`.
    """
    expected = _normalize(OpenAIProvider.model_profile('gpt-5.4'))
    assert expected is not None
    expected['supported_native_tools'] -= {ToolSearchTool, ComputerTool}
    expected['deprecation'] = ModelDeprecation(
        source_url='https://developers.openai.com/api/docs/deprecations#2026-10-01-gpt-53-codex-gpt-51-gpt-54-nano',
        retirement_date=date(2027, 4, 1),
        replacement='gpt-6-luna',
    )
    assert _normalize(OpenAIProvider.model_profile(model_name)) == expected


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openai_gpt_5_6():
    """Not a VCR test: this pins the resolved GPT-5.6 profile against drift.

    GPT-5.6 reasons on by default at 'medium' (`thinking_enabled_by_default`) yet can be
    turned off via `effort='none'` (`openai_supports_reasoning_effort_none`), so it is NOT
    `thinking_always_enabled` (that flag is derived to False). `phase` is on (GPT-5.6 responses
    label messages with it) and native `tool_search` is on (verified live). Reasoning behavior
    verified against the Responses API.
    """

    profile = OpenAIProvider.model_profile('gpt-5.6-sol')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_image_output': True,
            'json_schema_transformer': _OpenAIJsonSchemaTransformer,
            'supports_inline_system_prompts': True,
            'supports_thinking': True,
            'supported_native_tools': frozenset(
                {
                    CodeExecutionTool,
                    ComputerTool,
                    FileSearchTool,
                    ImageGenerationTool,
                    MCPServerTool,
                    ToolSearchTool,
                    WebSearchTool,
                }
            ),
            'openai_supports_encrypted_reasoning_content': True,
            'openai_supports_reasoning': True,
            'thinking_enabled_by_default': True,
            'openai_supports_reasoning_effort_none': True,
            'openai_responses_supports_reasoning_context': True,
            'openai_responses_supports_reasoning_mode': True,
            'tool_addition_mode': 'with_definitions',
            'openai_supports_phase': True,
            'openai_responses_compact_supports_conversation_fields': False,
            'openai_responses_tool_choice_accepts_additional_tools': True,
            'delegates_unprompted': True,
            'reinterprets_malformed_inputs': True,
            'omits_handoff_evidence': True,
            'ignores_stated_runtime_constraints': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'openai_responses_supports_max_reasoning_effort': True,
            'openai_supports_prompt_cache_breakpoints': True,
            'tool_deferral_mode': 'with_tool_search',
            'openai_supports_minimal_reasoning_effort': False,
            'default_cache_retention': timedelta(seconds=1800),
            'supports_cache': True,
            'supports_audio_file_input': False,
            'openai_responses_supports_audio_input': False,
            'supported_cache_retentions': ('30m', '12h'),
            'openai_responses_supports_prompt_cache_diagnostics': True,
            'openai_chat_supports_allowed_tools': True,
            'openai_supports_batch_api': True,
            'openai_responses_rejects_cut_off_reasoning': True,
            'openai_responses_rejects_cut_off_previous_response': True,
            'openai_responses_background_items_expire': True,
            'may_tokenize_special_tokens_in_content': False,
            'supports_compaction_on_demand': True,
            'compaction_instructions': 'system_prompt',
            'openai_chat_function_tools_require_reasoning_off': True,
            'rejects_unpaired_tool_calls': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openai_gpt_6_astra():
    """Not a VCR test: this pins the resolved GPT-6 Astra profile against drift.

    Reasons by default with no `effort='none'`, supports `reasoning.mode` and
    `reasoning.context='all_turns'`, native `tool_search`, image generation, prompt cache
    breakpoints, and no `minimal` effort.
    """

    profile = OpenAIProvider.model_profile('gpt-6-astra')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_image_output': True,
            'json_schema_transformer': _OpenAIJsonSchemaTransformer,
            'supports_inline_system_prompts': True,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'supported_native_tools': frozenset(
                {
                    CodeExecutionTool,
                    ComputerTool,
                    FileSearchTool,
                    ImageGenerationTool,
                    MCPServerTool,
                    ToolSearchTool,
                    WebSearchTool,
                }
            ),
            'openai_supports_encrypted_reasoning_content': True,
            'openai_supports_reasoning': True,
            'thinking_enabled_by_default': True,
            'openai_responses_supports_reasoning_context': True,
            'openai_responses_supports_reasoning_mode': True,
            'tool_addition_mode': 'with_definitions',
            'openai_supports_phase': True,
            'openai_responses_tool_choice_accepts_additional_tools': True,
            'openai_responses_compact_supports_conversation_fields': False,
            'openai_responses_supports_max_reasoning_effort': True,
            'delegates_unprompted': True,
            'reinterprets_malformed_inputs': True,
            'omits_handoff_evidence': True,
            'ignores_stated_runtime_constraints': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'openai_supports_prompt_cache_breakpoints': True,
            'openai_reasoning_efforts': frozenset({'high', 'low', 'max', 'medium', 'xhigh'}),
            'tool_deferral_mode': 'with_tool_search',
            'openai_supports_minimal_reasoning_effort': False,
            'default_cache_retention': timedelta(seconds=1800),
            'supports_cache': True,
            'supports_audio_file_input': False,
            'openai_responses_supports_audio_input': False,
            'supported_cache_retentions': ('30m', '12h'),
            'openai_responses_supports_prompt_cache_diagnostics': True,
            'openai_chat_supports_allowed_tools': True,
            'supports_mid_conversation_effort': True,
            'openai_supports_batch_api': True,
            'openai_responses_rejects_cut_off_reasoning': True,
            'openai_responses_rejects_cut_off_previous_response': True,
            'openai_responses_background_items_expire': True,
            'may_tokenize_special_tokens_in_content': False,
            'supports_compaction_on_demand': True,
            'compaction_instructions': 'system_prompt',
            'openai_chat_function_tools_require_reasoning_off': True,
            'rejects_unpaired_tool_calls': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    'model_name',
    ['gpt-6-sol', 'gpt-6-luna', 'gpt-6-sol-2026-09-22', 'gpt-6-luna-2026-09-22'],
)
def test_openai_gpt_6_sol_luna(model_name: str):
    """Pin GPT-6 Sol/Luna capabilities for base names and future dated snapshots.

    They match GPT-5.6 Sol, plus the GPT-6 `configuration_update` item that changes effort mid-conversation.
    """

    profile = OpenAIProvider.model_profile(model_name)
    gpt_5_6 = _normalize(OpenAIProvider.model_profile('gpt-5.6-sol'))
    assert gpt_5_6 is not None
    assert _normalize(profile) == {
        **gpt_5_6,
        'supports_mid_conversation_effort': True,
    }


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    'model_name',
    [
        'openai/gpt-6-sol',
        'openai/gpt-6-sol-pro',
        'openai/gpt-6-sol-20260922',
        'openai/gpt-6-luna',
        'openai/gpt-6-luna-pro',
        'openai/gpt-6-luna-20260922',
    ],
)
def test_openrouter_gpt_6_sol_luna(model_name: str):
    """OpenRouter's published GPT-6 routes retain the OpenAI reasoning capabilities."""

    profile = OpenRouterProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('openai_supports_reasoning_effort_none') is True
    assert profile.get('openai_responses_supports_reasoning_mode') is True
    assert profile.get('openai_responses_supports_reasoning_context') is True


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize('model_name', ['gpt-6.1-sol', 'gpt-6.1-sol-2026-09-29'])
def test_openai_gpt_6_1_sol(model_name: str):
    """GPT-6.1 Sol resolves GPT-6 Astra's capabilities, not GPT-6 Sol's: it rejects `effort='none'`.

    It differs from GPT-6 Astra in its mid-conversation system prompts, sealed `<system>` blocks instead of the native
    role, and in leaving the compaction request's conversation fields for the host to decide.
    """

    profile = OpenAIProvider.model_profile(model_name)
    astra = _normalize(OpenAIProvider.model_profile('gpt-6-astra'))
    del astra['supports_inline_system_prompts']
    del astra['openai_responses_compact_supports_conversation_fields']
    assert _normalize(profile) == {**astra, 'needs_sealed_system_blocks': True}


@pytest.mark.skipif(not openai_imports() or not bedrock_imports(), reason='openai or bedrock not installed')
def test_gpt_6_1_sol_sealed_system_blocks_on_every_route():
    """Every route to GPT-6.1 Sol sends sealed `<system>` blocks instead of a native mid-conversation system role."""

    routes = {
        'openai': OpenAIProvider.model_profile('gpt-6.1-sol'),
        'openai pro': OpenAIProvider.model_profile('gpt-6.1-sol-pro'),
        'azure': AzureProvider.model_profile('gpt-6.1-sol'),
        'openai-codex': OpenAICodexProvider.model_profile('gpt-6.1-sol'),
        'chatgpt': OpenAIChatGPTProvider.model_profile('gpt-6.1-sol'),
        'openrouter': OpenRouterProvider.model_profile('openai/gpt-6.1-sol'),
        'vercel': VercelProvider.model_profile('openai/gpt-6.1-sol'),
        'litellm': LiteLLMProvider.model_profile('openai/gpt-6.1-sol'),
        'github-copilot': GitHubCopilotProvider.model_profile('gpt-6.1-sol'),
        'bedrock-mantle': BedrockMantleProvider.model_profile('openai.gpt-6.1-sol'),
        'bedrock converse': BedrockProvider.model_profile('openai.gpt-6.1-sol'),
    }
    assert {
        route: (
            profile.get('supports_inline_system_prompts', False) if profile else None,
            profile.get('needs_sealed_system_blocks', False) if profile else None,
        )
        for route, profile in routes.items()
    } == snapshot(
        {
            'openai': (False, True),
            'openai pro': (False, True),
            'azure': (False, True),
            'openai-codex': (False, True),
            'chatgpt': (False, True),
            'openrouter': (False, True),
            'vercel': (False, True),
            'litellm': (False, True),
            'github-copilot': (False, True),
            'bedrock-mantle': (False, True),
            'bedrock converse': (False, True),
        }
    )
    # The rest of the family keeps the native role.
    terra_profile = OpenAIProvider.model_profile('gpt-6.1-terra')
    assert terra_profile is not None and terra_profile.get('supports_inline_system_prompts') is True
    openrouter_sol_profile = OpenRouterProvider.model_profile('openai/gpt-6-sol')
    assert openrouter_sol_profile is not None and openrouter_sol_profile.get('supports_inline_system_prompts') is True


@pytest.mark.skipif(not openai_imports() or not bedrock_imports(), reason='openai or bedrock not installed')
def test_routes_that_opt_into_the_native_role_keep_gpt_oss_off_it():
    """OpenAI, Azure and Bedrock Mantle opt OpenAI models into the native role only where the model's profile allows it."""
    routes = {
        'openai': OpenAIProvider.model_profile('gpt-oss-120b'),
        'azure': AzureProvider.model_profile('gpt-oss-120b'),
        'bedrock-mantle': BedrockMantleProvider.model_profile('openai.gpt-oss-120b'),
    }
    assert {
        route: profile.get('supports_inline_system_prompts', False) if profile else None
        for route, profile in routes.items()
    } == snapshot({'openai': False, 'azure': False, 'bedrock-mantle': False})


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openai_gpt_6_1_terra():
    """Terra retains GPT-6 Luna's capabilities, including disabling reasoning and Responses-only max effort."""
    profile = OpenAIProvider.model_profile('gpt-6.1-terra')
    assert _normalize(profile) == _normalize(OpenAIProvider.model_profile('gpt-6-luna'))


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize('model_name', ['openai/gpt-6.1-sol', 'openai/gpt-6.1-sol-pro', 'openai/gpt-6.1-sol-20260929'])
def test_openrouter_gpt_6_1_sol(model_name: str):
    """OpenRouter's published GPT-6.1 Sol routes retain the OpenAI reasoning capabilities."""

    profile = OpenRouterProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('thinking_always_enabled') is True
    assert profile.get('openai_responses_supports_reasoning_mode') is True
    assert profile.get('openai_responses_supports_reasoning_context') is True


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize('model_name', ['gpt-6.2-sol', 'gpt-6.2-astra'])
def test_openai_gpt_6_2(model_name: str):
    """GPT-6.2 Sol and Astra resolve GPT-6 Astra's capabilities: neither accepts `effort='none'`.

    They also take the stable instructions as leading input messages, since they put the top-level field after it.
    """

    profile = OpenAIProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('openai_responses_stable_instructions_as_input') is True
    assert _normalize(profile) == _normalize(
        {**(OpenAIProvider.model_profile('gpt-6-astra') or {}), 'openai_responses_stable_instructions_as_input': True}
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openai_gpt_6_3_astra():
    """GPT-6.3 Astra resolves GPT-6.2 Astra's profile except `reasoning.mode`, which it rejects, and audio input on Responses."""

    profile = OpenAIProvider.model_profile('gpt-6.3-astra')
    assert profile is not None
    assert profile.get('openai_responses_stable_instructions_as_input') is True
    assert profile.get('openai_responses_supports_reasoning_mode') is False
    assert _normalize(profile) == _normalize(
        {
            **(OpenAIProvider.model_profile('gpt-6.2-astra') or {}),
            'openai_responses_supports_reasoning_mode': False,
            'openai_responses_supports_audio_input': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    ('model_name', 'expected'),
    [
        ('gpt-6.2-sol', True),
        ('gpt-6.2-astra', True),
        ('GPT-6.2-Sol', True),
        ('gpt-6-astra', False),
        ('gpt-6.1-sol', False),
    ],
)
def test_azure_gpt_6_2(model_name: str, expected: bool):
    """Azure OpenAI takes GPT-6.2's static instructions as leading input messages, as OpenAI does.

    Measured on a `gpt-6.2-sol` deployment: the top-level `instructions` cached nothing, leading messages did.
    The deployment name is the model name, matched case-insensitively.
    """
    profile = AzureProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('openai_responses_stable_instructions_as_input') is expected


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    'model_name', ['openai/gpt-6.2-sol', 'openai/gpt-6.2-sol-pro', 'openai/gpt-6.2-astra', 'openai/gpt-6.2-astra-pro']
)
def test_openrouter_gpt_6_2(model_name: str):
    """OpenRouter's published GPT-6.2 routes retain the OpenAI reasoning capabilities.

    OpenRouter accepted a mid-conversation `configuration_update` on both non-pro routes (probed live 2026-11-17).
    """

    profile = OpenRouterProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('thinking_always_enabled') is True
    assert profile.get('openai_responses_supports_reasoning_mode') is True
    assert profile.get('openai_responses_supports_reasoning_context') is True
    assert profile.get('supports_mid_conversation_effort') is not model_name.endswith('-pro')


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    ('provider', 'model_name'),
    [
        ('bedrock-mantle', 'openai.gpt-6.2-sol'),
        ('openrouter', 'openai/gpt-6.2-sol'),
        ('vercel', 'openai/gpt-6.2-sol'),
    ],
)
def test_gpt_6_2_stable_instructions_as_input_off_beyond_openai_and_azure(provider: str, model_name: str):
    """Providers other than OpenAI's own API and Azure don't set GPT-6.2's leading-input instructions flag.

    `test_openai_gpt_6_2` and `test_azure_gpt_6_2` pin the flag where the uncached top-level field was measured.
    Other providers serving the same model keep the instructions in the top-level field until measured there.

    Not a VCR test: this validates local provider-profile capability resolution.
    """
    provider_class = {
        'bedrock-mantle': BedrockMantleProvider,
        'openrouter': OpenRouterProvider,
        'vercel': VercelProvider,
    }[provider]
    profile = provider_class.model_profile(model_name)
    assert profile is not None
    assert profile.get('openai_responses_stable_instructions_as_input', False) is False


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize('model_name', ['gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-5.6-luna', 'gpt-6-astra'])
def test_openai_gpt_5_6_reasoning_mode(model_name: str):
    """Not a VCR test: this validates local provider-profile capability resolution."""

    profile = OpenAIProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('openai_responses_supports_reasoning_mode') is True


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    'model_name',
    ['openai/gpt-5.6-sol', 'openai/gpt-5.6-terra', 'openai/gpt-5.6-luna', 'openai/gpt-6-astra'],
)
def test_openrouter_openai_gpt_5_6_reasoning_mode(model_name: str):
    """Not a VCR test: this validates local provider-profile capability resolution."""

    profile = OpenRouterProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('openai_responses_supports_reasoning_mode') is True


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize('model_name', ['gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-5.6-luna', 'gpt-6-astra'])
def test_azure_gpt_5_6_reasoning_mode(model_name: str):
    """Not a VCR test: this validates local provider-profile capability resolution."""
    profile = AzureProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('openai_responses_supports_reasoning_mode') is True


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize('model_name', ['gpt-5.4', 'gpt-5.5', 'gpt-5.6-sol', 'gpt-6-astra'])
def test_openai_gpt_5_reasoning_context(model_name: str):
    """Not a VCR test: this validates local provider-profile capability resolution."""
    profile = OpenAIProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('openai_responses_supports_reasoning_context') is True


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize('model_name', ['openai/gpt-5.4', 'openai/gpt-5.5', 'openai/gpt-5.6-sol', 'openai/gpt-6-astra'])
def test_openrouter_openai_gpt_5_reasoning_context(model_name: str):
    """Not a VCR test: this validates local provider-profile capability resolution."""
    profile = OpenRouterProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('openai_responses_supports_reasoning_context') is True


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize('model_name', ['gpt-5.4', 'gpt-5.5', 'gpt-5.6-sol', 'gpt-6-astra'])
def test_azure_gpt_5_reasoning_context(model_name: str):
    """Not a VCR test: this validates local provider-profile capability resolution."""
    profile = AzureProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('openai_responses_supports_reasoning_context') is True


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openai_gpt_4o():
    profile = OpenAIProvider.model_profile('gpt-4o')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_image_output': True,
            'json_schema_transformer': _OpenAIJsonSchemaTransformer,
            'supports_inline_system_prompts': True,
            'openai_responses_compact_supports_conversation_fields': False,
            'openai_responses_supports_max_reasoning_effort': False,
            'delegates_unprompted': True,
            'reinterprets_malformed_inputs': True,
            'omits_handoff_evidence': True,
            'ignores_stated_runtime_constraints': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
            ),
            'tool_addition_mode': 'with_definitions',
            'tool_deferral_mode': 'with_tool_search',
            'supports_cache': False,
            'supports_audio_file_input': False,
            'openai_responses_supports_audio_input': False,
            'supported_cache_retentions': (),
            'openai_chat_supports_allowed_tools': True,
            'openai_responses_rejects_cut_off_reasoning': True,
            'openai_responses_rejects_cut_off_previous_response': True,
            'openai_responses_background_items_expire': True,
            'openai_supports_batch_api': True,
            'may_tokenize_special_tokens_in_content': False,
            'supports_compaction_on_demand': True,
            'compaction_instructions': 'system_prompt',
            'rejects_unpaired_tool_calls': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openai_o3_mini():
    profile = OpenAIProvider.model_profile('o3-mini')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_image_output': True,
            'json_schema_transformer': _OpenAIJsonSchemaTransformer,
            'supports_inline_system_prompts': True,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
            ),
            'openai_supports_encrypted_reasoning_content': True,
            'thinking_enabled_by_default': True,
            'openai_supports_minimal_reasoning_effort': False,
            'openai_responses_supports_max_reasoning_effort': False,
            'openai_responses_compact_supports_conversation_fields': False,
            'openai_supports_reasoning': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'openai_reasoning_efforts': frozenset({'high', 'low', 'medium'}),
            'tool_addition_mode': 'with_definitions',
            'tool_deferral_mode': 'with_tool_search',
            'supports_cache': False,
            'supports_audio_file_input': False,
            'openai_responses_supports_audio_input': False,
            'supported_cache_retentions': (),
            'openai_chat_supports_allowed_tools': True,
            'openai_responses_rejects_cut_off_reasoning': True,
            'openai_responses_rejects_cut_off_previous_response': True,
            'openai_responses_background_items_expire': True,
            'openai_supports_batch_api': True,
            'may_tokenize_special_tokens_in_content': False,
            'supports_compaction_on_demand': True,
            'compaction_instructions': 'system_prompt',
            'rejects_unpaired_tool_calls': True,
            'deprecation': ModelDeprecation(
                source_url='https://developers.openai.com/api/docs/deprecations#2026-04-22-legacy-gpt-model-snapshots',
                retirement_date=date(2026, 10, 23),
                replacement='gpt-5.6-sol',
            ),
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openai_codex_gpt_5_6():
    """The Codex subscription backend: the first-party OpenAI profile plus the narrower wire dialect."""

    profile = OpenAICodexProvider.model_profile('gpt-5.6-luna')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_image_output': True,
            'supports_inline_system_prompts': True,
            'supports_thinking': True,
            'openai_supports_encrypted_reasoning_content': True,
            'openai_supports_reasoning': True,
            'thinking_enabled_by_default': True,
            'openai_supports_reasoning_effort_none': True,
            'openai_responses_supports_reasoning_mode': True,
            'openai_responses_supports_reasoning_context': True,
            'openai_supports_phase': True,
            'openai_supports_minimal_reasoning_effort': False,
            'openai_responses_compact_supports_conversation_fields': False,
            'openai_responses_tool_choice_accepts_additional_tools': True,
            'delegates_unprompted': True,
            'reinterprets_malformed_inputs': True,
            'omits_handoff_evidence': True,
            'ignores_stated_runtime_constraints': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'openai_responses_supports_max_reasoning_effort': False,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, ToolSearchTool, WebSearchTool}
            ),
            'tool_addition_mode': 'with_definitions',
            'openai_unsupported_model_settings': ('max_tokens', 'temperature', 'top_p'),
            'default_cache_retention': timedelta(seconds=1800),
            'supports_audio_file_input': False,
            'openai_responses_supports_audio_input': False,
            'supports_cache': False,
            'supported_cache_retentions': (),
            'openai_chat_supports_allowed_tools': True,
            'openai_supports_batch_api': False,
            'openai_responses_rejects_cut_off_reasoning': True,
            'openai_responses_background_items_expire': True,
            'may_tokenize_special_tokens_in_content': False,
            'supports_compaction_on_demand': False,
            'compaction_instructions': 'system_prompt',
            'openai_responses_requires_streaming': True,
            'openai_responses_requires_store_false': True,
            'openai_supports_input_token_counting': False,
            'tool_deferral_mode': 'with_tool_search',
            'openai_chat_function_tools_require_reasoning_off': True,
            'rejects_unpaired_tool_calls': True,
        }
    )


@pytest.mark.skipif(not google_imports(), reason='google not installed')
def test_google_gemini_3_pro():
    profile = GoogleProvider.model_profile('gemini-3.0-pro')
    assert _normalize(profile) == snapshot(
        {
            'supports_tool_return_schema': True,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'json_schema_transformer': GoogleJsonSchemaTransformer,
            'supports_video_input': True,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'thinking_enabled_by_default': True,
            'google_supports_tool_combination': True,
            'google_supports_server_side_tool_invocations': True,
            'google_supported_mime_types_in_tool_returns': (
                'image/png',
                'image/jpeg',
                'image/webp',
                'application/pdf',
                'text/plain',
            ),
            'google_supports_strict_tool_definition': True,
            'google_web_search_billed_per_prompt': False,
            'google_supports_penalties': True,
            'google_supports_computer_use': False,
            'supported_image_media_types': frozenset(
                {
                    'image/avif',
                    'image/bmp',
                    'image/gif',
                    'image/heic',
                    'image/heif',
                    'image/jpeg',
                    'image/png',
                    'image/tiff',
                    'image/webp',
                }
            ),
        }
    )


@pytest.mark.skipif(not google_imports(), reason='google not installed')
def test_google_gemini_2_5_flash():
    profile = GoogleProvider.model_profile('gemini-2.5-flash')
    assert _normalize(profile) == snapshot(
        {
            'supports_tool_return_schema': True,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'json_schema_transformer': GoogleJsonSchemaTransformer,
            'supports_video_input': True,
            'supports_thinking': True,
            'thinking_enabled_by_default': True,
            'google_supports_thinking_level': False,
            'google_supports_strict_tool_definition': True,
            'google_web_search_billed_per_prompt': True,
            'google_supports_penalties': True,
            'google_supports_computer_use': False,
            'supported_image_media_types': frozenset(
                {
                    'image/avif',
                    'image/bmp',
                    'image/gif',
                    'image/heic',
                    'image/heif',
                    'image/jpeg',
                    'image/png',
                    'image/webp',
                }
            ),
            'supported_document_media_types': frozenset(
                {
                    'application/pdf',
                    'application/vnd.openxmlformats-officedocument.presentationml.presentation',
                    'text/csv',
                    'text/html',
                    'text/markdown',
                    'text/plain',
                }
            ),
        }
    )


@pytest.mark.skipif(not google_imports(), reason='google not installed')
def test_google_gemini_2_5_flash_image():
    # Unlike the other 2.5 models, `gemini-2.5-flash-image` doesn't think: both APIs reject a thinking config.
    profile = GoogleProvider.model_profile('gemini-2.5-flash-image')
    assert profile is not None
    assert profile.get('supports_thinking') is False
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': GoogleJsonSchemaTransformer,
            'supports_image_output': True,
            'supports_tools': False,
            'supports_video_input': False,
            'google_supports_thinking_level': False,
            'google_web_search_billed_per_prompt': True,
            'google_supports_penalties': True,
            'google_supports_computer_use': False,
            'supported_image_media_types': frozenset(
                {
                    'image/avif',
                    'image/bmp',
                    'image/gif',
                    'image/heic',
                    'image/heif',
                    'image/jpeg',
                    'image/png',
                    'image/webp',
                }
            ),
            'supported_document_media_types': frozenset(
                {
                    'application/pdf',
                    'application/vnd.openxmlformats-officedocument.presentationml.presentation',
                    'text/csv',
                    'text/html',
                    'text/markdown',
                    'text/plain',
                }
            ),
        }
    )


@pytest.mark.skipif(not google_imports(), reason='google not installed')
def test_google_gemini_3_pro_image_strict_tool_definition():
    # `gemini-3-pro-image` is both a thinking and an image model, so the `not is_image_model` term in the
    # profile's strict-support guard is load-bearing: it flips the flag from True back to False. The
    # explicit assert (a snapshot would strip the default `False`) guards against a silent inversion.
    profile = GoogleProvider.model_profile('gemini-3-pro-image')
    assert profile is not None
    assert profile.get('supports_thinking') is True
    assert profile.get('google_supports_strict_tool_definition') is False


@pytest.mark.skipif(not google_imports(), reason='google not installed')
def test_google_gemini_3_7_flash_thinking_levels():
    # The level set must survive the provider `model_profile()` path, not just `google_model_profile()`.
    profile = GoogleProvider.model_profile('gemini-3.7-flash')
    assert profile is not None
    assert profile.get('google_thinking_levels') == frozenset(('LOW', 'MEDIUM', 'HIGH'))
    assert _normalize(profile) == snapshot(
        {
            'google_supported_mime_types_in_tool_returns': (
                'image/png',
                'image/jpeg',
                'image/webp',
                'application/pdf',
                'text/plain',
            ),
            'google_supports_minimal_thinking_level': False,
            'google_supports_server_side_tool_invocations': True,
            'google_supports_strict_tool_definition': True,
            'supports_video_input': True,
            'google_supports_tool_combination': True,
            'thinking_enabled_by_default': True,
            'google_thinking_levels': frozenset(('LOW', 'MEDIUM', 'HIGH')),
            'json_schema_transformer': GoogleJsonSchemaTransformer,
            'supports_json_object_output': True,
            'supports_json_schema_output': True,
            'supports_thinking': True,
            'google_web_search_billed_per_prompt': False,
            'google_supports_penalties': False,
            'google_supports_computer_use': False,
            'google_ignores_sampling_params': True,
            'supports_tool_return_schema': True,
            'supported_image_media_types': frozenset(
                {
                    'image/avif',
                    'image/bmp',
                    'image/gif',
                    'image/heic',
                    'image/heif',
                    'image/jpeg',
                    'image/png',
                    'image/tiff',
                    'image/webp',
                }
            ),
        }
    )


@pytest.mark.skipif(not xai_imports(), reason='xai not installed')
def test_xai_grok_4():
    profile = XaiProvider.model_profile('grok-4')
    assert _normalize(profile) == snapshot(
        {
            'supported_image_media_types': frozenset(
                {'image/jpeg', 'image/png', 'image/vnd.microsoft.icon', 'image/webp', 'image/x-icon'}
            ),
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'grok_supports_builtin_tools': True,
            'grok_supports_stop_sequences': False,
        }
    )


@pytest.mark.skipif(not xai_imports(), reason='xai not installed')
def test_xai_grok_3_mini():
    profile = XaiProvider.model_profile('grok-3-mini')
    assert _normalize(profile) == snapshot(
        {
            'supported_image_media_types': frozenset(
                {'image/jpeg', 'image/png', 'image/vnd.microsoft.icon', 'image/webp', 'image/x-icon'}
            ),
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_thinking': True,
            'grok_reasoning_efforts': frozenset({'high', 'low', 'none'}),
            'grok_supports_stop_sequences': False,
            'supported_native_tools': frozenset(),
            'thinking_enabled_by_default': True,
        }
    )


@pytest.mark.skipif(not xai_imports(), reason='xai not installed')
def test_xai_grok_4_7():
    profile = XaiProvider.model_profile('grok-4.7')
    assert _normalize(profile) == snapshot(
        {
            'supported_image_media_types': frozenset(
                {'image/jpeg', 'image/png', 'image/vnd.microsoft.icon', 'image/webp', 'image/x-icon'}
            ),
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'grok_supports_builtin_tools': True,
            'grok_reasoning_efforts': frozenset({'high', 'low', 'medium'}),
            'grok_supports_stop_sequences': False,
            'grok_default_effort_omitted': True,
            'needs_sealed_system_blocks': True,
        }
    )


@pytest.mark.skipif(not mistral_imports(), reason='mistral not installed')
def test_mistral_mistral_large():
    """`mistral-large-latest` points at Large 4, which always reasons and takes graded efforts."""
    profile = MistralProvider.model_profile('mistral-large-latest')
    assert _normalize(profile) == snapshot(
        {
            'tool_call_id_length': 9,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'mistral_reasoning_efforts': frozenset({'low', 'medium', 'high'}),
            'supports_inline_system_prompts': True,
        }
    )


@pytest.mark.skipif(not mistral_imports(), reason='mistral not installed')
def test_mistral_small_latest():
    """Small 4 / Medium 3.5 advertise adjustable (opt-in) reasoning, unlike always-on magistral."""
    profile = MistralProvider.model_profile('mistral-small-latest')
    assert _normalize(profile) == snapshot(
        {
            'tool_call_id_length': 9,
            'supports_thinking': True,
            'supports_inline_system_prompts': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_gateway_zai_glm_5_3_inline_defs():
    """GLM-5.3 gateway routes add only the inline-defs schema transformer, not Z.AI's native thinking settings."""
    expected = snapshot(
        {'json_schema_transformer': InlineDefsJsonSchemaTransformer, 'may_tokenize_special_tokens_in_content': True}
    )
    assert _normalize(TogetherProvider.model_profile('zai-org/GLM-5.3')) == expected
    assert _normalize(NebiusProvider.model_profile('zai-org/GLM-5.3')) == expected
    assert _normalize(VercelProvider.model_profile('zai/glm-5.3')) == expected
    assert _normalize(LiteLLMProvider.model_profile('zai-org/GLM-5.3')) == expected
    assert _normalize(OpenAICompatibleProvider.model_profile('zai-org/GLM-5.3')) == expected

    fireworks_expected = snapshot(
        {'json_schema_transformer': InlineDefsJsonSchemaTransformer, 'supports_json_schema_output': True}
    )
    assert _normalize(FireworksProvider.model_profile('accounts/fireworks/models/glm-5p3')) == fireworks_expected
    assert _normalize(FireworksProvider.model_profile('accounts/fireworks/routers/glm-5p3-fast')) == fireworks_expected

    assert _normalize(OllamaProvider.model_profile('glm-5.3')) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'openai_chat_thinking_field': 'reasoning',
            'openai_supports_strict_tool_definition': False,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'may_tokenize_special_tokens_in_content': True,
            'openai_chat_supports_max_completion_tokens': False,
        }
    )


@pytest.mark.skipif(not openai_imports() or not huggingface_imports(), reason='openai or huggingface not installed')
def test_gateway_gpt_oss_inline_defs():
    """Every gateway gives gpt-oss the inline-defs schema transformer: Together through the shared family map, the rest on their own."""
    assert _normalize(TogetherProvider.model_profile('openai/gpt-oss-120b')) == snapshot(
        {
            'json_schema_transformer': _GptOssJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
            ),
            'openai_responses_compact_supports_conversation_fields': False,
            'default_framing_announcement': 'always',
            'openai_chat_supports_multiple_system_messages': False,
            'supports_forced_tool_choice': False,
            'ignore_streamed_leading_whitespace': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )
    assert _normalize(FireworksProvider.model_profile('accounts/fireworks/models/gpt-oss-120b')) == snapshot(
        {'json_schema_transformer': _GptOssJsonSchemaTransformer, 'supports_json_schema_output': True}
    )
    assert _normalize(SambaNovaProvider.model_profile('gpt-oss-120b')) == snapshot(
        {
            'json_schema_transformer': _GptOssJsonSchemaTransformer,
            'openai_supports_strict_tool_definition': False,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )
    assert _normalize(HuggingFaceProvider.model_profile('openai/gpt-oss-120b')) == snapshot(
        {
            'json_schema_transformer': _GptOssInlineDefsJsonSchemaTransformer,
            'may_tokenize_special_tokens_in_content': True,
        }
    )

    # The `gateway/doubleword` route layers the shared family profile over `OpenAIProvider`'s.
    doubleword = gateway_provider('doubleword', api_key='paig_test', base_url='https://gateway.example')
    assert _normalize(doubleword.model_profile('openai/gpt-oss-120b')) == snapshot(
        {
            'json_schema_transformer': _GptOssJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
            ),
            'openai_responses_compact_supports_conversation_fields': False,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'tool_addition_mode': 'with_definitions',
            'tool_deferral_mode': 'with_tool_search',
            'supports_cache': False,
            'supported_cache_retentions': (),
            'supports_audio_file_input': False,
            'openai_responses_supports_audio_input': False,
            'openai_responses_supports_max_reasoning_effort': False,
            'openai_chat_supports_allowed_tools': True,
            'openai_responses_rejects_cut_off_reasoning': True,
            'openai_responses_background_items_expire': True,
            'openai_supports_batch_api': True,
            'supports_compaction_on_demand': True,
            'compaction_instructions': 'system_prompt',
            'rejects_unpaired_tool_calls': True,
            'may_tokenize_special_tokens_in_content': True,
            'default_framing_announcement': 'always',
            'openai_chat_supports_multiple_system_messages': False,
            'supports_forced_tool_choice': False,
            'ignore_streamed_leading_whitespace': True,
        }
    )

    # Other OpenAI ids keep each gateway's defaults.
    assert _normalize(TogetherProvider.model_profile('openai/whisper-large-v3')) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'may_tokenize_special_tokens_in_content': True,
        }
    )
    assert HuggingFaceProvider.model_profile('openai/whisper-large-v3') == snapshot(
        {'may_tokenize_special_tokens_in_content': True}
    )


@pytest.mark.skipif(not bedrock_imports() or not huggingface_imports(), reason='bedrock or huggingface not installed')
def test_gpt_oss_inline_defs_without_openai_rewrite():
    """Bedrock Converse and Hugging Face only inline gpt-oss `$defs`, and keep a schema whose `$ref` they can't reach.

    The inliner doesn't walk under a `type` list, so inlining such a schema would leave its `$ref` pointing at a
    dropped definition. A recursive schema's root goes under `$defs` by its `title`, and the root `$ref` names it as
    written, a `%` included, so the schema stays reachable and is inlined.
    """
    nested: dict[str, Any] = {
        'type': 'object',
        'properties': {'home': {'$ref': '#/$defs/Address'}},
        '$defs': {'Address': {'type': 'object', 'properties': {'city': {'type': 'string'}}}},
    }
    unreachable: dict[str, Any] = {
        'type': 'object',
        'properties': {'x': {'type': ['object', 'null'], 'properties': {'v': {'$ref': '#/$defs/Value'}}}},
        '$defs': {'Value': {'type': 'object', 'properties': {'a': {'type': 'string'}}}},
    }
    percent_title: dict[str, Any] = {
        'title': '10%Cash',
        'type': 'object',
        'properties': {'home': {'$ref': '#/$defs/Address'}, 'node': {'$ref': '#/$defs/Node'}},
        '$defs': {
            'Address': {'type': 'object', 'properties': {'city': {'type': 'string'}}},
            'Node': {
                'type': 'object',
                'properties': {'children': {'type': 'array', 'items': {'$ref': '#/$defs/Node'}}},
            },
        },
    }
    literal_percent_beside_recursive: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'x': {'$ref': '#/$defs/aAb'},
            'y': {'not': {'$ref': '#/$defs/a%41b'}},
        },
        '$defs': {
            'a%41b': {'type': 'string'},
            'aAb': {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/aAb'}}},
        },
    }
    unreachable_literal_percent: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'x': {'$ref': '#/$defs/aAb'},
            'y': {'type': ['object', 'null'], 'properties': {'f': {'$ref': '#/$defs/a%41b'}}},
        },
        '$defs': {
            'a%41b': {'type': 'string'},
            'aAb': {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/aAb'}}},
        },
    }
    for profile in (
        BedrockProvider.model_profile('openai.gpt-oss-120b-1:0'),
        HuggingFaceProvider.model_profile('openai/gpt-oss-120b'),
    ):
        assert profile is not None
        transformer = profile.get('json_schema_transformer')
        assert transformer is not None
        assert transformer(nested).walk() == snapshot(
            {'type': 'object', 'properties': {'home': {'type': 'object', 'properties': {'city': {'type': 'string'}}}}}
        )
        assert transformer(unreachable).walk() == unreachable
        assert transformer(percent_title).walk() == snapshot(
            {
                '$defs': {
                    'Node': {
                        'type': 'object',
                        'properties': {'children': {'type': 'array', 'items': {'$ref': '#/$defs/Node'}}},
                    },
                    '10%Cash': {
                        'title': '10%Cash',
                        'type': 'object',
                        'properties': {
                            'home': {'type': 'object', 'properties': {'city': {'type': 'string'}}},
                            'node': {
                                'type': 'object',
                                'properties': {'children': {'type': 'array', 'items': {'$ref': '#/$defs/Node'}}},
                            },
                        },
                    },
                },
                '$ref': '#/$defs/10%Cash',
            }
        )
        # The unwalked `$ref` to the literal `a%41b` definition keeps its target, as before percent-decoding: the
        # recursive `aAb` it also decodes to is a different definition.
        assert transformer(literal_percent_beside_recursive).walk() == snapshot(
            {
                '$defs': {
                    'aAb': {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/aAb'}}},
                    'root': {
                        'type': 'object',
                        'properties': {
                            'x': {'type': 'object', 'properties': {'next': {'$ref': '#/$defs/aAb'}}},
                            'y': {'not': {'type': 'string'}},
                        },
                    },
                },
                '$ref': '#/$defs/root',
            }
        )
        # A `$ref` under a `type` list that names a literal `%XX` definition also keeps the schema as written.
        assert transformer(unreachable_literal_percent).walk() == unreachable_literal_percent


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_gpt_oss_strict_untyped_array_behind_percent_encoded_ref():
    """A percent-encoded `$ref` to an untyped array gets the same strict rejection as the name as written.

    Before percent-decoding the encoded spelling raised `Could not find $ref definition`; now that it resolves,
    strict mode rejects the array it points at, exactly as it rejects the raw spelling.

    Unit test: strict mode rejects the schema while the transformer walks it, before any request is built, so no
    recorded exchange is involved.
    """
    for ref in ('#/$defs/a%20b', '#/$defs/a b'):
        schema: dict[str, Any] = {
            'type': 'object',
            'properties': {'y': {'$ref': ref}},
            '$defs': {'a b': {'type': 'array'}},
        }
        with pytest.raises(UserError, match='OpenAI strict mode requires array items to have a type'):
            _GptOssJsonSchemaTransformer(schema, strict=True).walk()


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_gateway_zai_glm_other_versions_unchanged():
    """GLM ids other than GLM-5.3 keep each gateway's default profile."""
    assert _normalize(TogetherProvider.model_profile('zai-org/GLM-4.6')) == snapshot(
        {'json_schema_transformer': OpenAIJsonSchemaTransformer, 'may_tokenize_special_tokens_in_content': True}
    )
    assert _normalize(NebiusProvider.model_profile('zai-org/GLM-4.7')) == snapshot(
        {'json_schema_transformer': OpenAIJsonSchemaTransformer, 'may_tokenize_special_tokens_in_content': True}
    )
    assert _normalize(VercelProvider.model_profile('zai/glm-5')) == snapshot(
        {'json_schema_transformer': OpenAIJsonSchemaTransformer, 'may_tokenize_special_tokens_in_content': True}
    )
    # Like any other name without a vendor profile.
    assert OpenAICompatibleProvider.model_profile('zai-org/GLM-4.6') == OpenAICompatibleProvider.model_profile(
        'GLM-4.6'
    )
    assert _normalize(OllamaProvider.model_profile('glm-4.7')) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'openai_chat_thinking_field': 'reasoning',
            'openai_supports_strict_tool_definition': False,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'may_tokenize_special_tokens_in_content': True,
            'openai_chat_supports_max_completion_tokens': False,
        }
    )
    assert _normalize(FireworksProvider.model_profile('accounts/fireworks/models/glm-4p6')) == snapshot(
        {'json_schema_transformer': OpenAIJsonSchemaTransformer, 'supports_json_schema_output': True}
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_cerebras_zai_glm_5_3_inline_defs():
    """Cerebras's `zai-glm-5.3` gets only the inline-defs schema transformer on top of its own reasoning settings."""
    assert _normalize(CerebrasProvider.model_profile('zai-glm-5.3')) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'openai_unsupported_model_settings': ('logit_bias',),
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'openai_chat_send_back_thinking_parts': 'tags',
            'openai_reasoning_efforts': frozenset({'high', 'low', 'max'}),
            'openai_chat_supports_max_reasoning_effort': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )
    assert _normalize(CerebrasProvider.model_profile('zai-glm-4.7')) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'openai_unsupported_model_settings': ('logit_bias',),
            'supports_thinking': True,
            'openai_chat_send_back_thinking_parts': 'tags',
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not huggingface_imports(), reason='huggingface not installed')
def test_huggingface_zai_glm_5_3_inline_defs():
    """`zai-org/GLM-5.3` on Hugging Face gets the inline-defs schema transformer; other GLM ids only the route flag."""
    assert _normalize(HuggingFaceProvider.model_profile('zai-org/GLM-5.3')) == snapshot(
        {'json_schema_transformer': InlineDefsJsonSchemaTransformer, 'may_tokenize_special_tokens_in_content': True}
    )
    assert HuggingFaceProvider.model_profile('zai-org/GLM-4.6') == {'may_tokenize_special_tokens_in_content': True}


@pytest.mark.skipif(not mistral_imports(), reason='mistral not installed')
def test_mistral_zai_glm_5_3_flash_inline_defs():
    """The `zai-glm-5-3` family match covers Flash with inline-defs transformation; unrelated ids are untouched.

    Only GLM-5.3 itself is text-only on Mistral's API; Flash reads images. Both always reason and take
    `'low'`/`'high'` efforts.
    """
    assert _normalize(MistralProvider.model_profile('zai-glm-5-3')) == snapshot(
        {
            'tool_call_id_length': 9,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'mistral_reasoning_efforts': frozenset({'low', 'high'}),
            'supports_image_input': False,
            'supports_inline_system_prompts': True,
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
        }
    )
    assert _normalize(MistralProvider.model_profile('zai-glm-5-3-flash')) == snapshot(
        {
            'tool_call_id_length': 9,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'mistral_reasoning_efforts': frozenset({'low', 'high'}),
            'supports_inline_system_prompts': True,
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
        }
    )
    assert _normalize(MistralProvider.model_profile('zai-glm-5-30')) == snapshot(
        {
            'tool_call_id_length': 9,
            'supports_inline_system_prompts': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_gateway_zai_glm_5_3_model_level_profile():
    """A model-level `.profile` picks up the GLM-5.3 schema transformer through its gateway provider."""
    model = OpenAIChatModel('zai-org/GLM-5.3', provider=TogetherProvider(api_key='test'))
    assert model.profile.get('json_schema_transformer') is InlineDefsJsonSchemaTransformer


@pytest.mark.skipif(not cohere_imports(), reason='cohere not installed')
def test_cohere_command_r_plus():
    profile = CohereProvider.model_profile('command-r-plus')
    assert _normalize(profile) == snapshot({'supports_inline_system_prompts': True})


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_deepseek_provider_deepseek_chat():
    """DeepSeek's own provider (OpenAI-compat) — three-layer merge."""

    profile = DeepSeekProvider.model_profile('deepseek-chat')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_object_output': True,
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'openai_chat_thinking_field': 'reasoning_content',
            'openai_chat_send_back_thinking_parts': 'field',
            'openai_chat_thinking_requires_field_on_tool_calls': True,
            'openai_responses_supports_interleaved_function_calls': False,
            'openai_responses_supports_json_schema_output': True,
            'openai_chat_supports_max_reasoning_effort': False,
            'openai_chat_supports_max_completion_tokens': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_deepseek_provider_deepseek_reasoner():
    """`deepseek-reasoner` overrides `supports_forced_tool_choice=False`."""

    profile = DeepSeekProvider.model_profile('deepseek-reasoner')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_object_output': True,
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'ignore_streamed_leading_whitespace': True,
            'openai_chat_thinking_field': 'reasoning_content',
            'openai_chat_send_back_thinking_parts': 'field',
            'openai_chat_thinking_requires_field_on_tool_calls': True,
            'openai_responses_supports_interleaved_function_calls': False,
            'supports_forced_tool_choice': False,
            'thinking_enabled_by_default': True,
            'openai_responses_supports_json_schema_output': True,
            'openai_chat_supports_max_reasoning_effort': False,
            'openai_chat_supports_max_completion_tokens': False,
        }
    )


# =============================================================================
# Bedrock — cross-provider routing (Anthropic, Mistral, Amazon, Cohere, Meta,
# DeepSeek, OpenAI, Qwen). Highest-risk migration surface.
# =============================================================================


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_anthropic_claude_sonnet_4_5():
    """Anthropic via Bedrock: upstream Anthropic profile + Bedrock overrides (notably `supports_json_schema_output=False`)."""
    profile = BedrockProvider.model_profile('anthropic.claude-sonnet-4-5-20250929-v1:0')
    assert _normalize(profile) == snapshot(
        {
            'supports_thinking': True,
            'thinking_tags': ('<thinking>', '</thinking>'),
            'anthropic_default_code_execution_tool_version': '20260120',
            'anthropic_supported_code_execution_tool_versions': ('20250825', '20260120'),
            'supports_cache': True,
            'supported_cache_retentions': ('5m', '1h'),
            'supported_native_tools': frozenset(),
            'bedrock_tool_result_colocatable_content': frozenset({'image', 'text'}),
            'bedrock_supports_leading_assistant_message': True,
            'bedrock_supports_citations': True,
            'bedrock_supports_tool_choice': True,
            'bedrock_supports_adaptive_thinking': False,
            'bedrock_supports_effort': False,
            'bedrock_top_k_variant': 'anthropic',
            'bedrock_tool_choice_none_variant': 'anthropic',
            'bedrock_document_cache_point_variant': 'anthropic',
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'bedrock_send_back_thinking_parts': True,
            'mimics_assistant_message_formatting': True,
            'drops_carried_thinking': True,
            'default_cache_retention': timedelta(seconds=300),
            'supports_json_schema_output': True,
            'bedrock_supports_prompt_caching': True,
            'anthropic_supports_max_effort': True,
            'anthropic_disallows_temperature_with_top_p': True,
            'anthropic_restricts_sampling_with_thinking': True,
            'forced_tool_choice_disables_thinking': True,
            'anthropic_disables_thinking_with_between_tools': False,
            'anthropic_distrusts_system_after_tool_result': False,
            'needs_sealed_system_blocks': False,
            'anthropic_disallows_top_effort_when_thinking_disabled': False,
            'bedrock_supports_tool_caching': True,
            'bedrock_supported_media_kinds_in_tool_returns': frozenset({'document', 'image'}),
            'anthropic_binds_thinking_blocks': False,
            'anthropic_max_output_tokens': 64000,
            'anthropic_rejects_max_tokens_beyond_context_window': False,
            'bedrock_thinking_variant': 'anthropic',
            'tool_deferral_mode': 'standalone',
            'json_schema_transformer': _BedrockAnthropicJsonSchemaTransformer,
            'supports_video_input': False,
            'anthropic_enforces_strict_schema_limits': True,
            'bedrock_supports_strict_tool_definition': True,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
@pytest.mark.parametrize(
    'model_name,expected',
    [
        ('us.anthropic.claude-sonnet-4-6', True),
        ('us.anthropic.claude-sonnet-5', True),
        ('us.anthropic.claude-opus-4-6-v1', True),
        ('us.anthropic.claude-opus-5', True),
        ('us.anthropic.claude-fable-5-1', False),
    ],
)
def test_bedrock_anthropic_adaptive_thinking_tool_choice_support(model_name: str, expected: bool):
    """Bedrock preserves the underlying Anthropic model's adaptive-thinking tool-choice support."""
    profile = BedrockProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('bedrock_supports_tool_choice', False) is True
    assert profile.get('supports_forced_tool_choice', False) is expected


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
@pytest.mark.parametrize(
    'model_id',
    [
        'us.anthropic.claude-fable-5-1',
        'global.anthropic.claude-fable-5-1',
        'us.anthropic.claude-fable-5-1-20260115-v1:0',
    ],
)
def test_bedrock_anthropic_fable_5_1_binds_through_the_id_split(model_id: str):
    """The binding flag is a `startswith` on the bare id, so it rests on the geo/version split."""
    profile = BedrockProvider.model_profile(model_id)
    assert profile is not None
    assert profile.get('anthropic_binds_thinking_blocks') is True
    assert profile.get('supports_forced_tool_choice') is False


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_anthropic_with_geo_prefix():
    profile = BedrockProvider.model_profile('us.anthropic.claude-haiku-4-5-20251001-v1:0')
    assert _normalize(profile) == snapshot(
        {
            'supports_thinking': True,
            'thinking_tags': ('<thinking>', '</thinking>'),
            'supported_native_tools': frozenset(),
            'bedrock_supports_tool_choice': True,
            'supports_cache': True,
            'supported_cache_retentions': ('5m', '1h'),
            'bedrock_send_back_thinking_parts': True,
            'bedrock_tool_result_colocatable_content': frozenset({'image', 'text'}),
            'bedrock_supports_leading_assistant_message': True,
            'bedrock_supports_citations': True,
            'bedrock_supports_prompt_caching': True,
            'bedrock_supports_adaptive_thinking': False,
            'bedrock_supports_effort': False,
            'bedrock_top_k_variant': 'anthropic',
            'bedrock_tool_choice_none_variant': 'anthropic',
            'bedrock_document_cache_point_variant': 'anthropic',
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'bedrock_supports_tool_caching': True,
            'mimics_assistant_message_formatting': True,
            'drops_carried_thinking': True,
            'default_cache_retention': timedelta(seconds=300),
            'supports_json_schema_output': True,
            'bedrock_supported_media_kinds_in_tool_returns': frozenset({'document', 'image'}),
            'anthropic_supports_max_effort': True,
            'anthropic_disallows_temperature_with_top_p': True,
            'anthropic_restricts_sampling_with_thinking': True,
            'forced_tool_choice_disables_thinking': True,
            'anthropic_disables_thinking_with_between_tools': False,
            'anthropic_distrusts_system_after_tool_result': False,
            'needs_sealed_system_blocks': False,
            'anthropic_disallows_top_effort_when_thinking_disabled': False,
            'anthropic_binds_thinking_blocks': False,
            'anthropic_max_output_tokens': 64000,
            'anthropic_rejects_max_tokens_beyond_context_window': False,
            'bedrock_thinking_variant': 'anthropic',
            'tool_deferral_mode': 'standalone',
            'json_schema_transformer': _BedrockAnthropicJsonSchemaTransformer,
            'supports_video_input': False,
            'anthropic_enforces_strict_schema_limits': True,
            'bedrock_supports_strict_tool_definition': True,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_anthropic_legacy_claude_3():
    """Older Claude via Bedrock — should still resolve, no JSON schema."""
    profile = BedrockProvider.model_profile('anthropic.claude-3-5-sonnet-20240620-v1:0')
    assert _normalize(profile) == snapshot(
        {
            'supports_thinking': True,
            'thinking_tags': ('<thinking>', '</thinking>'),
            'supported_native_tools': frozenset(),
            'bedrock_supports_tool_choice': True,
            'supports_cache': True,
            'supported_cache_retentions': ('5m',),
            'bedrock_send_back_thinking_parts': True,
            'bedrock_tool_result_colocatable_content': frozenset({'image', 'text'}),
            'bedrock_supports_leading_assistant_message': True,
            'bedrock_supports_citations': True,
            'bedrock_supports_prompt_caching': True,
            'bedrock_supports_adaptive_thinking': False,
            'bedrock_supports_effort': False,
            'bedrock_top_k_variant': 'anthropic',
            'bedrock_tool_choice_none_variant': 'anthropic',
            'bedrock_document_cache_point_variant': 'anthropic',
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'bedrock_supports_tool_caching': True,
            'mimics_assistant_message_formatting': True,
            'drops_carried_thinking': True,
            'default_cache_retention': timedelta(seconds=300),
            'bedrock_supported_media_kinds_in_tool_returns': frozenset({'document', 'image'}),
            'anthropic_supports_max_effort': True,
            'anthropic_disallows_temperature_with_top_p': False,
            'anthropic_restricts_sampling_with_thinking': True,
            'forced_tool_choice_disables_thinking': True,
            'anthropic_disables_thinking_with_between_tools': False,
            'anthropic_distrusts_system_after_tool_result': False,
            'needs_sealed_system_blocks': False,
            'anthropic_disallows_top_effort_when_thinking_disabled': False,
            'anthropic_binds_thinking_blocks': False,
            'anthropic_max_output_tokens': None,
            'anthropic_rejects_max_tokens_beyond_context_window': True,
            'bedrock_thinking_variant': 'anthropic',
            'json_schema_transformer': BedrockJsonSchemaTransformer,
            'supports_video_input': False,
            'anthropic_enforces_strict_schema_limits': True,
            'bedrock_supports_strict_tool_definition': False,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_mistral_large():
    profile = BedrockProvider.model_profile('mistral.mistral-large-2407-v1:0')
    assert _normalize(profile) == snapshot(
        {
            'tool_call_id_length': 9,
            'supported_native_tools': frozenset(),
            'bedrock_tool_result_format': 'json',
            'json_schema_transformer': BedrockJsonSchemaTransformer,
            'bedrock_supports_strict_tool_definition': False,
            'bedrock_tool_result_colocatable_content': frozenset(),
            'bedrock_supports_leading_assistant_message': False,
            'bedrock_supported_media_kinds_in_tool_returns': frozenset({'document'}),
            'supports_video_input': False,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_mistral_large_3():
    profile = BedrockProvider.model_profile('mistral.mistral-large-3-675b-instruct')
    assert _normalize(profile) == snapshot(
        {
            'tool_call_id_length': 9,
            'supported_native_tools': frozenset(),
            'bedrock_tool_result_format': 'json',
            'bedrock_supports_stop_sequences': False,
            'json_schema_transformer': BedrockJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'bedrock_supports_strict_tool_definition': True,
            'bedrock_tool_result_colocatable_content': frozenset({'image', 'text'}),
            'bedrock_supports_leading_assistant_message': True,
            'bedrock_supported_media_kinds_in_tool_returns': frozenset({'document'}),
            'supports_video_input': False,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_ministral_3():
    profile = BedrockProvider.model_profile('mistral.ministral-3-8b-instruct')
    assert _normalize(profile) == snapshot(
        {
            'tool_call_id_length': 9,
            'supported_native_tools': frozenset(),
            'bedrock_tool_result_format': 'json',
            'bedrock_supports_stop_sequences': False,
            'json_schema_transformer': BedrockJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'bedrock_supports_strict_tool_definition': True,
            'bedrock_tool_result_colocatable_content': frozenset({'image', 'text'}),
            'bedrock_supports_leading_assistant_message': True,
            'bedrock_supported_media_kinds_in_tool_returns': frozenset({'document'}),
            'supports_video_input': False,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_mistral_pixtral_large():
    profile = BedrockProvider.model_profile('us.mistral.pixtral-large-2502-v1:0')
    assert _normalize(profile) == snapshot(
        {
            'tool_call_id_length': 9,
            'supported_native_tools': frozenset(),
            'bedrock_tool_result_format': 'json',
            'json_schema_transformer': BedrockJsonSchemaTransformer,
            'bedrock_supports_strict_tool_definition': False,
            'bedrock_tool_result_colocatable_content': frozenset(),
            'bedrock_supports_leading_assistant_message': False,
            'bedrock_supported_media_kinds_in_tool_returns': frozenset({'document'}),
            'supports_video_input': False,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_amazon_nova_pro():
    profile = BedrockProvider.model_profile('us.amazon.nova-pro-v1:0')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'supports_video_input': True,
            'supported_native_tools': frozenset(),
            'bedrock_supports_tool_choice': True,
            'bedrock_supports_prompt_caching': True,
            'supports_cache': True,
            'supported_cache_retentions': ('5m',),
            'bedrock_top_k_variant': 'nova',
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_amazon_nova_2_lite():
    """Nova 2 adds `CodeExecutionTool` to `supported_native_tools` — verifies the strip-then-restore pattern."""
    profile = BedrockProvider.model_profile('us.amazon.nova-2-lite-v1:0')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'supports_video_input': True,
            'supported_native_tools': frozenset({CodeExecutionTool}),
            'bedrock_supports_tool_choice': True,
            'bedrock_supports_prompt_caching': True,
            'supports_cache': True,
            'supported_cache_retentions': ('5m',),
            'bedrock_top_k_variant': 'nova',
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_amazon_nova_micro():
    """Nova Micro is the text-only model in the family, so it is the one Nova that reads no video."""
    profile = BedrockProvider.model_profile('us.amazon.nova-micro-v1:0')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'supports_video_input': False,
            'supported_native_tools': frozenset(),
            'bedrock_supports_tool_choice': True,
            'bedrock_supports_prompt_caching': True,
            'supports_cache': True,
            'supported_cache_retentions': ('5m',),
            'bedrock_top_k_variant': 'nova',
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_amazon_titan():
    """Titan models — basic Amazon profile, no Nova-specific overrides."""
    profile = BedrockProvider.model_profile('amazon.titan-text-express-v1')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'supports_video_input': False,
            'supported_native_tools': frozenset(),
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_cohere_command():
    profile = BedrockProvider.model_profile('cohere.command-r-plus-v1:0')
    assert _normalize(profile) == snapshot({'supported_native_tools': frozenset(), 'supports_video_input': False})


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_meta_llama3():
    profile = BedrockProvider.model_profile('meta.llama3-70b-instruct-v1:0')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'supported_native_tools': frozenset(),
            'bedrock_tool_result_colocatable_content': frozenset(),
            'bedrock_supported_media_kinds_in_tool_returns': frozenset({'image', 'document'}),
            'supports_video_input': False,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_deepseek_r1():
    """`bedrock_send_back_thinking_parts=True` applied for `r1` models via separate function."""
    profile = BedrockProvider.model_profile('us.deepseek.r1-v1:0')
    assert _normalize(profile) == snapshot(
        {
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'ignore_streamed_leading_whitespace': True,
            'supported_native_tools': frozenset(),
            'bedrock_send_back_thinking_parts': True,
            'supports_video_input': False,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_openai():
    """Bedrock-hosted OpenAI — only has the `openai` thinking variant, no upstream profile."""
    profile = BedrockProvider.model_profile('openai.gpt-oss-120b-1:0')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': _GptOssInlineDefsJsonSchemaTransformer,
            'supports_thinking': True,
            'bedrock_supports_stop_sequences': False,
            'bedrock_thinking_variant': 'openai',
            'thinking_always_enabled': True,
            'default_framing_announcement': 'always',
            'supports_video_input': False,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_openai_gpt_converse():
    """Converse GPT-5.6, GPT-6, GPT-6.1 and GPT-6.2 force tool use, except GPT-5.6 Terra, GPT-5.6 Luna and GPT-6 Luna.

    Converse accepts a forced `toolChoice` from those three as well, but forcing regressed them in live runs.
    """
    assert _normalize(BedrockProvider.model_profile('global.openai.gpt-6-sol')) == snapshot(
        {
            'bedrock_supports_tool_choice': True,
            'bedrock_disallows_sampling_settings': True,
            'bedrock_supports_stop_sequences': False,
            'bedrock_thinking_variant': 'openai_responses',
            'supports_thinking': True,
            'default_cache_retention': timedelta(seconds=1800),
            'supports_video_input': False,
            'bedrock_supported_media_kinds_in_tool_returns': frozenset(),
            'supports_document_input': False,
        }
    )
    assert {
        name: _normalize(BedrockProvider.model_profile(f'global.openai.{name}')).get(
            'bedrock_supports_tool_choice', False
        )
        for name in (
            'gpt-5.6-sol',
            'gpt-5.6-terra',
            'gpt-5.6-luna',
            'gpt-6-sol',
            'gpt-6-luna',
            'gpt-6-astra',
            'gpt-6.1-sol',
            'gpt-6.1-terra',
            'gpt-6.2-sol',
            'gpt-6.2-astra',
        )
    } == snapshot(
        {
            'gpt-5.6-sol': True,
            'gpt-5.6-terra': False,
            'gpt-5.6-luna': False,
            'gpt-6-sol': True,
            'gpt-6-luna': False,
            'gpt-6-astra': True,
            'gpt-6.1-sol': True,
            'gpt-6.1-terra': True,
            'gpt-6.2-sol': True,
            'gpt-6.2-astra': True,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_qwen_qwq():
    profile = BedrockProvider.model_profile('qwen.qwq-32b-v1:0')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': BedrockJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'supported_native_tools': frozenset(),
            'bedrock_supports_leading_assistant_message': True,
            'supports_thinking': True,
            'bedrock_supports_stop_sequences': False,
            'bedrock_thinking_variant': 'qwen',
            'bedrock_supports_strict_tool_definition': False,
            'bedrock_supported_media_kinds_in_tool_returns': frozenset(),
            'supports_video_input': False,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_zai_glm():
    """Z.AI GLM via Bedrock: upstream `zai_model_profile` (thinking) + Bedrock tool/output overrides."""
    profile = BedrockProvider.model_profile('zai.glm-5')
    assert _normalize(profile) == snapshot(
        {
            'supports_thinking': True,
            'zai_supports_reasoning_effort': False,
            'supported_native_tools': frozenset(),
            'bedrock_supports_tool_choice': True,
            'bedrock_supports_stop_sequences': False,
            'bedrock_supports_leading_assistant_message': True,
            'json_schema_transformer': _BedrockJsonSchemaTransformerWithoutContains,
            'supports_json_schema_output': True,
            'bedrock_supports_strict_tool_definition': True,
            'bedrock_thinking_variant': 'zai',
            'supports_video_input': False,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_zai_glm_5_3():
    """Z.AI GLM-5.3 via Bedrock: always reasons, Bedrock accepts every effort level from `low` to `max`, and `$defs` are inlined."""
    profile = BedrockProvider.model_profile('us.zai.glm-5.3')
    assert _normalize(profile) == snapshot(
        {
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'zai_supports_reasoning_effort': True,
            'zai_reasoning_effort_mapping': {'minimal': 'low', 'medium': 'high', 'xhigh': 'max'},
            'supported_native_tools': frozenset(),
            'json_schema_transformer': _BedrockGlm53JsonSchemaTransformer,
            'bedrock_supports_tool_choice': True,
            'bedrock_supports_stop_sequences': False,
            'bedrock_supports_leading_assistant_message': True,
            'supports_json_schema_output': True,
            'bedrock_supports_strict_tool_definition': True,
            'bedrock_thinking_variant': 'zai_effort',
            'supports_video_input': False,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_minimax():
    """MiniMax via Bedrock: upstream `minimax_model_profile` plus Bedrock's tool and output overrides.

    The family profile adds the thinking flags, and the Bedrock transformer keeps its `$defs` inlining.
    """
    assert _normalize(BedrockProvider.model_profile('us.minimax.minimax-m2.5')) == snapshot(
        {
            'json_schema_transformer': _BedrockMiniMaxJsonSchemaTransformer,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'supported_native_tools': frozenset(),
            'bedrock_supports_stop_sequences': False,
            'supports_json_schema_output': True,
            'bedrock_supports_strict_tool_definition': True,
            'supports_video_input': False,
        }
    )
    # An id the family profile doesn't describe keeps Bedrock's own transformer.
    assert _normalize(BedrockProvider.model_profile('minimax.minimax-m3.5')) == snapshot(
        {
            'supported_native_tools': frozenset(),
            'bedrock_supports_stop_sequences': False,
            'json_schema_transformer': BedrockJsonSchemaTransformer,
            'bedrock_supports_strict_tool_definition': False,
            'supports_video_input': False,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_deepseek_v3_2():
    """DeepSeek V3.2 via Bedrock: Bedrock-specific thinking override and inline tool schemas on top of upstream `deepseek_model_profile`.

    `test_bedrock_deepseek_v3_2_sends_object_tool_arguments_as_objects` covers the request this sends (#12273).
    """
    profile = BedrockProvider.model_profile('deepseek.v3.2')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'supports_thinking': True,
            'bedrock_thinking_variant': 'deepseek',
            'bedrock_supports_stop_sequences': False,
            'supported_native_tools': frozenset(),
            'supports_video_input': False,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_moonshotai_kimi():
    """Moonshot AI Kimi via Bedrock (both `moonshot.` and `moonshotai.` prefixes share one profile)."""
    profile = BedrockProvider.model_profile('moonshotai.kimi-k2.5')
    assert _normalize(profile) == snapshot(
        {
            'ignore_streamed_leading_whitespace': True,
            'supports_thinking': True,
            'supported_native_tools': frozenset(),
            'bedrock_supports_tool_choice': True,
            'bedrock_supports_stop_sequences': False,
            'bedrock_supports_leading_assistant_message': True,
            'json_schema_transformer': BedrockJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'bedrock_supports_strict_tool_definition': True,
            'bedrock_supported_media_kinds_in_tool_returns': frozenset(),
            'supports_video_input': False,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_writer_palmyra():
    """Writer Palmyra via Bedrock — no upstream profile; isolates `toolResult` in its own turn."""
    profile = BedrockProvider.model_profile('writer.palmyra-x4-v1:0')
    assert _normalize(profile) == snapshot(
        {
            'supported_native_tools': frozenset(),
            'json_schema_transformer': BedrockJsonSchemaTransformer,
            'bedrock_tool_result_colocatable_content': frozenset(),
            'bedrock_supports_tool_result_status': False,
            'supports_video_input': False,
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
@pytest.mark.parametrize('region', ['us', 'global'])
def test_bedrock_xai_grok(region: str):
    """xAI Grok via Bedrock: upstream `grok_model_profile` + the `xai` thinking variant.

    The upstream `supports_json_schema_output` / `supports_json_object_output` are turned off because
    Converse has no structured output for Grok 4.6, and stay off on Grok 4.7 until it's verified there;
    prompt caching stays at the default (`False`) because explicit `cachePoint` blocks are rejected.
    """
    profiles = {
        version: _normalize(BedrockProvider.model_profile(f'{region}.xai.grok-{version}')) for version in ('4.6', '4.7')
    }
    assert profiles == snapshot(
        {
            '4.6': {
                'supported_image_media_types': frozenset(
                    {'image/jpeg', 'image/png', 'image/vnd.microsoft.icon', 'image/webp', 'image/x-icon'}
                ),
                'supports_thinking': True,
                'thinking_always_enabled': True,
                'grok_supports_builtin_tools': True,
                'grok_reasoning_efforts': frozenset({'high', 'low', 'medium'}),
                'grok_supports_stop_sequences': False,
                'supported_native_tools': frozenset(),
                'needs_sealed_system_blocks': True,
                'bedrock_supports_tool_choice': True,
                'bedrock_thinking_variant': 'xai',
                'bedrock_disallows_sampling_settings': True,
                'bedrock_supports_stop_sequences': False,
                'supports_video_input': False,
            },
            '4.7': {
                'supported_image_media_types': frozenset(
                    {'image/jpeg', 'image/png', 'image/vnd.microsoft.icon', 'image/webp', 'image/x-icon'}
                ),
                'supports_thinking': True,
                'thinking_always_enabled': True,
                'grok_supports_builtin_tools': True,
                'grok_reasoning_efforts': frozenset({'high', 'low', 'medium'}),
                'grok_supports_stop_sequences': False,
                'supported_native_tools': frozenset(),
                'grok_default_effort_omitted': True,
                'needs_sealed_system_blocks': True,
                'bedrock_supports_tool_choice': True,
                'bedrock_thinking_variant': 'xai',
                'bedrock_disallows_sampling_settings': True,
                'bedrock_supports_stop_sequences': False,
                'supports_video_input': False,
            },
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_unknown_provider_returns_none():
    """Bedrock model IDs from an unknown provider prefix → `None`."""
    assert BedrockProvider.model_profile('unknown.foo-v1:0') is None


# =============================================================================
# OpenRouter — cross-provider routing via the OpenAI-compat surface.
# Four-layer merge: OpenAI transformer fallback / lab upstream / OpenRouter model list's input modalities /
# OpenRouter overrides.
# =============================================================================


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openrouter_anthropic_claude_sonnet_4_6():
    """Anthropic via OpenRouter — relays Anthropic's profile through OpenAI chat."""

    profile = OpenRouterProvider.model_profile('anthropic/claude-sonnet-4-6')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'supports_video_input': False,
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'mimics_assistant_message_formatting': True,
            'drops_carried_thinking': True,
            'default_cache_retention': timedelta(seconds=300),
            'supports_thinking': True,
            'thinking_tags': ('<thinking>', '</thinking>'),
            'forced_tool_choice_disables_thinking': True,
            'anthropic_supports_adaptive_thinking': True,
            'anthropic_supports_effort': True,
            'anthropic_supports_max_effort': True,
            'anthropic_disallows_temperature_with_top_p': True,
            'anthropic_restricts_sampling_with_thinking': True,
            'anthropic_supports_dynamic_filtering': True,
            'anthropic_disables_thinking_with_between_tools': False,
            'anthropic_distrusts_system_after_tool_result': False,
            'needs_sealed_system_blocks': True,
            'anthropic_disallows_top_effort_when_thinking_disabled': False,
            'anthropic_default_code_execution_tool_version': '20260120',
            'anthropic_supported_code_execution_tool_versions': ('20250825', '20260120'),
            'anthropic_binds_thinking_blocks': False,
            'anthropic_max_output_tokens': 128000,
            'anthropic_rejects_max_tokens_beyond_context_window': False,
            'default_framing_announcement': 'always',
            'tool_deferral_mode': 'standalone',
            'openai_chat_thinking_field': 'reasoning',
            'openai_chat_send_back_thinking_parts': 'field',
            'openai_chat_supports_web_search': True,
            'openai_chat_supports_file_urls': True,
            'openrouter_system_messages_precede_generation': True,
            'openai_chat_supports_max_completion_tokens': False,
            'supports_cache': True,
            'supported_cache_retentions': ('5m', '1h'),
            'openrouter_supports_trailing_cache_control': True,
            'openrouter_supports_cache_control': True,
            'openrouter_supports_cache_ttl': True,
            'openrouter_supports_tool_cache': True,
            'openrouter_supports_dynamic_instruction_cache': True,
            'openrouter_max_cache_points': 4,
            'supports_forced_tool_choice_with_thinking': False,
            'may_tokenize_special_tokens_in_content': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openrouter_openai_gpt_5_4():
    profile = OpenRouterProvider.model_profile('openai/gpt-5.4')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supports_image_input': True,
            'supports_audio_file_input': False,
            'supports_video_input': False,
            'supports_json_object_output': True,
            'supports_image_output': True,
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_inline_system_prompts': True,
            'supports_thinking': True,
            'openai_chat_thinking_field': 'reasoning',
            'openai_chat_send_back_thinking_parts': 'field',
            'openai_chat_supports_web_search': True,
            'openai_responses_compact_supports_conversation_fields': False,
            'openai_responses_supports_reasoning_context': True,
            'openai_chat_supports_file_urls': True,
            'openai_supports_encrypted_reasoning_content': True,
            'delegates_unprompted': True,
            'reinterprets_malformed_inputs': True,
            'omits_handoff_evidence': True,
            'ignores_stated_runtime_constraints': True,
            'openai_supports_reasoning': True,
            'openai_supports_reasoning_effort_none': True,
            'openai_supports_phase': True,
            'openai_chat_supports_max_completion_tokens': False,
            'openrouter_system_messages_precede_generation': False,
            'supports_cache': False,
            'supported_cache_retentions': (),
            'openrouter_supports_cache_control': False,
            'openrouter_supports_trailing_cache_control': True,
            'openrouter_supports_cache_ttl': False,
            'openrouter_supports_tool_cache': False,
            'openrouter_supports_dynamic_instruction_cache': False,
            'openrouter_max_cache_points': None,
            'may_tokenize_special_tokens_in_content': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openrouter_google_gemini_3_pro():
    """Google via OpenRouter — uses `_OpenRouterGoogleJsonSchemaTransformer` (lab wins over OpenAI fallback)."""

    profile = OpenRouterProvider.model_profile('google/gemini-3.0-pro')
    assert _normalize(profile) == snapshot(
        {
            'supports_tool_return_schema': True,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'json_schema_transformer': _OpenRouterGoogleJsonSchemaTransformer,
            'supports_video_input': True,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'thinking_enabled_by_default': True,
            'google_supports_tool_combination': True,
            'google_supports_server_side_tool_invocations': True,
            'google_supported_mime_types_in_tool_returns': (
                'image/png',
                'image/jpeg',
                'image/webp',
                'application/pdf',
                'text/plain',
            ),
            'google_supports_strict_tool_definition': True,
            'google_web_search_billed_per_prompt': False,
            'google_supports_penalties': True,
            'google_supports_computer_use': False,
            'supported_image_media_types': frozenset(
                {
                    'image/avif',
                    'image/bmp',
                    'image/gif',
                    'image/heic',
                    'image/heif',
                    'image/jpeg',
                    'image/png',
                    'image/webp',
                }
            ),
            'openai_chat_thinking_field': 'reasoning',
            'openai_chat_send_back_thinking_parts': 'field',
            'openai_chat_supports_web_search': True,
            'openai_chat_supports_file_urls': True,
            'openai_chat_supports_max_completion_tokens': False,
            'openrouter_system_messages_precede_generation': False,
            'supports_cache': True,
            'supported_cache_retentions': (),
            'openrouter_supports_cache_control': True,
            'openrouter_supports_trailing_cache_control': False,
            'openrouter_supports_cache_ttl': False,
            'openrouter_supports_tool_cache': False,
            'openrouter_supports_dynamic_instruction_cache': False,
            'openrouter_max_cache_points': None,
            'default_cache_retention': timedelta(seconds=300),
            'may_tokenize_special_tokens_in_content': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openrouter_google_gemini_3_8_flash_thinking_levels():
    """Google via OpenRouter — the restricted level set survives the layered merge."""

    profile = OpenRouterProvider.model_profile('google/gemini-3.8-flash')
    assert profile is not None
    assert profile.get('google_thinking_levels') == frozenset(('LOW', 'MEDIUM', 'HIGH'))
    assert _normalize(profile) == snapshot(
        {
            'google_supported_mime_types_in_tool_returns': (
                'image/png',
                'image/jpeg',
                'image/webp',
                'application/pdf',
                'text/plain',
            ),
            'google_supports_minimal_thinking_level': False,
            'google_supports_server_side_tool_invocations': True,
            'google_supports_strict_tool_definition': True,
            'supports_image_input': True,
            'supports_audio_file_input': True,
            'supports_video_input': True,
            'google_supports_tool_combination': True,
            'thinking_enabled_by_default': True,
            'thinking_always_enabled': True,
            'google_thinking_levels': frozenset(('LOW', 'MEDIUM', 'HIGH')),
            'json_schema_transformer': _OpenRouterGoogleJsonSchemaTransformer,
            'openai_chat_send_back_thinking_parts': 'field',
            'openai_chat_supports_file_urls': True,
            'openai_chat_supports_max_completion_tokens': False,
            'google_web_search_billed_per_prompt': False,
            'google_supports_penalties': False,
            'google_supports_computer_use': True,
            'openai_chat_supports_web_search': True,
            'supported_image_media_types': frozenset(
                {
                    'image/avif',
                    'image/bmp',
                    'image/gif',
                    'image/heic',
                    'image/heif',
                    'image/jpeg',
                    'image/png',
                    'image/webp',
                }
            ),
            'google_ignores_sampling_params': True,
            'openrouter_lowest_reasoning_effort': 'minimal',
            'openai_chat_thinking_field': 'reasoning',
            'openrouter_max_cache_points': None,
            'openrouter_supports_cache_control': True,
            'openrouter_supports_cache_ttl': False,
            'openrouter_supports_dynamic_instruction_cache': False,
            'openrouter_system_messages_precede_generation': False,
            'openrouter_supports_tool_cache': False,
            'supports_json_object_output': True,
            'supports_json_schema_output': True,
            'openrouter_supports_trailing_cache_control': False,
            'supports_thinking': True,
            'supports_tool_return_schema': True,
            'default_cache_retention': timedelta(seconds=300),
            'supports_cache': True,
            'supported_cache_retentions': (),
            'may_tokenize_special_tokens_in_content': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openrouter_x_ai_grok_4_7():
    profile = OpenRouterProvider.model_profile('x-ai/grok-4.7')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supported_image_media_types': frozenset(
                {'image/jpeg', 'image/png', 'image/vnd.microsoft.icon', 'image/webp', 'image/x-icon'}
            ),
            'supports_image_input': True,
            'supports_audio_file_input': False,
            'supports_video_input': False,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'grok_supports_builtin_tools': True,
            'grok_reasoning_efforts': frozenset({'high', 'low', 'medium'}),
            'grok_supports_stop_sequences': False,
            'grok_default_effort_omitted': True,
            'needs_sealed_system_blocks': True,
            'openai_chat_send_back_thinking_parts': 'field',
            'openai_chat_thinking_field': 'reasoning',
            'openai_chat_supports_file_urls': True,
            'openai_chat_supports_web_search': True,
            'openai_chat_supports_max_completion_tokens': False,
            'openrouter_system_messages_precede_generation': False,
            'supports_cache': False,
            'supported_cache_retentions': (),
            'openrouter_supports_cache_control': False,
            'openrouter_supports_trailing_cache_control': True,
            'openrouter_supports_cache_ttl': False,
            'openrouter_supports_tool_cache': False,
            'openrouter_supports_dynamic_instruction_cache': False,
            'openrouter_max_cache_points': None,
            'may_tokenize_special_tokens_in_content': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openrouter_mistral_large():
    profile = OpenRouterProvider.model_profile('mistralai/mistral-large-latest')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_video_input': False,
            'tool_call_id_length': 9,
            'openai_chat_thinking_field': 'reasoning',
            'openai_chat_send_back_thinking_parts': 'field',
            'openai_chat_supports_web_search': True,
            'openai_chat_supports_file_urls': True,
            'openai_chat_supports_max_completion_tokens': False,
            'openrouter_system_messages_precede_generation': False,
            'supports_thinking': True,
            'supports_cache': False,
            'supported_cache_retentions': (),
            'openrouter_supports_cache_control': False,
            'openrouter_supports_trailing_cache_control': True,
            'openrouter_supports_cache_ttl': False,
            'openrouter_supports_tool_cache': False,
            'openrouter_supports_dynamic_instruction_cache': False,
            'openrouter_max_cache_points': None,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openrouter_zai_glm_5_3():
    """OpenRouter inlines GLM-5.3 schemas while retaining its own reasoning settings."""
    profile = OpenRouterProvider.model_profile('z-ai/glm-5.3')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': _OpenRouterInlineDefsJsonSchemaTransformer,
            'supports_image_input': False,
            'supports_audio_file_input': False,
            'supports_video_input': False,
            'thinking_always_enabled': True,
            'openrouter_lowest_reasoning_effort': 'minimal',
            'supports_thinking': True,
            'openai_chat_thinking_field': 'reasoning',
            'openai_chat_send_back_thinking_parts': 'field',
            'openai_chat_supports_web_search': True,
            'openai_chat_supports_file_urls': True,
            'openrouter_system_messages_precede_generation': False,
            'openai_chat_supports_max_completion_tokens': False,
            'supports_cache': False,
            'supported_cache_retentions': (),
            'openrouter_supports_cache_control': False,
            'openrouter_supports_trailing_cache_control': True,
            'openrouter_supports_cache_ttl': False,
            'openrouter_supports_tool_cache': False,
            'openrouter_supports_dynamic_instruction_cache': False,
            'openrouter_max_cache_points': None,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openrouter_xai_grok_4():
    profile = OpenRouterProvider.model_profile('x-ai/grok-4')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supported_image_media_types': frozenset(
                {'image/jpeg', 'image/png', 'image/vnd.microsoft.icon', 'image/webp', 'image/x-icon'}
            ),
            'supports_video_input': False,
            'supports_json_object_output': True,
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_thinking': True,
            'grok_supports_builtin_tools': True,
            'grok_supports_stop_sequences': False,
            'openai_chat_thinking_field': 'reasoning',
            'openai_chat_send_back_thinking_parts': 'field',
            'openai_chat_supports_web_search': True,
            'openai_chat_supports_file_urls': True,
            'openai_chat_supports_max_completion_tokens': False,
            'openrouter_system_messages_precede_generation': False,
            'supports_cache': False,
            'supported_cache_retentions': (),
            'openrouter_supports_cache_control': False,
            'openrouter_supports_trailing_cache_control': True,
            'openrouter_supports_cache_ttl': False,
            'openrouter_supports_tool_cache': False,
            'openrouter_supports_dynamic_instruction_cache': False,
            'openrouter_max_cache_points': None,
            'may_tokenize_special_tokens_in_content': False,
        }
    )


# GitHub Copilot resolves families from a bare id prefix rather than a `provider/model` split, so
# these six cover each branch of that table plus the no-family fallback. The dot-to-hyphen rewrite is
# Anthropic-only: the Grok and Kimi entries below are dotted on purpose and would lose their family
# profile if it were applied globally.


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_github_copilot_anthropic_claude_haiku_4_5():
    """Anthropic via GitHub Copilot — relays Anthropic's profile through OpenAI chat."""
    profile = GitHubCopilotProvider.model_profile('claude-haiku-4.5')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'thinking_tags': ('<thinking>', '</thinking>'),
            'mimics_assistant_message_formatting': True,
            'drops_carried_thinking': True,
            'supports_json_schema_output': True,
            'supports_thinking': True,
            'forced_tool_choice_disables_thinking': True,
            'anthropic_supports_max_effort': True,
            'anthropic_disallows_temperature_with_top_p': True,
            'anthropic_restricts_sampling_with_thinking': True,
            'anthropic_disallows_top_effort_when_thinking_disabled': False,
            'anthropic_disables_thinking_with_between_tools': False,
            'anthropic_distrusts_system_after_tool_result': False,
            'needs_sealed_system_blocks': False,
            'anthropic_binds_thinking_blocks': False,
            'anthropic_max_output_tokens': 64000,
            'anthropic_rejects_max_tokens_beyond_context_window': False,
            'supported_native_tools': frozenset(
                {AdvisorTool, CodeExecutionTool, MCPServerTool, MemoryTool, ToolSearchTool, WebFetchTool, WebSearchTool}
            ),
            'tool_deferral_mode': 'standalone',
            'openai_chat_supports_max_completion_tokens': True,
            'openai_chat_thinking_field': 'reasoning_text',
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_github_copilot_openai_gpt_5_4():
    profile = GitHubCopilotProvider.model_profile('gpt-5.4')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_image_output': True,
            'supports_thinking': True,
            'openai_supports_encrypted_reasoning_content': True,
            'openai_supports_reasoning': True,
            'openai_supports_reasoning_effort_none': True,
            'openai_responses_supports_reasoning_context': True,
            'openai_supports_phase': True,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, ToolSearchTool, WebSearchTool}
            ),
            'openai_responses_compact_supports_conversation_fields': False,
            'delegates_unprompted': True,
            'reinterprets_malformed_inputs': True,
            'omits_handoff_evidence': True,
            'ignores_stated_runtime_constraints': True,
            'openai_chat_supports_max_completion_tokens': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_github_copilot_google_gemini_3_pro():
    """Google via GitHub Copilot — the overlay replaces the Gemini transformer with the OpenAI one."""
    profile = GitHubCopilotProvider.model_profile('gemini-3.0-pro')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_tool_return_schema': True,
            'supports_video_input': True,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'thinking_enabled_by_default': True,
            'google_supports_tool_combination': True,
            'google_supports_server_side_tool_invocations': True,
            'google_supported_mime_types_in_tool_returns': (
                'image/png',
                'image/jpeg',
                'image/webp',
                'application/pdf',
                'text/plain',
            ),
            'google_supports_strict_tool_definition': True,
            'google_web_search_billed_per_prompt': False,
            'google_supports_penalties': True,
            'google_supports_computer_use': False,
            'supported_image_media_types': frozenset(
                {
                    'image/avif',
                    'image/bmp',
                    'image/gif',
                    'image/heic',
                    'image/heif',
                    'image/jpeg',
                    'image/png',
                    'image/webp',
                }
            ),
            'openai_chat_supports_max_completion_tokens': True,
            'openai_chat_thinking_field': 'reasoning_text',
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_github_copilot_xai_grok_4_5():
    profile = GitHubCopilotProvider.model_profile('grok-4.5')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supported_image_media_types': frozenset(
                {'image/jpeg', 'image/png', 'image/vnd.microsoft.icon', 'image/webp', 'image/x-icon'}
            ),
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'grok_supports_builtin_tools': True,
            'grok_reasoning_efforts': frozenset({'high', 'low', 'medium'}),
            'grok_supports_stop_sequences': False,
            'needs_sealed_system_blocks': True,
            'openai_chat_supports_max_completion_tokens': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_github_copilot_moonshotai_kimi_k3():
    profile = GitHubCopilotProvider.model_profile('kimi-k3')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'supports_thinking': True,
            'needs_sealed_system_blocks': True,
            'openai_chat_supports_max_completion_tokens': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_github_copilot_unknown_model():
    """An id from no known family gets the OpenAI-compatible fallback and the overlay, nothing else."""
    profile = GitHubCopilotProvider.model_profile('some-future-copilot-model')
    assert _normalize(profile) == snapshot(
        {'json_schema_transformer': OpenAIJsonSchemaTransformer, 'openai_chat_supports_max_completion_tokens': True}
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    'model_name',
    ['o1-mini', 'o3-mini', 'o4-mini', 'mai-1', 'oswe-mini', 'raptor-mini', 'exec-agent-mini'],
)
def test_github_copilot_openai_family_prefix_arms(model_name: str):
    """Pin every remaining OpenAI-family arm of the Copilot prefix table.

    A typo'd key would silently fall through to the capability-less fallback and strip the family's
    structured-output, native-tool and inline-system-prompt support — and, on the o-series and
    `oswe` arms, its reasoning support too; asserting each prefix resolves to the same-id
    `openai_model_profile` (plus the Copilot overlay) makes any future reroute fail loudly.
    """
    expected = _normalize(openai_model_profile(model_name))
    assert expected is not None
    expected['openai_chat_supports_max_completion_tokens'] = True
    # Copilot enforces its own per-id effort lists, so the OpenAI family's accepted efforts aren't carried over.
    expected.pop('openai_reasoning_efforts', None)
    assert _normalize(GitHubCopilotProvider.model_profile(model_name)) == expected


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openrouter_qwen():
    profile = OpenRouterProvider.model_profile('qwen/qwen3-235b-a22b')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': _OpenRouterInlineDefsJsonSchemaTransformer,
            'supports_video_input': False,
            'ignore_streamed_leading_whitespace': True,
            'openai_chat_thinking_field': 'reasoning',
            'openai_chat_send_back_thinking_parts': 'field',
            'openai_chat_supports_web_search': True,
            'openai_chat_supports_file_urls': True,
            'openai_chat_supports_max_completion_tokens': False,
            'openrouter_system_messages_precede_generation': False,
            'supports_thinking': True,
            'supports_cache': False,
            'supported_cache_retentions': (),
            'openrouter_supports_cache_control': False,
            'openrouter_supports_trailing_cache_control': True,
            'openrouter_supports_cache_ttl': False,
            'openrouter_supports_tool_cache': False,
            'openrouter_supports_dynamic_instruction_cache': False,
            'openrouter_max_cache_points': None,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openrouter_deepseek():
    profile = OpenRouterProvider.model_profile('deepseek/deepseek-chat')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_image_input': False,
            'supports_audio_file_input': False,
            'supports_video_input': False,
            'supports_thinking': True,
            'openai_chat_thinking_field': 'reasoning',
            'openai_chat_send_back_thinking_parts': 'field',
            'openai_chat_supports_web_search': True,
            'openai_chat_supports_file_urls': True,
            'openai_chat_supports_max_completion_tokens': False,
            'openrouter_system_messages_precede_generation': False,
            'supports_cache': False,
            'supported_cache_retentions': (),
            'openrouter_supports_cache_control': False,
            'openrouter_supports_trailing_cache_control': True,
            'openrouter_supports_cache_ttl': False,
            'openrouter_supports_tool_cache': False,
            'openrouter_supports_dynamic_instruction_cache': False,
            'openrouter_max_cache_points': None,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openrouter_meta_llama():
    profile = OpenRouterProvider.model_profile('meta-llama/llama-3.3-70b-instruct')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': _OpenRouterInlineDefsJsonSchemaTransformer,
            'supports_image_input': False,
            'supports_audio_file_input': False,
            'supports_video_input': False,
            'openai_chat_thinking_field': 'reasoning',
            'openai_chat_send_back_thinking_parts': 'field',
            'openai_chat_supports_web_search': True,
            'openai_chat_supports_file_urls': True,
            'openai_chat_supports_max_completion_tokens': False,
            'openrouter_system_messages_precede_generation': False,
            'supports_thinking': True,
            'supports_cache': False,
            'supported_cache_retentions': (),
            'openrouter_supports_cache_control': False,
            'openrouter_supports_trailing_cache_control': True,
            'openrouter_supports_cache_ttl': False,
            'openrouter_supports_tool_cache': False,
            'openrouter_supports_dynamic_instruction_cache': False,
            'openrouter_max_cache_points': None,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openrouter_moonshotai():
    profile = OpenRouterProvider.model_profile('moonshotai/kimi-k2-0905')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_video_input': False,
            'ignore_streamed_leading_whitespace': True,
            'openai_chat_thinking_field': 'reasoning',
            'openai_chat_send_back_thinking_parts': 'field',
            'openai_chat_supports_web_search': True,
            'openai_chat_supports_file_urls': True,
            'openai_chat_supports_max_completion_tokens': False,
            'supports_thinking': True,
            'openrouter_system_messages_precede_generation': False,
            'supports_cache': False,
            'supported_cache_retentions': (),
            'openrouter_supports_cache_control': False,
            'openrouter_supports_trailing_cache_control': True,
            'openrouter_supports_cache_ttl': False,
            'openrouter_supports_tool_cache': False,
            'openrouter_supports_dynamic_instruction_cache': False,
            'openrouter_max_cache_points': None,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openrouter_unknown_provider_falls_back_to_overlay_only():
    """Unknown lab → no upstream profile, but OpenRouter overrides still apply."""

    profile = OpenRouterProvider.model_profile('unknown-lab/unknown-model')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_video_input': False,
            'openai_chat_thinking_field': 'reasoning',
            'openai_chat_send_back_thinking_parts': 'field',
            'openai_chat_supports_web_search': True,
            'openai_chat_supports_file_urls': True,
            'openai_chat_supports_max_completion_tokens': False,
            'openrouter_system_messages_precede_generation': False,
            'supports_thinking': True,
            'supports_cache': False,
            'supported_cache_retentions': (),
            'openrouter_supports_cache_control': False,
            'openrouter_supports_trailing_cache_control': True,
            'openrouter_supports_cache_ttl': False,
            'openrouter_supports_tool_cache': False,
            'openrouter_supports_dynamic_instruction_cache': False,
            'openrouter_max_cache_points': None,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


# =============================================================================
# Azure — three-layer merge, prefix-based lab dispatch
# =============================================================================


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_azure_openai_gpt_5():
    """Azure OpenAI — bare model name."""
    profile = AzureProvider.model_profile('gpt-5.4')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_image_output': True,
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_thinking': True,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, ToolSearchTool, WebSearchTool}
            ),
            'openai_supports_encrypted_reasoning_content': True,
            'openai_supports_reasoning': True,
            'openai_responses_supports_reasoning_context': True,
            'openai_supports_reasoning_effort_none': True,
            'openai_supports_phase': True,
            'openai_responses_compact_supports_conversation_fields': False,
            'supports_inline_system_prompts': True,
            'supports_compaction_on_demand': True,
            'compaction_instructions': 'system_prompt',
            'delegates_unprompted': True,
            'reinterprets_malformed_inputs': True,
            'omits_handoff_evidence': True,
            'ignores_stated_runtime_constraints': True,
            'openai_chat_supports_document_input': False,
            'openai_responses_supports_websocket': False,
            'may_tokenize_special_tokens_in_content': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_azure_openai_gpt_oss():
    """Azure OpenAI — gpt-oss keeps the `<system>` rendering its own profile asks for, as on every host."""
    profile = AzureProvider.model_profile('gpt-oss-120b')
    assert profile is not None
    assert profile.get('supports_inline_system_prompts') is False
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': _GptOssJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
            ),
            'openai_responses_compact_supports_conversation_fields': False,
            'default_framing_announcement': 'always',
            'openai_chat_supports_multiple_system_messages': False,
            'supports_forced_tool_choice': False,
            'ignore_streamed_leading_whitespace': True,
            'openai_chat_supports_document_input': False,
            'openai_responses_supports_websocket': False,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_azure_mistral_prefix():
    profile = AzureProvider.model_profile('mistral-large-latest')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'tool_call_id_length': 9,
            'openai_chat_supports_document_input': False,
            'openai_responses_supports_websocket': False,
            'may_tokenize_special_tokens_in_content': True,
            'openai_chat_supports_max_completion_tokens': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_azure_mistral_small_latest():
    """Azure reuses the shared Mistral profile, so `thinking` is ignored: adjustable reasoning is native-provider-only."""
    profile = AzureProvider.model_profile('mistral-small-latest')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'tool_call_id_length': 9,
            'openai_chat_supports_document_input': False,
            'openai_responses_supports_websocket': False,
            'may_tokenize_special_tokens_in_content': True,
            'openai_chat_supports_max_completion_tokens': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_azure_ministral_3b():
    """Azure — a Mistral-family model whose name has no `mistral` prefix must still resolve to the Mistral profile."""
    profile = AzureProvider.model_profile('ministral-3b')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'tool_call_id_length': 9,
            'openai_chat_supports_document_input': False,
            'openai_responses_supports_websocket': False,
            'may_tokenize_special_tokens_in_content': True,
            'openai_chat_supports_max_completion_tokens': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_azure_magistral_small_latest():
    """Azure — a Mistral-family model whose name has no `mistral` prefix must still resolve to the Mistral profile (magistral additionally sets thinking flags)."""
    profile = AzureProvider.model_profile('magistral-small-latest')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'tool_call_id_length': 9,
            'openai_chat_supports_document_input': False,
            'openai_chat_supports_max_completion_tokens': False,
            'supports_thinking': True,
            'openai_responses_supports_websocket': False,
            'may_tokenize_special_tokens_in_content': True,
            'thinking_always_enabled': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_azure_cohere_prefix():
    profile = AzureProvider.model_profile('cohere-command-r-plus')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'openai_chat_supports_document_input': False,
            'openai_responses_supports_websocket': False,
            'may_tokenize_special_tokens_in_content': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_azure_grok_prefix():
    profile = AzureProvider.model_profile('grok-4')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supported_image_media_types': frozenset(
                {'image/jpeg', 'image/png', 'image/vnd.microsoft.icon', 'image/webp', 'image/x-icon'}
            ),
            'supports_json_object_output': True,
            'json_schema_transformer': _AzureGrokJsonSchemaTransformer,
            'grok_supports_builtin_tools': True,
            'grok_supports_stop_sequences': False,
            'openai_chat_supports_document_input': False,
            'openai_responses_supports_websocket': False,
            'may_tokenize_special_tokens_in_content': False,
        }
    )


# =============================================================================
# Groq (inference provider — runs models themselves) — three-layer merge
# =============================================================================


@pytest.mark.skipif(not groq_imports(), reason='groq not installed')
def test_groq_moonshotai_kimi():
    """Groq's MoonshotAI route — `supports_json_object_output` and `supports_json_schema_output`
    are pre-set as fallbacks (upstream Moonshot profile wins if it sets them)."""
    profile = GroqProvider.model_profile('moonshotai/kimi-k2-0905')
    assert _normalize(profile) == snapshot(
        {
            'groq_supports_reasoning_disable': False,
            'groq_supports_graded_reasoning_effort': False,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'ignore_streamed_leading_whitespace': True,
            'supports_inline_system_prompts': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not groq_imports(), reason='groq not installed')
def test_groq_meta_llama4_maverick():
    """Unprefixed Llama 4 Maverick resolves through the generic Meta profile, not the `meta-llama/` overlay.

    JSON mode is provider-wide."""
    profile = GroqProvider.model_profile('llama-4-maverick-17b-128e-instruct')
    assert _normalize(profile) == snapshot(
        {
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'groq_supports_reasoning_disable': False,
            'groq_supports_graded_reasoning_effort': False,
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'supports_inline_system_prompts': True,
            'may_tokenize_special_tokens_in_content': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'supports_json_object_output': True,
        }
    )


@pytest.mark.skipif(not groq_imports(), reason='groq not installed')
def test_groq_meta_llama3_no_overlay():
    """Older Llama models don't get the structured-output overlay.

    JSON mode is provider-wide."""
    profile = GroqProvider.model_profile('llama-3.3-70b-versatile')
    assert _normalize(profile) == snapshot(
        {
            'groq_supports_reasoning_disable': False,
            'groq_supports_graded_reasoning_effort': False,
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'supports_inline_system_prompts': True,
            'may_tokenize_special_tokens_in_content': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'supports_json_object_output': True,
        }
    )


@pytest.mark.skipif(not groq_imports(), reason='groq not installed')
def test_groq_deepseek():
    profile = GroqProvider.model_profile('deepseek-r1-distill-llama-70b')
    assert _normalize(profile) == snapshot(
        {
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'groq_supports_reasoning_disable': False,
            'groq_supports_graded_reasoning_effort': False,
            'ignore_streamed_leading_whitespace': True,
            'supports_inline_system_prompts': True,
            'may_tokenize_special_tokens_in_content': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'supports_json_object_output': True,
        }
    )


@pytest.mark.skipif(not groq_imports(), reason='groq not installed')
def test_groq_gpt_oss():
    """Groq's gpt-oss reasons always-on with graded `reasoning_effort` (`low`/`medium`/`high`);
    the Groq profile's reasoning flags override the generic OpenAI family profile."""
    profile = GroqProvider.model_profile('openai/gpt-oss-120b')
    assert _normalize(profile) == snapshot(
        {
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'groq_supports_reasoning_disable': False,
            'groq_supports_graded_reasoning_effort': True,
            'json_schema_transformer': _GptOssJsonSchemaTransformer,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
            ),
            'openai_responses_compact_supports_conversation_fields': False,
            'openai_chat_supports_multiple_system_messages': False,
            'default_framing_announcement': 'always',
            'supports_json_object_output': True,
            'supports_json_schema_output': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not groq_imports(), reason='groq not installed')
def test_groq_qwen3_8():
    """Groq serves strict JSON-schema output on qwen3.8, whose output object gets gpt-oss's strict schema
    transformer, and its reasoning can be turned off."""
    profile = GroqProvider.model_profile('qwen/qwen3.8-27b')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': _GroqQwenStrictOutputJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'supports_thinking': True,
            'groq_supports_reasoning_disable': True,
            'groq_supports_graded_reasoning_effort': False,
            'supports_json_object_output': True,
            'supports_json_schema_output': True,
            'supports_inline_system_prompts': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not groq_imports(), reason='groq not installed')
def test_groq_qwen3_6():
    """Groq serves best-effort JSON-schema output on qwen3.6, which its structured-outputs docs don't list for strict mode."""
    profile = GroqProvider.model_profile('qwen/qwen3.6-27b')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': _GroqQwenBestEffortOutputJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'supports_thinking': True,
            'groq_supports_reasoning_disable': True,
            'groq_supports_graded_reasoning_effort': False,
            'supports_json_object_output': True,
            'supports_json_schema_output': True,
            'supports_inline_system_prompts': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not groq_imports(), reason='groq not installed')
def test_groq_muse_spark_open():
    """No family route; the Groq profile alone flags always-on reasoning and JSON-schema output."""
    profile = GroqProvider.model_profile('meta-models/muse-spark-open')
    assert _normalize(profile) == snapshot(
        {
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'groq_supports_reasoning_disable': False,
            'groq_supports_graded_reasoning_effort': False,
            'supports_json_object_output': True,
            'supports_json_schema_output': True,
            'supports_inline_system_prompts': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not groq_imports(), reason='groq not installed')
def test_groq_minimax_m2_7():
    """No family route; the Groq profile alone flags always-on reasoning and JSON mode, not JSON-schema output."""
    profile = GroqProvider.model_profile('minimaxai/minimax-m2.7')
    assert _normalize(profile) == snapshot(
        {
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'groq_supports_reasoning_disable': False,
            'groq_supports_graded_reasoning_effort': False,
            'supports_json_object_output': True,
            'supports_inline_system_prompts': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'may_tokenize_special_tokens_in_content': True,
        }
    )


# =============================================================================
# xAI (native, single-layer post-M4)
# =============================================================================


@pytest.mark.skipif(not xai_imports(), reason='xai not installed')
def test_xai_provider_grok_4():
    profile = XaiProvider.model_profile('grok-4')
    assert _normalize(profile) == snapshot(
        {
            'supported_image_media_types': frozenset(
                {'image/jpeg', 'image/png', 'image/vnd.microsoft.icon', 'image/webp', 'image/x-icon'}
            ),
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'grok_supports_builtin_tools': True,
            'grok_supports_stop_sequences': False,
        }
    )


@pytest.mark.skipif(not xai_imports(), reason='xai not installed')
def test_xai_provider_grok_3_mini():
    profile = XaiProvider.model_profile('grok-3-mini')
    assert _normalize(profile) == snapshot(
        {
            'supported_image_media_types': frozenset(
                {'image/jpeg', 'image/png', 'image/vnd.microsoft.icon', 'image/webp', 'image/x-icon'}
            ),
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_thinking': True,
            'grok_reasoning_efforts': frozenset({'high', 'low', 'none'}),
            'grok_supports_stop_sequences': False,
            'supported_native_tools': frozenset(),
            'thinking_enabled_by_default': True,
        }
    )


# =============================================================================
# Ollama — three-layer merge with strict-mode override
# =============================================================================


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_ollama_gpt_oss():
    profile = OllamaProvider.model_profile('gpt-oss:20b')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'json_schema_transformer': _GptOssJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'openai_responses_compact_supports_conversation_fields': False,
            'default_framing_announcement': 'always',
            'openai_chat_supports_multiple_system_messages': False,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
            ),
            'openai_chat_thinking_field': 'reasoning',
            'openai_chat_supports_max_completion_tokens': False,
            'openai_supports_strict_tool_definition': False,
            'supports_forced_tool_choice': False,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize('model_name', ['kimi-k3:cloud', 'kimi-k2-thinking:cloud'])
def test_ollama_kimi(model_name: str):
    """Kimi ids get the Moonshot family profile, and keep Ollama's `reasoning` thinking field."""
    profile = _normalize(OllamaProvider.model_profile(model_name))
    # Only Kimi K3 seals its system blocks; see `test_moonshotai.py`.
    assert profile.pop('needs_sealed_system_blocks', False) is model_name.startswith('kimi-k3')
    assert profile == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'supports_thinking': True,
            'openai_chat_thinking_field': 'reasoning',
            'openai_supports_strict_tool_definition': False,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'openai_chat_supports_max_completion_tokens': False,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_ollama_unknown_falls_back_to_overlay_only():
    profile = OllamaProvider.model_profile('some-unknown-model')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'openai_chat_thinking_field': 'reasoning',
            'openai_chat_supports_max_completion_tokens': False,
            'openai_supports_strict_tool_definition': False,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


# =============================================================================
# vLLM — three-layer merge, Hugging Face repo IDs, single-system-message merge
# =============================================================================


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_vllm_gpt_oss_hf_namespace():
    profile = VLLMProvider.model_profile('openai/gpt-oss-20b')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': _GptOssJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
            ),
            'openai_responses_compact_supports_conversation_fields': False,
            'default_framing_announcement': 'always',
            'supports_forced_tool_choice': False,
            'ignore_streamed_leading_whitespace': True,
            'openai_chat_supports_document_input': False,
            'openai_chat_supports_multiple_system_messages': False,
            'native_output_requires_schema_in_instructions': True,
            'openai_chat_thinking_summary_false_body': {'include_reasoning': False},
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_vllm_qwen_hf_namespace():
    profile = VLLMProvider.model_profile('Qwen/Qwen3-32B')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'supports_thinking': True,
            'openai_chat_supports_document_input': False,
            'openai_chat_supports_multiple_system_messages': False,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'native_output_requires_schema_in_instructions': True,
            'openai_chat_thinking_summary_false_body': {'include_reasoning': False},
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_compaction_on_demand_is_off_where_responses_compact_is_not_served():
    """`OpenAIProvider` sets `supports_compaction_on_demand`, but neither Chat Completions nor the gateway serves it.

    So `NativeCompaction` declines for them, instead of calling `compact_messages`.
    """
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers.gateway import gateway_provider
    from pydantic_ai.providers.openai import OpenAIProvider

    provider = OpenAIProvider(api_key='test')
    assert OpenAIResponsesModel('gpt-5.4', provider=provider).profile.get('supports_compaction_on_demand') is True
    assert OpenAIChatModel('gpt-5.4', provider=provider).profile.get('supports_compaction_on_demand') is False
    gateway = gateway_provider('openai', api_key='paig_test', base_url='https://gateway.example')
    assert OpenAIResponsesModel('gpt-5.4', provider=gateway).profile.get('supports_compaction_on_demand') is False


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_vllm_gemma_video_is_up_to_the_model_class():
    """Gemma reads video, but neither OpenAI API has a video part, so the model class turns the flag off.

    The provider profile keeps the family's answer. OpenRouter maps `video_url`, but its model list has no video for
    Gemma 3, and the list beats the family's profile on OpenRouter routes.
    """
    family = VLLMProvider.model_profile('google/gemma-3-27b-it')
    assert family is not None and family.get('supports_video_input') is True
    provider = VLLMProvider(base_url='http://localhost:8000/v1', api_key='test')
    chat = OpenAIChatModel('google/gemma-3-27b-it', provider=provider)
    responses = OpenAIResponsesModel('google/gemma-3-27b-it', provider=provider)
    openrouter = OpenRouterModel('google/gemma-3-27b-it', provider=OpenRouterProvider(api_key='test'))
    assert {
        'chat': chat.profile.get('supports_video_input'),
        'responses': responses.profile.get('supports_video_input'),
        'openrouter': openrouter.profile.get('supports_video_input'),
    } == snapshot({'chat': False, 'responses': False, 'openrouter': False})


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_vllm_unknown_falls_back_to_overlay_only():
    profile = VLLMProvider.model_profile('some-unknown-model')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'openai_chat_supports_document_input': False,
            'openai_chat_supports_multiple_system_messages': False,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'native_output_requires_schema_in_instructions': True,
            'openai_chat_thinking_summary_false_body': {'include_reasoning': False},
            'may_tokenize_special_tokens_in_content': True,
        }
    )


# =============================================================================
# Cerebras — three-layer merge with reasoning detection
# =============================================================================


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_cerebras_qwen_reasoning():
    profile = CerebrasProvider.model_profile('qwen-3-235b-a22b-thinking-2507')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'openai_unsupported_model_settings': ('logit_bias',),
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_cerebras_qwen_3_8_hybrid_reasoning():
    """Qwen 3.8 reasons by default on Cerebras and accepts `reasoning_effort='none'` to stop."""
    profile = CerebrasProvider.model_profile('qwen-3.8-27b')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'openai_unsupported_model_settings': ('logit_bias',),
            'supports_thinking': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_cerebras_kimi_k3_always_on_reasoning():
    """Kimi K3 always reasons on Cerebras and accepts only `low`, `high` and `max`."""
    profile = CerebrasProvider.model_profile('kimi-k3')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'openai_unsupported_model_settings': ('logit_bias',),
            'needs_sealed_system_blocks': True,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'openai_reasoning_efforts': frozenset({'high', 'low', 'max'}),
            'openai_chat_supports_max_reasoning_effort': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_cerebras_llama_non_reasoning():
    profile = CerebrasProvider.model_profile('llama-3.3-70b')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'openai_unsupported_model_settings': ('logit_bias',),
            'may_tokenize_special_tokens_in_content': True,
        }
    )


# =============================================================================
# OpenAI-compat passthrough gateways — two-layer merge: gateway transformer fallback + upstream wins
# =============================================================================


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_litellm_openai_gpt():
    profile = LiteLLMProvider.model_profile('gpt-5.4')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_image_output': True,
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_thinking': True,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, ToolSearchTool, WebSearchTool}
            ),
            'openai_supports_encrypted_reasoning_content': True,
            'openai_supports_reasoning': True,
            'openai_responses_supports_reasoning_context': True,
            'openai_supports_reasoning_effort_none': True,
            'openai_supports_phase': True,
            'openai_responses_compact_supports_conversation_fields': False,
            'delegates_unprompted': True,
            'reinterprets_malformed_inputs': True,
            'omits_handoff_evidence': True,
            'ignores_stated_runtime_constraints': True,
            'may_tokenize_special_tokens_in_content': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    ('litellm_name', 'vendor_name', 'expected'),
    [
        pytest.param(
            'gemini/gemini-3.6-flash',
            'google/gemini-3.6-flash',
            snapshot(
                {
                    'json_schema_transformer': GoogleJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'supports_json_object_output': True,
                    'supports_tool_return_schema': True,
                    'supports_video_input': True,
                    'supports_thinking': True,
                    'thinking_enabled_by_default': True,
                    'google_supports_tool_combination': True,
                    'google_supports_server_side_tool_invocations': True,
                    'google_supported_mime_types_in_tool_returns': (
                        'image/png',
                        'image/jpeg',
                        'image/webp',
                        'application/pdf',
                        'text/plain',
                    ),
                    'google_supports_strict_tool_definition': True,
                    'google_web_search_billed_per_prompt': False,
                    'google_supports_penalties': False,
                    'google_supports_computer_use': False,
                    'google_ignores_sampling_params': True,
                    'supported_image_media_types': frozenset(
                        {
                            'image/avif',
                            'image/bmp',
                            'image/gif',
                            'image/heic',
                            'image/heif',
                            'image/jpeg',
                            'image/png',
                            'image/webp',
                        }
                    ),
                    'may_tokenize_special_tokens_in_content': False,
                }
            ),
            id='gemini',
        ),
        pytest.param(
            'vertex_ai/gemini-3.6-flash',
            'google/gemini-3.6-flash',
            snapshot(
                {
                    'json_schema_transformer': GoogleJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'supports_json_object_output': True,
                    'supports_tool_return_schema': True,
                    'supports_video_input': True,
                    'supports_thinking': True,
                    'thinking_enabled_by_default': True,
                    'google_supports_tool_combination': True,
                    'google_supports_server_side_tool_invocations': True,
                    'google_supported_mime_types_in_tool_returns': (
                        'image/png',
                        'image/jpeg',
                        'image/webp',
                        'application/pdf',
                        'text/plain',
                    ),
                    'google_supports_strict_tool_definition': True,
                    'google_web_search_billed_per_prompt': False,
                    'google_supports_penalties': False,
                    'google_supports_computer_use': False,
                    'google_ignores_sampling_params': True,
                    'supported_image_media_types': frozenset(
                        {
                            'image/avif',
                            'image/bmp',
                            'image/gif',
                            'image/heic',
                            'image/heif',
                            'image/jpeg',
                            'image/png',
                            'image/webp',
                        }
                    ),
                    'may_tokenize_special_tokens_in_content': False,
                }
            ),
            id='vertex_ai-gemini',
        ),
        pytest.param(
            'vertex_ai/claude-sonnet-5',
            'anthropic/claude-sonnet-5',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
                    'thinking_tags': ('<thinking>', '</thinking>'),
                    'mimics_assistant_message_formatting': True,
                    'drops_carried_thinking': True,
                    'supports_json_schema_output': True,
                    'supports_thinking': True,
                    'thinking_enabled_by_default': True,
                    'forced_tool_choice_disables_thinking': True,
                    'anthropic_supports_adaptive_thinking': True,
                    'anthropic_supports_effort': True,
                    'anthropic_supports_dynamic_filtering': True,
                    'anthropic_supports_xhigh_effort': True,
                    'anthropic_supports_max_effort': True,
                    'anthropic_disallows_budget_thinking': True,
                    'anthropic_disallows_sampling_settings': True,
                    'anthropic_disallows_temperature_with_top_p': False,
                    'anthropic_restricts_sampling_with_thinking': True,
                    'anthropic_disallows_top_effort_when_thinking_disabled': False,
                    'anthropic_disables_thinking_with_between_tools': False,
                    'anthropic_distrusts_system_after_tool_result': False,
                    'needs_sealed_system_blocks': False,
                    'anthropic_default_code_execution_tool_version': '20260120',
                    'anthropic_supported_code_execution_tool_versions': ('20250825', '20260120'),
                    'anthropic_supports_task_budgets': True,
                    'anthropic_binds_thinking_blocks': False,
                    'anthropic_max_output_tokens': 128000,
                    'anthropic_rejects_max_tokens_beyond_context_window': False,
                    'supported_native_tools': frozenset(
                        {
                            AdvisorTool,
                            CodeExecutionTool,
                            MCPServerTool,
                            MemoryTool,
                            ToolSearchTool,
                            WebFetchTool,
                            WebSearchTool,
                        }
                    ),
                    'tool_deferral_mode': 'standalone',
                    'may_tokenize_special_tokens_in_content': False,
                }
            ),
            id='vertex_ai-claude',
        ),
    ],
)
def test_litellm_own_prefixes_resolve_like_the_vendor(litellm_name: str, vendor_name: str, expected: dict[str, object]):
    """LiteLLM's own `gemini/` and `vertex_ai/` prefixes get the family profile the vendor's `google/` and
    `anthropic/` names get, thinking included. https://github.com/pydantic/pydantic-ai/issues/12075"""
    profile = LiteLLMProvider.model_profile(litellm_name)
    assert profile is not None
    assert profile == LiteLLMProvider.model_profile(vendor_name)
    assert _normalize(profile) == expected


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_litellm_vertex_ai_other_models_keep_the_shared_profile():
    """A `vertex_ai/` model that's neither Gemini nor Claude, and LiteLLM's prefixes on other OpenAI-compatible
    providers, keep the profile OpenAI-compatible endpoints share."""
    assert LiteLLMProvider.model_profile('vertex_ai/llama-4-maverick') == LiteLLMProvider.model_profile(
        'llama-4-maverick'
    )
    assert OpenAICompatibleProvider.model_profile('gemini/gemini-3.6-flash') == (
        OpenAICompatibleProvider.model_profile('gemini-3.6-flash')
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_litellm_magistral():
    """Magistral's always-on flags survive the LiteLLM route. The sparse family profile skips the
    OpenAI baseline (structured output), a pre-existing gap shared with deepseek and cohere."""

    profile = LiteLLMProvider.model_profile('mistral/magistral-medium-latest')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'tool_call_id_length': 9,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_litellm_mistral_small_latest():
    """LiteLLM must not advertise thinking for adjustable Mistral ids (it rejects `reasoning_effort`
    for them); the route falls back to the plain OpenAI profile."""

    profile = LiteLLMProvider.model_profile('mistral/mistral-small-latest')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
            ),
            'openai_responses_compact_supports_conversation_fields': False,
            'tool_call_id_length': 9,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_fireworks_llama():
    profile = FireworksProvider.model_profile('accounts/fireworks/models/llama-v3p3-70b-instruct')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'supports_json_schema_output': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_fireworks_unprofiled():
    profile = FireworksProvider.model_profile('accounts/fireworks/models/minimax-m3')
    assert _normalize(profile) == snapshot(
        {'json_schema_transformer': OpenAIJsonSchemaTransformer, 'supports_json_schema_output': True}
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    'model_name', ['accounts/fireworks/models/kimi-k3', 'accounts/fireworks/routers/kimi-k3-fast', 'kimi-k2p6']
)
def test_fireworks_kimi(model_name: str):
    """Kimi ids get the Moonshot family profile, with Fireworks' `p` spelling read as a version dot."""
    profile = _normalize(FireworksProvider.model_profile(model_name))
    # Only Kimi K3 seals its system blocks; see `test_moonshotai.py`.
    assert profile.pop('needs_sealed_system_blocks', False) is ('kimi-k3' in model_name)
    assert profile == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'supports_thinking': True,
            'supports_json_schema_output': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_fireworks_kimi_non_reasoning():
    """A non-reasoning Kimi id gets the family's streaming fact but no thinking support."""
    profile = FireworksProvider.model_profile('accounts/fireworks/models/kimi-k2-instruct-0905')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'supports_json_schema_output': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_fireworks_gemma():
    profile = FireworksProvider.model_profile('accounts/fireworks/models/gemma-3-27b-it')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': GoogleJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_tool_return_schema': True,
            'supports_video_input': True,
            'google_supports_thinking_level': False,
            'google_web_search_billed_per_prompt': False,
            'google_supports_penalties': True,
            'google_supports_computer_use': False,
        }
    )


@pytest.mark.skipif(
    not (openai_imports() and google_imports() and bedrock_imports() and huggingface_imports()),
    reason='openai, google, bedrock or huggingface extras not installed',
)
def test_gemma_4_thinking_across_routes():
    """Gemma 4's thinking flags on the Gemini API, the hosts issue #12067 names, Together and Fireworks.

    The routes that map the Google family take its flags; Cerebras and SambaNova don't map it and stay unchanged.
    """
    profiles = {
        'google': GoogleProvider.model_profile('gemma-4-31b-it'),
        'ollama': OllamaProvider.model_profile('gemma4:31b'),
        'huggingface': HuggingFaceProvider.model_profile('google/gemma-4-26B-A4B-it'),
        'bedrock': BedrockProvider.model_profile('google.gemma-4-31b'),
        'openai-compatible': OpenAICompatibleProvider.model_profile('google/gemma-4-31B-it'),
        'vllm': VLLMProvider.model_profile('google/gemma-4-26B-A4B-it'),
        'together': TogetherProvider.model_profile('google/gemma-4-31B-it'),
        'fireworks': FireworksProvider.model_profile('accounts/fireworks/models/gemma-4-31b-it'),
        'openrouter': OpenRouterProvider.model_profile('google/gemma-4-31b-it'),
        'cerebras': CerebrasProvider.model_profile('gemma-4-31b'),
        'vercel': VercelProvider.model_profile('google/gemma-4-31b-it'),
        'sambanova': SambaNovaProvider.model_profile('gemma-4-31B-it'),
    }
    keys = (
        'supports_thinking',
        'thinking_always_enabled',
        'google_supports_thinking_level',
        'google_thinking_levels',
        'google_supports_strict_tool_definition',
    )
    assert {
        route: {key: profile.get(key) for key in keys if key in profile}
        for route, profile in profiles.items()
        if profile is not None
    } == snapshot(
        {
            'google': {
                'supports_thinking': True,
                'thinking_always_enabled': False,
                'google_supports_thinking_level': True,
                'google_thinking_levels': frozenset({'HIGH', 'MINIMAL'}),
                'google_supports_strict_tool_definition': False,
            },
            'ollama': {
                'supports_thinking': True,
                'thinking_always_enabled': False,
                'google_supports_thinking_level': True,
                'google_supports_strict_tool_definition': False,
            },
            'huggingface': {
                'supports_thinking': True,
                'thinking_always_enabled': False,
                'google_supports_thinking_level': True,
                'google_thinking_levels': frozenset({'HIGH', 'MINIMAL'}),
                'google_supports_strict_tool_definition': False,
            },
            'bedrock': {
                'supports_thinking': True,
                'thinking_always_enabled': False,
                'google_supports_thinking_level': True,
                'google_thinking_levels': frozenset({'HIGH', 'MINIMAL'}),
                'google_supports_strict_tool_definition': False,
            },
            'openai-compatible': {
                'supports_thinking': True,
                'thinking_always_enabled': False,
                'google_supports_thinking_level': True,
                'google_thinking_levels': frozenset({'HIGH', 'MINIMAL'}),
                'google_supports_strict_tool_definition': False,
            },
            'vllm': {
                'supports_thinking': True,
                'thinking_always_enabled': False,
                'google_supports_thinking_level': True,
                'google_thinking_levels': frozenset({'HIGH', 'MINIMAL'}),
                'google_supports_strict_tool_definition': False,
            },
            'together': {
                'supports_thinking': True,
                'thinking_always_enabled': False,
                'google_supports_thinking_level': True,
                'google_thinking_levels': frozenset({'HIGH', 'MINIMAL'}),
                'google_supports_strict_tool_definition': False,
            },
            'fireworks': {
                'supports_thinking': True,
                'thinking_always_enabled': False,
                'google_supports_thinking_level': True,
                'google_thinking_levels': frozenset({'HIGH', 'MINIMAL'}),
                'google_supports_strict_tool_definition': False,
            },
            'openrouter': {
                'supports_thinking': True,
                'thinking_always_enabled': False,
                'google_supports_thinking_level': True,
                'google_thinking_levels': frozenset({'HIGH', 'MINIMAL'}),
                'google_supports_strict_tool_definition': False,
            },
            'cerebras': {'supports_thinking': False, 'thinking_always_enabled': False},
            'vercel': {
                'supports_thinking': True,
                'thinking_always_enabled': False,
                'google_supports_thinking_level': True,
                'google_thinking_levels': frozenset({'HIGH', 'MINIMAL'}),
                'google_supports_strict_tool_definition': False,
            },
            'sambanova': {},
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_together_qwen():
    profile = TogetherProvider.model_profile('Qwen/Qwen2.5-72B-Instruct-Turbo')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    ('model_name', 'expected'),
    [
        (
            'Qwen/Qwen3.8-27B',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'ignore_streamed_leading_whitespace': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'alibaba/qwen3.6-plus',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'ignore_streamed_leading_whitespace': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'deepseek-ai/DeepSeek-V4-Pro',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_thinking': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'z-ai/glm-5.3',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'zai/glm-5.3',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'openai/gpt-oss-120b',
            snapshot(
                {
                    'json_schema_transformer': _GptOssJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'supports_json_object_output': True,
                    'supported_native_tools': frozenset(
                        {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
                    ),
                    'openai_responses_compact_supports_conversation_fields': False,
                    'default_framing_announcement': 'always',
                    'openai_chat_supports_multiple_system_messages': False,
                    'supports_forced_tool_choice': False,
                    'ignore_streamed_leading_whitespace': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'OpenAI/gpt-oss-20b',
            snapshot(
                {
                    'json_schema_transformer': _GptOssJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'supports_json_object_output': True,
                    'supported_native_tools': frozenset(
                        {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
                    ),
                    'openai_responses_compact_supports_conversation_fields': False,
                    'default_framing_announcement': 'always',
                    'openai_chat_supports_multiple_system_messages': False,
                    'supports_forced_tool_choice': False,
                    'ignore_streamed_leading_whitespace': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'openai/gpt-5.4',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'supports_json_object_output': True,
                    'supports_image_output': True,
                    'supports_thinking': True,
                    'openai_supports_encrypted_reasoning_content': True,
                    'openai_supports_reasoning': True,
                    'openai_supports_reasoning_effort_none': True,
                    'openai_responses_supports_reasoning_context': True,
                    'openai_supports_phase': True,
                    'supported_native_tools': frozenset(
                        {
                            CodeExecutionTool,
                            FileSearchTool,
                            ImageGenerationTool,
                            MCPServerTool,
                            ToolSearchTool,
                            WebSearchTool,
                        }
                    ),
                    'openai_responses_compact_supports_conversation_fields': False,
                    'delegates_unprompted': True,
                    'reinterprets_malformed_inputs': True,
                    'omits_handoff_evidence': True,
                    'ignores_stated_runtime_constraints': True,
                    'may_tokenize_special_tokens_in_content': False,
                }
            ),
        ),
        (
            'meta-models/muse-spark-open',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'may_tokenize_special_tokens_in_content': False,
                }
            ),
        ),
        (
            'meta-llama/Llama-4-Maverick',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'xai/grok-4.7',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supported_image_media_types': frozenset(
                        {'image/jpeg', 'image/png', 'image/vnd.microsoft.icon', 'image/webp', 'image/x-icon'}
                    ),
                    'supports_json_schema_output': True,
                    'supports_json_object_output': True,
                    'supports_thinking': True,
                    'thinking_always_enabled': True,
                    'grok_supports_builtin_tools': True,
                    'grok_reasoning_efforts': frozenset({'high', 'low', 'medium'}),
                    'grok_supports_stop_sequences': False,
                    'grok_default_effort_omitted': True,
                    'needs_sealed_system_blocks': True,
                    'may_tokenize_special_tokens_in_content': False,
                }
            ),
        ),
        # MiniMax documents no `response_format` for these models, so `NativeOutput` is unsupported here:
        # https://platform.minimax.io/docs/api-reference/text-openai-api
        (
            'MiniMaxAI/MiniMax-M3',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'supports_thinking': True,
                    'thinking_enabled_by_default': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'minimax/minimax-m3.1-flash',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'supports_thinking': True,
                    'thinking_always_enabled': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'minimaxai/minimax-m2.7',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'supports_thinking': True,
                    'thinking_always_enabled': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        # A MiniMax id the family profile doesn't describe keeps the OpenAI-compatible default.
        (
            'MiniMaxAI/MiniMax-M2-her',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'supports_json_object_output': True,
                    'supported_native_tools': frozenset(
                        {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
                    ),
                    'openai_responses_compact_supports_conversation_fields': False,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        # Models of the open-weight families that don't reason keep the OpenAI-compatible default:
        # https://github.com/pydantic/pydantic-ai/issues/12096
        (
            'nvidia/nemotron-mini-4b-instruct',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'supports_json_object_output': True,
                    'supported_native_tools': frozenset(
                        {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
                    ),
                    'openai_responses_compact_supports_conversation_fields': False,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'tencent/hy-mt2-7b',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'supports_json_object_output': True,
                    'supported_native_tools': frozenset(
                        {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
                    ),
                    'openai_responses_compact_supports_conversation_fields': False,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
    ],
)
def test_openai_compatible_vendor_family(model_name: str, expected: dict[str, Any]):
    """A `vendor/model` id gets the family its vendor or Hugging Face org names, whatever the case.

    `LiteLLMProvider` shares this resolution; an org without a family profile keeps the generic default.
    """
    profile = OpenAICompatibleProvider.model_profile(model_name)
    assert _normalize(profile) == expected
    assert LiteLLMProvider.model_profile(model_name) == profile


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openai_compatible_groq_route_keeps_json_mode_unset():
    """The `groq/` vendor route resolves `groq_model_profile`, but Groq's JSON mode for every model is set on
    `GroqProvider` alone, so this route doesn't gain `supports_json_object_output`."""
    profile = OpenAICompatibleProvider.model_profile('groq/llama-3.3-70b-versatile')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'groq_supports_reasoning_disable': False,
            'groq_supports_graded_reasoning_effort': False,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    ('model_name', 'expected'),
    [
        (
            'openai/gpt-oss-120b',
            snapshot(
                {
                    'json_schema_transformer': _GptOssJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'supports_json_object_output': True,
                    'supported_native_tools': frozenset(
                        {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
                    ),
                    'openai_responses_compact_supports_conversation_fields': False,
                    'default_framing_announcement': 'always',
                    'openai_chat_supports_multiple_system_messages': False,
                    'supports_forced_tool_choice': False,
                    'ignore_streamed_leading_whitespace': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'moonshotai/Kimi-K3',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'ignore_streamed_leading_whitespace': True,
                    'supports_thinking': True,
                    'needs_sealed_system_blocks': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'meta-models/Muse-Spark-Open',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'deepseek-ai/DeepSeek-V4-Pro',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_thinking': True,
                    'supports_forced_tool_choice': False,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'MiniMaxAI/MiniMax-M3',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'supports_thinking': True,
                    'thinking_enabled_by_default': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'MiniMaxAI/MiniMax-M2.7',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'supports_thinking': True,
                    'thinking_always_enabled': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        # The open-weight families only add thinking flags to Together's defaults:
        # https://github.com/pydantic/pydantic-ai/issues/12096
        (
            'nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_thinking': True,
                    'thinking_enabled_by_default': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_thinking': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'thinkingmachines/Inkling-Small',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_thinking': True,
                    'thinking_enabled_by_default': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'XiaomiMiMo/MiMo-V2.5',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_thinking': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'stepfun/step-5-preview',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_thinking': True,
                    'thinking_always_enabled': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'tencent/Hy3',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_thinking': True,
                    'thinking_enabled_by_default': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        (
            'inclusionAI/Ling-3.1-flash',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_thinking': True,
                    'thinking_enabled_by_default': True,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
        # An NVIDIA model that doesn't reason keeps Together's defaults.
        (
            'nvidia/nemotron-mini-4b-instruct',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'may_tokenize_special_tokens_in_content': True,
                }
            ),
        ),
    ],
)
def test_together_vendor_family(model_name: str, expected: dict[str, Any]):
    """Together resolves Hugging Face org names through the same family map as other gateways."""
    assert _normalize(TogetherProvider.model_profile(model_name)) == expected


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_sambanova_llama():
    profile = SambaNovaProvider.model_profile('Meta-Llama-3.3-70B-Instruct')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'openai_supports_strict_tool_definition': False,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_ovhcloud_llama():
    profile = OVHcloudProvider.model_profile('llama-3.3-70b-instruct')
    assert _normalize(profile) == snapshot(
        {'json_schema_transformer': InlineDefsJsonSchemaTransformer, 'may_tokenize_special_tokens_in_content': True}
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openai_compatible_qwen3_next():
    """Every OpenAI-compatible route that shares `qwen_model_profile` sends Qwen3 Next tool returns as JSON strings."""
    profiles = {
        'openrouter': OpenRouterProvider.model_profile('qwen/qwen3-next-80b-a3b-instruct'),
        'openrouter-thinking': OpenRouterProvider.model_profile('qwen/qwen3-next-80b-a3b-thinking'),
        'together': TogetherProvider.model_profile('Qwen/Qwen3-Next-80B-A3B-Instruct'),
        'fireworks': FireworksProvider.model_profile('accounts/fireworks/models/qwen3-next-80b-a3b-instruct'),
        'nebius': NebiusProvider.model_profile('Qwen/Qwen3-Next-80B-A3B-Instruct'),
        'alibaba': AlibabaProvider.model_profile('qwen3-next-80b-a3b-instruct'),
        'cerebras': CerebrasProvider.model_profile('qwen-3-next-80b'),
        'ollama': OllamaProvider.model_profile('qwen3-next:80b'),
        'vllm': VLLMProvider.model_profile('Qwen/Qwen3-Next-80B-A3B-Instruct'),
        'sambanova': SambaNovaProvider.model_profile('Qwen3-Next-80B-A3B-Instruct'),
    }
    assert {route: _normalize(profile) for route, profile in profiles.items()} == snapshot(
        {
            'openrouter': {
                'json_schema_transformer': _OpenRouterInlineDefsJsonSchemaTransformer,
                'supports_image_input': False,
                'supports_audio_file_input': False,
                'supports_video_input': False,
                'ignore_streamed_leading_whitespace': True,
                'needs_json_string_tool_returns': True,
                'openai_chat_send_back_thinking_parts': 'field',
                'openai_chat_thinking_field': 'reasoning',
                'openai_chat_supports_file_urls': True,
                'openai_chat_supports_web_search': True,
                'openai_chat_supports_max_completion_tokens': False,
                'openrouter_system_messages_precede_generation': False,
                'supports_thinking': True,
                'supports_cache': False,
                'supported_cache_retentions': (),
                'openrouter_supports_cache_control': False,
                'openrouter_supports_trailing_cache_control': True,
                'openrouter_supports_cache_ttl': False,
                'openrouter_supports_tool_cache': False,
                'openrouter_supports_dynamic_instruction_cache': False,
                'openrouter_max_cache_points': None,
                'may_tokenize_special_tokens_in_content': True,
            },
            'openrouter-thinking': {
                'json_schema_transformer': _OpenRouterInlineDefsJsonSchemaTransformer,
                'supports_video_input': False,
                'ignore_streamed_leading_whitespace': True,
                'needs_json_string_tool_returns': True,
                'thinking_always_enabled': True,
                'openrouter_lowest_reasoning_effort': 'minimal',
                'openai_chat_send_back_thinking_parts': 'field',
                'openai_chat_thinking_field': 'reasoning',
                'openai_chat_supports_file_urls': True,
                'openai_chat_supports_web_search': True,
                'openai_chat_supports_max_completion_tokens': False,
                'openrouter_system_messages_precede_generation': False,
                'supports_thinking': True,
                'supports_cache': False,
                'supported_cache_retentions': (),
                'openrouter_supports_cache_control': False,
                'openrouter_supports_trailing_cache_control': True,
                'openrouter_supports_cache_ttl': False,
                'openrouter_supports_tool_cache': False,
                'openrouter_supports_dynamic_instruction_cache': False,
                'openrouter_max_cache_points': None,
                'may_tokenize_special_tokens_in_content': True,
            },
            'together': {
                'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                'ignore_streamed_leading_whitespace': True,
                'needs_json_string_tool_returns': True,
                'may_tokenize_special_tokens_in_content': True,
            },
            'fireworks': {
                'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                'ignore_streamed_leading_whitespace': True,
                'needs_json_string_tool_returns': True,
                'supports_json_schema_output': True,
            },
            'nebius': {
                'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                'ignore_streamed_leading_whitespace': True,
                'needs_json_string_tool_returns': True,
                'may_tokenize_special_tokens_in_content': True,
            },
            'alibaba': {
                'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                'openai_chat_supports_document_input': False,
                'ignore_streamed_leading_whitespace': True,
                'needs_json_string_tool_returns': True,
            },
            'cerebras': {
                'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                'ignore_streamed_leading_whitespace': True,
                'needs_json_string_tool_returns': True,
                'openai_unsupported_model_settings': ('logit_bias',),
                'may_tokenize_special_tokens_in_content': True,
            },
            'ollama': {
                'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                'ignore_streamed_leading_whitespace': True,
                'needs_json_string_tool_returns': True,
                'openai_chat_thinking_field': 'reasoning',
                'openai_supports_strict_tool_definition': False,
                'supports_json_schema_output': True,
                'supports_json_object_output': True,
                'openai_chat_supports_max_completion_tokens': False,
                'may_tokenize_special_tokens_in_content': True,
            },
            'vllm': {
                'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                'ignore_streamed_leading_whitespace': True,
                'needs_json_string_tool_returns': True,
                'openai_chat_supports_document_input': False,
                'openai_chat_supports_multiple_system_messages': False,
                'supports_json_schema_output': True,
                'supports_json_object_output': True,
                'native_output_requires_schema_in_instructions': True,
                'openai_chat_thinking_summary_false_body': {'include_reasoning': False},
                'may_tokenize_special_tokens_in_content': True,
            },
            'sambanova': {
                'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                'ignore_streamed_leading_whitespace': True,
                'needs_json_string_tool_returns': True,
                'openai_supports_strict_tool_definition': False,
                'supports_json_schema_output': True,
                'supports_json_object_output': True,
                'may_tokenize_special_tokens_in_content': True,
            },
        }
    )


@pytest.mark.skipif(not bedrock_imports(), reason='bedrock not installed')
def test_bedrock_qwen3_next():
    profile = BedrockProvider.model_profile('qwen.qwen3-next-80b-a3b')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': _BedrockJsonSchemaTransformerWithoutContains,
            'ignore_streamed_leading_whitespace': True,
            'needs_json_string_tool_returns': True,
            'supported_native_tools': frozenset(),
            'bedrock_supports_leading_assistant_message': True,
            'bedrock_thinking_variant': 'qwen',
            'bedrock_supports_stop_sequences': False,
            'supports_thinking': True,
            'supports_json_schema_output': True,
            'bedrock_supports_strict_tool_definition': True,
            'bedrock_supported_media_kinds_in_tool_returns': frozenset(),
            'supports_video_input': False,
        }
    )


@pytest.mark.skipif(not groq_imports(), reason='groq not installed')
def test_groq_qwen3_next():
    profile = GroqProvider.model_profile('qwen/qwen3-next-80b')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'needs_json_string_tool_returns': True,
            'supports_thinking': True,
            'groq_supports_reasoning_disable': True,
            'groq_supports_graded_reasoning_effort': False,
            'supports_inline_system_prompts': True,
            'supports_json_object_output': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not huggingface_imports(), reason='huggingface not installed')
def test_huggingface_qwen3_next():
    profile = HuggingFaceProvider.model_profile('Qwen/Qwen3-Next-80B-A3B-Instruct')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'needs_json_string_tool_returns': True,
            'supports_inline_system_prompts': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_alibaba_qwen():
    profile = AlibabaProvider.model_profile('qwen3-235b-a22b-thinking-2507')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'openai_chat_supports_document_input': False,
            'ignore_streamed_leading_whitespace': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_alibaba_qwen_audio():
    """Alibaba audio models get `openai_chat_audio_input_encoding='uri'`."""

    profile = AlibabaProvider.model_profile('qwen3-audio-0809-online')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'openai_chat_supports_document_input': False,
            'ignore_streamed_leading_whitespace': True,
        }
    )


# =============================================================================
# Default-only providers (no per-model variation in the profile function)
# =============================================================================


@pytest.mark.skipif(not anthropic_imports(), reason='anthropic not installed')
def test_anthropic_unknown_model_returns_some_profile():
    """Anthropic profile function returns *something* for unknown names — locks the default."""
    profile = AnthropicProvider.model_profile('some-future-claude')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': AnthropicJsonSchemaTransformer,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'supports_thinking': True,
            'mimics_assistant_message_formatting': True,
            'drops_carried_thinking': True,
            'default_cache_retention': timedelta(seconds=300),
            'thinking_tags': ('<thinking>', '</thinking>'),
            'anthropic_supports_max_effort': True,
            'anthropic_disallows_temperature_with_top_p': False,
            'anthropic_restricts_sampling_with_thinking': False,
            'forced_tool_choice_disables_thinking': True,
            'anthropic_disables_thinking_with_between_tools': False,
            'anthropic_distrusts_system_after_tool_result': False,
            'needs_sealed_system_blocks': False,
            'anthropic_disallows_top_effort_when_thinking_disabled': False,
            'anthropic_binds_thinking_blocks': False,
            'anthropic_max_output_tokens': None,
            'anthropic_rejects_max_tokens_beyond_context_window': False,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, MCPServerTool, MemoryTool, WebFetchTool, WebSearchTool}
            ),
            'supports_cache': True,
            'supported_cache_retentions': ('5m', '1h'),
            'anthropic_enforces_strict_schema_limits': True,
            'supports_compaction_on_demand': False,
            'supports_auto_cache': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_meta_muse():
    assert _normalize(MetaProvider.model_profile('muse-spark-1.3')) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_forced_tool_choice': False,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'thinking_enabled_by_default': True,
            'openai_reasoning_efforts': frozenset({'high', 'low', 'max', 'medium', 'minimal', 'xhigh'}),
            'openai_supports_encrypted_reasoning_content': True,
            'openai_supports_phase': True,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'openai_chat_supports_web_search': True,
            'supported_native_tools': frozenset({WebSearchTool}),
            'context_window': 1048576,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_openai_provider_muse_route():
    """A Muse id on an OpenAI-compatible route turns forced tool choice off."""
    assert _normalize(OpenAIProvider.model_profile('meta/muse-spark-open')) == snapshot(
        {
            'json_schema_transformer': _OpenAIJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_inline_system_prompts': True,
            'openai_responses_compact_supports_conversation_fields': False,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
            ),
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'tool_addition_mode': 'with_definitions',
            'tool_deferral_mode': 'with_tool_search',
            'supports_cache': False,
            'supported_cache_retentions': (),
            'supports_audio_file_input': False,
            'openai_responses_supports_audio_input': False,
            'openai_responses_supports_max_reasoning_effort': False,
            'openai_chat_supports_allowed_tools': True,
            'openai_responses_rejects_cut_off_reasoning': True,
            'openai_responses_background_items_expire': True,
            'openai_supports_batch_api': True,
            'supports_compaction_on_demand': True,
            'compaction_instructions': 'system_prompt',
            'rejects_unpaired_tool_calls': True,
            'may_tokenize_special_tokens_in_content': False,
            'supports_forced_tool_choice': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_meta_non_text_model():
    """Image and transcription models only get the endpoint-wide facts, not the Muse text-model profile."""
    assert _normalize(MetaProvider.model_profile('muse-image-1.0')) == snapshot(
        {'json_schema_transformer': OpenAIJsonSchemaTransformer, 'supports_forced_tool_choice': False}
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_moonshotai_kimi():
    profile = MoonshotAIProvider.model_profile('kimi-k2-0905')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_object_output': True,
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'openai_chat_thinking_field': 'reasoning_content',
            'openai_chat_send_back_thinking_parts': 'field',
            'supports_forced_tool_choice': False,
            'openai_chat_supports_max_reasoning_effort': False,
        }
    )


# =============================================================================
# GitHub Models — multi-lab routing via OpenAIChatModel, 2-layer merge
# =============================================================================


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_github_openai_bare_name():
    """Bare model names (no `/` prefix) route to `openai_model_profile`."""

    profile = GitHubProvider.model_profile('gpt-5.4')  # pyright: ignore[reportDeprecated]
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_image_output': True,
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_thinking': True,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, ToolSearchTool, WebSearchTool}
            ),
            'openai_supports_encrypted_reasoning_content': True,
            'openai_supports_reasoning': True,
            'openai_responses_supports_reasoning_context': True,
            'openai_supports_reasoning_effort_none': True,
            'openai_supports_phase': True,
            'openai_responses_compact_supports_conversation_fields': False,
            'delegates_unprompted': True,
            'reinterprets_malformed_inputs': True,
            'omits_handoff_evidence': True,
            'ignores_stated_runtime_constraints': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_github_xai_grok():
    profile = GitHubProvider.model_profile('xai/grok-4')  # pyright: ignore[reportDeprecated]
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supported_image_media_types': frozenset(
                {'image/jpeg', 'image/png', 'image/vnd.microsoft.icon', 'image/webp', 'image/x-icon'}
            ),
            'supports_json_object_output': True,
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'grok_supports_builtin_tools': True,
            'grok_supports_stop_sequences': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_github_meta_llama():
    profile = GitHubProvider.model_profile('meta/llama-3.3-70b-instruct')  # pyright: ignore[reportDeprecated]
    assert _normalize(profile) == snapshot({'json_schema_transformer': InlineDefsJsonSchemaTransformer})


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_github_deepseek():
    profile = GitHubProvider.model_profile('deepseek/deepseek-r1')  # pyright: ignore[reportDeprecated]
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'ignore_streamed_leading_whitespace': True,
        }
    )


# =============================================================================
# Vercel — multi-lab routing via OpenAIChatModel
# =============================================================================


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_vercel_unknown_bare_name():
    """Bare names get OpenAI transformer overlay only."""

    profile = VercelProvider.model_profile('gpt-5.4')
    assert _normalize(profile) == snapshot(
        {'json_schema_transformer': OpenAIJsonSchemaTransformer, 'may_tokenize_special_tokens_in_content': False}
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize('model_name', ['moonshotai/kimi-k3', 'moonshotai/kimi-k3.1-pro'])
def test_vercel_moonshotai_kimi(model_name: str):
    profile = _normalize(VercelProvider.model_profile(model_name))
    # Only Kimi K3 seals its system blocks, not the unmeasured K3.1 Pro; see `test_moonshotai.py`.
    assert profile.pop('needs_sealed_system_blocks', False) is (model_name == 'moonshotai/kimi-k3')
    assert profile == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'supports_thinking': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_vercel_anthropic_claude_sonnet():
    profile = VercelProvider.model_profile('anthropic/claude-sonnet-4-6')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'mimics_assistant_message_formatting': True,
            'drops_carried_thinking': True,
            'supports_thinking': True,
            'thinking_tags': ('<thinking>', '</thinking>'),
            'forced_tool_choice_disables_thinking': True,
            'anthropic_supports_adaptive_thinking': True,
            'anthropic_supports_effort': True,
            'anthropic_supports_dynamic_filtering': True,
            'anthropic_supports_max_effort': True,
            'anthropic_disallows_temperature_with_top_p': True,
            'anthropic_restricts_sampling_with_thinking': True,
            'anthropic_disallows_top_effort_when_thinking_disabled': False,
            'anthropic_disables_thinking_with_between_tools': False,
            'anthropic_distrusts_system_after_tool_result': False,
            'needs_sealed_system_blocks': True,
            'anthropic_default_code_execution_tool_version': '20260120',
            'anthropic_supported_code_execution_tool_versions': ('20250825', '20260120'),
            'anthropic_binds_thinking_blocks': False,
            'anthropic_max_output_tokens': 128000,
            'anthropic_rejects_max_tokens_beyond_context_window': False,
            'supported_native_tools': frozenset(
                {AdvisorTool, CodeExecutionTool, MCPServerTool, MemoryTool, ToolSearchTool, WebFetchTool, WebSearchTool}
            ),
            'tool_deferral_mode': 'standalone',
            'default_framing_announcement': 'always',
            'may_tokenize_special_tokens_in_content': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_vercel_openai_gpt():
    profile = VercelProvider.model_profile('openai/gpt-5.4')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_image_output': True,
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_thinking': True,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, ToolSearchTool, WebSearchTool}
            ),
            'openai_supports_encrypted_reasoning_content': True,
            'openai_supports_reasoning': True,
            'openai_responses_supports_reasoning_context': True,
            'openai_supports_reasoning_effort_none': True,
            'openai_supports_phase': True,
            'openai_responses_compact_supports_conversation_fields': False,
            'delegates_unprompted': True,
            'reinterprets_malformed_inputs': True,
            'omits_handoff_evidence': True,
            'ignores_stated_runtime_constraints': True,
            'may_tokenize_special_tokens_in_content': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_vercel_vertex_gemini():
    """Vercel routes `vertex/...` through `google_cloud_model_profile`, which adds the TIFF images Vertex AI reads.

    The Word and Excel narrowing is `GoogleModel`'s, where Vertex AI's 400 was recorded, so it stays out of here.
    """

    profile = VercelProvider.model_profile('vertex/gemini-3.0-pro')
    assert _normalize(profile) == snapshot(
        {
            'supports_tool_return_schema': True,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'json_schema_transformer': GoogleJsonSchemaTransformer,
            'supports_video_input': True,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'thinking_enabled_by_default': True,
            'google_supports_tool_combination': True,
            'google_supports_server_side_tool_invocations': True,
            'google_supported_mime_types_in_tool_returns': (
                'image/png',
                'image/jpeg',
                'image/webp',
                'application/pdf',
                'text/plain',
            ),
            'google_supports_strict_tool_definition': True,
            'google_web_search_billed_per_prompt': False,
            'google_supports_penalties': True,
            'google_supports_computer_use': False,
            'supported_image_media_types': frozenset(
                {
                    'image/avif',
                    'image/bmp',
                    'image/gif',
                    'image/heic',
                    'image/heif',
                    'image/jpeg',
                    'image/png',
                    'image/tiff',
                    'image/webp',
                }
            ),
            'may_tokenize_special_tokens_in_content': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_vercel_xai_grok():
    profile = VercelProvider.model_profile('xai/grok-4')
    assert _normalize(profile) == snapshot(
        {
            'supports_json_schema_output': True,
            'supported_image_media_types': frozenset(
                {'image/jpeg', 'image/png', 'image/vnd.microsoft.icon', 'image/webp', 'image/x-icon'}
            ),
            'supports_json_object_output': True,
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'grok_supports_builtin_tools': True,
            'grok_supports_stop_sequences': False,
            'may_tokenize_special_tokens_in_content': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_vercel_groq_gpt_oss():
    """Vercel routes `groq/...` through `groq_model_profile` (#7550).

    The suffix after the first `/` keeps its own `openai/gpt-oss` prefix, which is what
    `groq_model_profile` gates on.
    """

    profile = VercelProvider.model_profile('groq/openai/gpt-oss-120b')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'groq_supports_reasoning_disable': False,
            'groq_supports_graded_reasoning_effort': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


# =============================================================================
# Heroku — routes model names through family profiles (issue #6022)
# =============================================================================


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_heroku_returns_openai_transformer():
    """Heroku routes the model name through its family profile (here: Anthropic),
    merged onto the OpenAI-compatible base so thinking isn't dropped (#6022)."""

    profile = HerokuProvider.model_profile('claude-sonnet-4-6')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'thinking_tags': ('<thinking>', '</thinking>'),
            'mimics_assistant_message_formatting': True,
            'drops_carried_thinking': True,
            'supports_json_schema_output': True,
            'supports_thinking': True,
            'forced_tool_choice_disables_thinking': True,
            'anthropic_supports_adaptive_thinking': True,
            'anthropic_supports_effort': True,
            'anthropic_supports_dynamic_filtering': True,
            'anthropic_supports_max_effort': True,
            'anthropic_disallows_temperature_with_top_p': True,
            'anthropic_restricts_sampling_with_thinking': True,
            'anthropic_disallows_top_effort_when_thinking_disabled': False,
            'anthropic_disables_thinking_with_between_tools': False,
            'anthropic_distrusts_system_after_tool_result': False,
            'needs_sealed_system_blocks': True,
            'anthropic_default_code_execution_tool_version': '20260120',
            'anthropic_supported_code_execution_tool_versions': ('20250825', '20260120'),
            'anthropic_binds_thinking_blocks': False,
            'anthropic_max_output_tokens': 128000,
            'anthropic_rejects_max_tokens_beyond_context_window': False,
            'supported_native_tools': frozenset(
                {AdvisorTool, CodeExecutionTool, MCPServerTool, MemoryTool, ToolSearchTool, WebFetchTool, WebSearchTool}
            ),
            'tool_deferral_mode': 'standalone',
            'default_framing_announcement': 'always',
            'may_tokenize_special_tokens_in_content': False,
        }
    )


# =============================================================================
# Nebius — multi-lab routing
# =============================================================================


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_nebius_bare_name():
    profile = NebiusProvider.model_profile('some-model')
    assert _normalize(profile) == snapshot(
        {'json_schema_transformer': OpenAIJsonSchemaTransformer, 'may_tokenize_special_tokens_in_content': True}
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_nebius_meta_llama():
    profile = NebiusProvider.model_profile('meta-llama/Llama-3.3-70B-Instruct')
    assert _normalize(profile) == snapshot(
        {'json_schema_transformer': InlineDefsJsonSchemaTransformer, 'may_tokenize_special_tokens_in_content': True}
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_nebius_deepseek():
    profile = NebiusProvider.model_profile('deepseek-ai/DeepSeek-R1')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'ignore_streamed_leading_whitespace': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_nebius_qwen():
    profile = NebiusProvider.model_profile('Qwen/Qwen3-235B-A22B')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_nebius_moonshotai():
    profile = NebiusProvider.model_profile('moonshotai/Kimi-K2-Instruct-0905')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


# =============================================================================
# Otari — multi-provider gateway, `provider:model` names
# =============================================================================


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_otari_routing_policy_name():
    profile = OtariProvider.model_profile('my-routing-policy')
    assert _normalize(profile) == snapshot(
        {'json_schema_transformer': OpenAIJsonSchemaTransformer, 'may_tokenize_special_tokens_in_content': True}
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_otari_anthropic():
    """`provider:model` and the catalogue's `creator/model` name the same family."""
    profile = OtariProvider.model_profile('anthropic:claude-sonnet-5-5')
    assert profile == OtariProvider.model_profile('anthropic/claude-sonnet-5-5')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'thinking_tags': ('<thinking>', '</thinking>'),
            'mimics_assistant_message_formatting': True,
            'drops_carried_thinking': True,
            'supports_json_schema_output': True,
            'supports_thinking': True,
            'thinking_enabled_by_default': True,
            'forced_tool_choice_disables_thinking': True,
            'anthropic_supports_adaptive_thinking': True,
            'anthropic_supports_effort': True,
            'anthropic_supports_dynamic_filtering': True,
            'anthropic_supports_xhigh_effort': True,
            'anthropic_supports_max_effort': True,
            'anthropic_disallows_budget_thinking': True,
            'anthropic_disallows_sampling_settings': True,
            'anthropic_disallows_temperature_with_top_p': False,
            'anthropic_restricts_sampling_with_thinking': True,
            'anthropic_disallows_top_effort_when_thinking_disabled': True,
            'anthropic_disables_thinking_with_between_tools': True,
            'anthropic_distrusts_system_after_tool_result': False,
            'needs_sealed_system_blocks': True,
            'anthropic_default_code_execution_tool_version': '20260120',
            'anthropic_supported_code_execution_tool_versions': ('20250825', '20260120'),
            'anthropic_supports_task_budgets': True,
            'supports_forced_tool_choice': False,
            'anthropic_binds_thinking_blocks': True,
            'anthropic_max_output_tokens': 128000,
            'anthropic_rejects_max_tokens_beyond_context_window': False,
            'supported_native_tools': frozenset(
                {AdvisorTool, CodeExecutionTool, MCPServerTool, MemoryTool, ToolSearchTool, WebFetchTool, WebSearchTool}
            ),
            'tool_deferral_mode': 'standalone',
            'may_tokenize_special_tokens_in_content': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_otari_gemini():
    """Otari's own `gemini` provider id gets the Google family profile."""
    profile = OtariProvider.model_profile('gemini:gemini-2.5-flash')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': GoogleJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_tool_return_schema': True,
            'supports_video_input': True,
            'supports_thinking': True,
            'thinking_enabled_by_default': True,
            'google_supports_thinking_level': False,
            'google_supports_strict_tool_definition': True,
            'google_web_search_billed_per_prompt': True,
            'google_supports_penalties': True,
            'google_supports_computer_use': False,
            'supported_image_media_types': frozenset(
                {
                    'image/avif',
                    'image/bmp',
                    'image/gif',
                    'image/heic',
                    'image/heif',
                    'image/jpeg',
                    'image/png',
                    'image/webp',
                }
            ),
            'supported_document_media_types': frozenset(
                {
                    'application/pdf',
                    'application/vnd.openxmlformats-officedocument.presentationml.presentation',
                    'text/csv',
                    'text/html',
                    'text/markdown',
                    'text/plain',
                }
            ),
            'may_tokenize_special_tokens_in_content': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_otari_claude_on_vertex():
    """A host of many vendors' models, like `vertexai`, doesn't pick the family: Claude on Vertex isn't Gemini."""
    profile = OtariProvider.model_profile('vertexai:claude-sonnet-5-5')
    assert _normalize(profile) == snapshot(
        {'json_schema_transformer': OpenAIJsonSchemaTransformer, 'may_tokenize_special_tokens_in_content': False}
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_otari_gpt_oss_on_groq():
    """The vendor after a host names the family."""
    profile = OtariProvider.model_profile('groq:openai/gpt-oss-120b')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': _GptOssJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
            ),
            'openai_responses_compact_supports_conversation_fields': False,
            'default_framing_announcement': 'always',
            'openai_chat_supports_multiple_system_messages': False,
            'supports_forced_tool_choice': False,
            'ignore_streamed_leading_whitespace': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_otari_open_weight_model():
    profile = OtariProvider.model_profile('together:qwen/qwen3.8-27b')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


# =============================================================================
# Sarvam — its own models and open weights, under its own IDs
# =============================================================================


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    ('model_name', 'expected'),
    [
        pytest.param(
            'new-model',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'openai_chat_supports_document_input': False,
                    'supports_audio_file_input': False,
                    'openai_unsupported_model_settings': ('logit_bias',),
                }
            ),
            id='unknown',
        ),
        pytest.param(
            'sarvam-105b',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'openai_chat_supports_document_input': False,
                    'supports_audio_file_input': False,
                    'openai_unsupported_model_settings': ('logit_bias',),
                    'supports_thinking': True,
                    'thinking_enabled_by_default': True,
                    'openai_reasoning_efforts': frozenset({'high', 'low', 'medium', 'none'}),
                    'supports_image_input': False,
                    'ignore_streamed_leading_whitespace': True,
                    'context_window': 128000,
                    'forced_tool_choice_disables_thinking': True,
                    'default_structured_output_mode': 'prompted',
                }
            ),
            id='sarvam-105b',
        ),
        pytest.param(
            'sarvam-105b-conversations',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'openai_chat_supports_document_input': False,
                    'supports_audio_file_input': False,
                    'openai_unsupported_model_settings': ('logit_bias',),
                    'supports_image_input': False,
                    'supports_json_object_output': True,
                    'context_window': 32000,
                    'supports_forced_tool_choice': False,
                }
            ),
            id='sarvam-105b-conversations',
        ),
        pytest.param(
            'qwen38-27b',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'openai_chat_supports_document_input': False,
                    'supports_audio_file_input': False,
                    'openai_unsupported_model_settings': ('logit_bias',),
                    'ignore_streamed_leading_whitespace': True,
                    'supports_thinking': True,
                    'thinking_enabled_by_default': True,
                    'openai_reasoning_efforts': frozenset({'high', 'low', 'medium', 'none'}),
                    'context_window': 262144,
                    'forced_tool_choice_disables_thinking': True,
                    'default_structured_output_mode': 'prompted',
                }
            ),
            id='qwen',
        ),
        pytest.param(
            'glm5.3',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'openai_chat_supports_document_input': False,
                    'supports_audio_file_input': False,
                    'openai_unsupported_model_settings': ('logit_bias',),
                    'supports_thinking': True,
                    'thinking_always_enabled': True,
                    'thinking_enabled_by_default': True,
                    'openai_reasoning_efforts': frozenset({'high', 'low', 'max'}),
                    'openai_chat_supports_max_reasoning_effort': True,
                    'supports_json_object_output': True,
                    'supports_image_input': False,
                    'context_window': 1048576,
                }
            ),
            id='glm',
        ),
        pytest.param(
            'glm5.3-flash',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'openai_chat_supports_document_input': False,
                    'supports_audio_file_input': False,
                    'openai_unsupported_model_settings': ('logit_bias',),
                    'supports_thinking': True,
                    'thinking_always_enabled': True,
                    'thinking_enabled_by_default': True,
                    'openai_reasoning_efforts': frozenset({'high', 'low', 'max'}),
                    'openai_chat_supports_max_reasoning_effort': True,
                    'supports_json_object_output': True,
                    'supports_image_input': True,
                    'context_window': 1048576,
                }
            ),
            id='glm-flash',
        ),
        pytest.param(
            'gemma4',
            snapshot(
                {
                    'json_schema_transformer': InlineDefsJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'openai_chat_supports_document_input': False,
                    'supports_audio_file_input': False,
                    'openai_unsupported_model_settings': ('logit_bias',),
                    'supports_thinking': True,
                    'openai_reasoning_efforts': frozenset({'high', 'low', 'max', 'none'}),
                    'openai_chat_supports_max_reasoning_effort': True,
                    'supports_json_object_output': True,
                    'context_window': 262144,
                    'supports_forced_tool_choice': False,
                }
            ),
            id='gemma',
        ),
        pytest.param(
            'deepseekv4.1-flash-1214',
            snapshot(
                {
                    'json_schema_transformer': OpenAIJsonSchemaTransformer,
                    'supports_json_schema_output': True,
                    'openai_chat_supports_document_input': False,
                    'supports_audio_file_input': False,
                    'openai_unsupported_model_settings': ('logit_bias',),
                    'supports_thinking': True,
                    'thinking_enabled_by_default': True,
                    'openai_reasoning_efforts': frozenset({'high', 'low', 'max', 'none'}),
                    'openai_chat_supports_max_reasoning_effort': True,
                    'supports_json_object_output': True,
                    'context_window': 1048576,
                }
            ),
            id='deepseek',
        ),
    ],
)
def test_sarvam(model_name: str, expected: dict[str, object]):
    assert _normalize(SarvamProvider.model_profile(model_name)) == expected
    assert SarvamProvider.model_profile(model_name.upper()) == SarvamProvider.model_profile(model_name)


# =============================================================================
# Stav — multi-lab routing
# =============================================================================


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_stav_bare_name():
    profile = StavProvider.model_profile('auto')
    assert _normalize(profile) == snapshot(
        {'json_schema_transformer': OpenAIJsonSchemaTransformer, 'may_tokenize_special_tokens_in_content': True}
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_stav_deepseek():
    profile = StavProvider.model_profile('deepseek-ai/deepseek-v4-flash-0731')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_thinking': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_stav_mistral():
    profile = StavProvider.model_profile('mistral-ai/mistral-large-4')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'tool_call_id_length': 9,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_stav_gpt_oss():
    profile = StavProvider.model_profile('openai/gpt-oss-120b')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': _GptOssJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
            ),
            'openai_responses_compact_supports_conversation_fields': False,
            'default_framing_announcement': 'always',
            'openai_chat_supports_multiple_system_messages': False,
            'supports_forced_tool_choice': False,
            'ignore_streamed_leading_whitespace': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_stav_openai():
    profile = StavProvider.model_profile('openai/gpt-5-mini')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supports_image_output': True,
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'openai_supports_encrypted_reasoning_content': True,
            'openai_supports_reasoning': True,
            'thinking_enabled_by_default': True,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
            ),
            'openai_reasoning_efforts': frozenset({'high', 'low', 'medium', 'minimal'}),
            'openai_responses_compact_supports_conversation_fields': False,
            'delegates_unprompted': True,
            'reinterprets_malformed_inputs': True,
            'omits_handoff_evidence': True,
            'ignores_stated_runtime_constraints': True,
            'may_tokenize_special_tokens_in_content': False,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_stav_anthropic():
    profile = StavProvider.model_profile('anthropic/claude-sonnet-4-5')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supported_image_media_types': frozenset({'image/gif', 'image/jpeg', 'image/png', 'image/webp'}),
            'thinking_tags': ('<thinking>', '</thinking>'),
            'mimics_assistant_message_formatting': True,
            'drops_carried_thinking': True,
            'supports_json_schema_output': True,
            'supports_thinking': True,
            'forced_tool_choice_disables_thinking': True,
            'anthropic_supports_max_effort': True,
            'anthropic_disallows_temperature_with_top_p': True,
            'anthropic_restricts_sampling_with_thinking': True,
            'anthropic_disallows_top_effort_when_thinking_disabled': False,
            'anthropic_disables_thinking_with_between_tools': False,
            'anthropic_distrusts_system_after_tool_result': False,
            'needs_sealed_system_blocks': False,
            'anthropic_default_code_execution_tool_version': '20260120',
            'anthropic_supported_code_execution_tool_versions': ('20250825', '20260120'),
            'anthropic_binds_thinking_blocks': False,
            'anthropic_max_output_tokens': 64000,
            'anthropic_rejects_max_tokens_beyond_context_window': False,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, MCPServerTool, MemoryTool, ToolSearchTool, WebFetchTool, WebSearchTool}
            ),
            'tool_deferral_mode': 'standalone',
            'may_tokenize_special_tokens_in_content': False,
        }
    )


# =============================================================================
# Crusoe — multi-lab routing, structured output forced on for every model
# =============================================================================


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_crusoe_bare_name():
    profile = CrusoeProvider.model_profile('some-model')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_crusoe_meta_llama():
    profile = CrusoeProvider.model_profile('meta-llama/Llama-3.3-70B-Instruct')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_crusoe_deepseek():
    profile = CrusoeProvider.model_profile('deepseek-ai/DeepSeek-V3-0324')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_crusoe_qwen():
    """Qwen on Crusoe takes a system message only at index 0, so its leading system messages are merged into one.

    It rejects any non-leading system message too, so `supports_inline_system_prompts` stays unset and mid-conversation
    system prompts stay in the user turn.
    """
    profile = CrusoeProvider.model_profile('Qwen/Qwen3.8-27B')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'openai_chat_supports_multiple_system_messages': False,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_crusoe_zai():
    """GLM's own profile doesn't claim structured output support; the Crusoe overlay adds it."""

    profile = CrusoeProvider.model_profile('zai/GLM-5.2')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'supports_thinking': True,
            'zai_supports_reasoning_effort': True,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
def test_crusoe_harmony():
    """gpt-oss on Crusoe keeps the `<system>` rendering its own profile asks for, as on every host."""
    profile = CrusoeProvider.model_profile('openai/gpt-oss-120b')
    assert profile is not None
    assert profile.get('supports_inline_system_prompts') is False
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': _GptOssJsonSchemaTransformer,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'supported_native_tools': frozenset(
                {CodeExecutionTool, FileSearchTool, ImageGenerationTool, MCPServerTool, WebSearchTool}
            ),
            'openai_responses_compact_supports_conversation_fields': False,
            'default_framing_announcement': 'always',
            'openai_chat_supports_multiple_system_messages': False,
            'supports_forced_tool_choice': False,
            'ignore_streamed_leading_whitespace': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


# =============================================================================
# Hugging Face — multi-lab routing, no OpenAI overlay
# =============================================================================


@pytest.mark.skipif(not huggingface_imports(), reason='huggingface not installed')
def test_huggingface_bare_name_only_gets_the_route_flag():
    """HF requires `provider/model` form; a bare name has no family profile."""

    assert _normalize(HuggingFaceProvider.model_profile('some-model')) == {
        'may_tokenize_special_tokens_in_content': True
    }


@pytest.mark.skipif(not huggingface_imports(), reason='huggingface not installed')
def test_huggingface_meta_llama():
    profile = HuggingFaceProvider.model_profile('meta-llama/Llama-3.3-70B-Instruct')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'supports_inline_system_prompts': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not huggingface_imports(), reason='huggingface not installed')
def test_huggingface_deepseek():
    profile = HuggingFaceProvider.model_profile('deepseek-ai/DeepSeek-R1')
    assert _normalize(profile) == snapshot(
        {
            'supports_thinking': True,
            'thinking_always_enabled': True,
            'ignore_streamed_leading_whitespace': True,
            'supports_inline_system_prompts': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not huggingface_imports(), reason='huggingface not installed')
def test_huggingface_qwen():
    profile = HuggingFaceProvider.model_profile('Qwen/Qwen3-235B-A22B')
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'ignore_streamed_leading_whitespace': True,
            'supports_inline_system_prompts': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not huggingface_imports(), reason='huggingface not installed')
def test_huggingface_moonshotai():
    profile = HuggingFaceProvider.model_profile('moonshotai/Kimi-K2-Instruct-0905')
    assert _normalize(profile) == snapshot(
        {
            'ignore_streamed_leading_whitespace': True,
            'supports_inline_system_prompts': True,
            'may_tokenize_special_tokens_in_content': True,
        }
    )


@pytest.mark.skipif(not huggingface_imports(), reason='huggingface not installed')
def test_huggingface_unknown_provider_only_gets_the_route_flag():
    """Unknown provider prefix: no fallback overlay like other gateways."""

    assert _normalize(HuggingFaceProvider.model_profile('unknown/some-model')) == {
        'may_tokenize_special_tokens_in_content': True
    }


@pytest.mark.skipif(not anthropic_imports(), reason='anthropic not installed')
@pytest.mark.parametrize(
    'model_name,supported',
    [
        ('claude-opus-5', True),
        ('claude-opus-4-8', True),
        ('claude-fable-5', True),
        ('claude-fable-5-1', True),
        # Serves the `system` role but rejects tool deltas — the two capabilities are independent.
        ('claude-sonnet-5', False),
        ('claude-sonnet-4-6', False),
        ('claude-haiku-4-5', False),
        ('claude-opus-4-7', False),
        ('claude-opus-4-6', False),
    ],
)
def test_anthropic_tool_availability_delta_support(model_name: str, supported: bool):
    """Pins the live-verified per-model matrix for `tool_addition` / `tool_removal`.

    Not derivable from a version cutoff: `claude-sonnet-5` is newer than `claude-opus-4-8` and rejects
    the blocks, so every entry was checked against the API rather than inferred.
    """
    profile = AnthropicProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('tool_addition_mode') == ('by_reference' if supported else None)


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    'model_name',
    ['gpt-5.6', 'gpt-5.6-sol', 'gpt-5.5', 'gpt-5.4', 'gpt-5.4-mini', 'gpt-5.1', 'gpt-5', 'gpt-4.1', 'gpt-4o'],
)
def test_openai_tool_availability_delta_support(model_name: str):
    """Every model on the first-party provider gets Responses `additional_tools`, including old ones.

    OpenAI documents a model restriction for the sibling `tool_search` tool and none for this item, and
    13 models from `gpt-4o-mini` up each called a tool that only an `additional_tools` item declared,
    against a control with the item removed that never did. A previous version of this test pinned
    `gpt-5.4` and `gpt-5` as unsupported on the strength of a probe whose prompt named the tool and asked
    for it by name — which a model that never received the declaration can satisfy from the prompt alone.

    The gate that remains is the provider, not the model: `openai_model_profile` is shared with
    OpenAI-compatible endpoints that speak the Responses API without necessarily implementing the item,
    and they keep the `False` default.
    """

    profile = OpenAIProvider.model_profile(model_name)
    assert profile is not None
    assert profile.get('tool_addition_mode') == 'with_definitions'


def test_openai_compatible_endpoints_do_not_get_tool_availability_delta():
    """The shared model profile stays off, so only the first-party provider opts in.

    `additional_tools` is measured against OpenAI itself; an Azure, OpenRouter or vLLM deployment speaking
    the same API hasn't been, and sending an item it doesn't implement would drop an availability change
    silently rather than loudly.
    """
    profile = openai_model_profile('gpt-5.6')
    assert profile.get('tool_addition_mode') is None
    assert profile.get('openai_responses_tool_choice_accepts_additional_tools') is None


_RouteProvider = Literal[
    'anthropic',
    'bedrock',
    'cerebras',
    'deepseek',
    'github-copilot',
    'groq',
    'heroku',
    'litellm',
    'nebius',
    'ollama',
    'openrouter',
    'otari',
    'snowflake',
    'stav',
    'together',
    'vercel',
]
"""The provider names the forced-tool-choice route tests use."""


def _route_provider(provider_name: _RouteProvider) -> type[Provider[Any]]:  # noqa: C901
    """The provider class behind a route name in the forced-tool-choice route tests below.

    Only the requested class is looked up, so a test needs only the extras of the routes it uses.
    """
    match provider_name:
        case 'anthropic':
            return AnthropicProvider
        case 'bedrock':
            return BedrockProvider
        case 'cerebras':
            return CerebrasProvider
        case 'deepseek':
            return DeepSeekProvider
        case 'github-copilot':
            return GitHubCopilotProvider
        case 'groq':
            return GroqProvider
        case 'heroku':
            return HerokuProvider
        case 'litellm':
            return LiteLLMProvider
        case 'nebius':
            return NebiusProvider
        case 'ollama':
            return OllamaProvider
        case 'openrouter':
            return OpenRouterProvider
        case 'otari':
            return OtariProvider
        case 'snowflake':
            return SnowflakeProvider
        case 'stav':
            return StavProvider
        case 'together':
            return TogetherProvider
        case 'vercel':  # pragma: no branch
            return VercelProvider


@pytest.mark.skipif(not (anthropic_imports() and openai_imports() and bedrock_imports()), reason='extras not installed')
@pytest.mark.parametrize(
    ('provider_name', 'model_name'),
    [
        ('anthropic', 'claude-opus-5-5'),
        ('bedrock', 'us.anthropic.claude-opus-5-5'),
        ('openrouter', 'anthropic/claude-opus-5.5'),
        ('vercel', 'anthropic/claude-opus-5-5'),
        ('github-copilot', 'claude-opus-5.5'),
        ('heroku', 'claude-opus-5-5'),
        ('litellm', 'anthropic/claude-opus-5-5'),
        ('snowflake', 'claude-opus-5-5'),
        ('otari', 'anthropic:claude-opus-5-5'),
    ],
)
def test_forced_tool_choice_support_follows_the_model_on_every_route(provider_name: _RouteProvider, model_name: str):
    """Claude Opus 5.5 rejects a forced `tool_choice` whichever provider serves it, so every provider that merges the
    Anthropic profile carries `supports_forced_tool_choice=False` over."""
    profile = _route_provider(provider_name).model_profile(model_name)
    assert profile is not None
    assert profile.get('supports_forced_tool_choice') is False


@pytest.mark.parametrize(
    'model_name',
    [
        'minimax-m3.1-flash',
        'minimax-m2.7',
        'minimax-m2.7-highspeed',
        'minimax-m2.5',
        'minimax-m2.5-highspeed',
        'minimax-m2.1',
        'minimax-m2.1-highspeed',
        'minimax-m2',
    ],
)
def test_minimax_always_thinking(model_name: str):
    """M3.1-Flash and the M2 family reject turning thinking off; the `-highspeed` ids take their base model's flags."""
    profile = minimax_model_profile(model_name)
    assert profile is not None
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'supports_thinking': True,
            'thinking_always_enabled': True,
        }
    )


def test_minimax_m3_hybrid_thinking():
    profile = minimax_model_profile('minimax-m3')
    assert profile is not None
    assert _normalize(profile) == snapshot(
        {
            'json_schema_transformer': InlineDefsJsonSchemaTransformer,
            'supports_thinking': True,
            'thinking_enabled_by_default': True,
        }
    )


@pytest.mark.parametrize('model_name', ['minimax-m1', 'minimax-m1-80k'])
def test_minimax_m1_no_thinking(model_name: str):
    profile = minimax_model_profile(model_name)
    assert profile is not None
    assert _normalize(profile) == snapshot({'json_schema_transformer': InlineDefsJsonSchemaTransformer})


@pytest.mark.parametrize(
    'model_name',
    [
        'minimax-m2-her',
        'minimax-01',
        # Unpublished ids, and spellings other than MiniMax's own, get no flags.
        'minimax-m3.5',
        'minimax-m3.1',
        'minimax-m2.9',
        'minimax-m10',
        'minimax-m3p1-flash',
    ],
)
def test_minimax_unmatched(model_name: str):
    assert minimax_model_profile(model_name) is None


@pytest.mark.parametrize(
    ('family_profile', 'model_name', 'expected'),
    [
        # Hybrid: thinks by default and can be turned off.
        (
            nvidia_model_profile,
            'nemotron-3-super-120b-a12b',
            {'supports_thinking': True, 'thinking_enabled_by_default': True},
        ),
        (
            nvidia_model_profile,
            'NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16',
            {'supports_thinking': True, 'thinking_enabled_by_default': True},
        ),
        (thinkingmachines_model_profile, 'inkling', {'supports_thinking': True, 'thinking_enabled_by_default': True}),
        (
            thinkingmachines_model_profile,
            'Inkling-Small',
            {'supports_thinking': True, 'thinking_enabled_by_default': True},
        ),
        (tencent_model_profile, 'hy3', {'supports_thinking': True, 'thinking_enabled_by_default': True}),
        (tencent_model_profile, 'hy4-flash', {'supports_thinking': True, 'thinking_enabled_by_default': True}),
        (inclusionai_model_profile, 'ling-3.1-flash', {'supports_thinking': True, 'thinking_enabled_by_default': True}),
        (
            inclusionai_model_profile,
            'Ling-3.0-flash-VL',
            {'supports_thinking': True, 'thinking_enabled_by_default': True},
        ),
        # Thinks when asked to.
        (nvidia_model_profile, 'nemotron-3.5-lightning', {'supports_thinking': True}),
        (nvidia_model_profile, 'NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16', {'supports_thinking': True}),
        (xiaomi_model_profile, 'mimo-v2.6-pro', {'supports_thinking': True}),
        (xiaomi_model_profile, 'MiMo-V2.5', {'supports_thinking': True}),
        # Always thinks.
        (stepfun_model_profile, 'step-5-preview', {'supports_thinking': True, 'thinking_always_enabled': True}),
        (stepfun_model_profile, 'step-3.7-flash', {'supports_thinking': True, 'thinking_always_enabled': True}),
    ],
)
def test_open_weight_family_thinking(family_profile: ModelProfileFunc, model_name: str, expected: dict[str, bool]):
    """Thinking flags for the open-weight families, per OpenRouter's model catalog
    (https://openrouter.ai/api/v1/models), for ids as gateways and Hugging Face repos spell them.

    See https://github.com/pydantic/pydantic-ai/issues/12096.
    """
    profile = family_profile(model_name)
    assert profile is not None
    assert _normalize(profile) == expected


@pytest.mark.parametrize(
    ('family_profile', 'model_name'),
    [
        # Published models that don't reason.
        (nvidia_model_profile, 'nemotron-mini-4b-instruct'),
        (tencent_model_profile, 'hy-mt2-7b'),
        # Ids the families don't describe.
        (thinkingmachines_model_profile, 'inkling-medium'),
        (xiaomi_model_profile, 'mimo-v2.7'),
        (stepfun_model_profile, 'step-4'),
        (inclusionai_model_profile, 'ling-2.5'),
    ],
)
def test_open_weight_family_unmatched(family_profile: ModelProfileFunc, model_name: str):
    assert family_profile(model_name) is None


_HYBRID_THINKING = {'supports_thinking': True, 'thinking_enabled_by_default': True}
_OPT_IN_THINKING = {'supports_thinking': True}
_ALWAYS_THINKING = {'supports_thinking': True, 'thinking_always_enabled': True}


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    ('model_name', 'thinking'),
    [
        ('nvidia/nemotron-3-super-120b-a12b', _HYBRID_THINKING),
        ('nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16', _OPT_IN_THINKING),
        ('thinkingmachines/inkling', _HYBRID_THINKING),
        ('xiaomi/mimo-v2.6-pro', _OPT_IN_THINKING),
        ('XiaomiMiMo/MiMo-V2.5', _OPT_IN_THINKING),
        ('stepfun/step-5-preview', _ALWAYS_THINKING),
        ('stepfun-ai/Step-3.7-Flash', _ALWAYS_THINKING),
        ('tencent/hy3', _HYBRID_THINKING),
        ('inclusionAI/Ling-3.1-flash', _HYBRID_THINKING),
    ],
)
def test_openai_compatible_open_weight_family(model_name: str, thinking: dict[str, bool]):
    """The open-weight families keep the OpenAI-compatible default, pinned for `nvidia/nemotron-mini-4b-instruct` in
    `test_openai_compatible_vendor_family`, and add only their thinking flags. `LiteLLMProvider` shares the resolution.
    """
    default = _normalize(OpenAICompatibleProvider.model_profile('nvidia/nemotron-mini-4b-instruct'))
    profile = OpenAICompatibleProvider.model_profile(model_name)
    assert _normalize(profile) == default | thinking
    assert LiteLLMProvider.model_profile(model_name) == profile


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    ('model_name', 'thinking'),
    [
        ('nemotron-3-super', _HYBRID_THINKING),
        ('nemotron-3-ultra:cloud', _HYBRID_THINKING),
        ('nemotron-3.5-lightning', _OPT_IN_THINKING),
        ('mimo-v2.6-pro:cloud', _OPT_IN_THINKING),
    ],
)
def test_ollama_open_weight_family(model_name: str, thinking: dict[str, bool]):
    """Ollama's Nemotron and MiMo models add only their thinking flags to the profile `nemotron-mini` keeps."""
    default = OllamaProvider.model_profile('nemotron-mini')
    assert _normalize(default) == snapshot(
        {
            'json_schema_transformer': OpenAIJsonSchemaTransformer,
            'openai_chat_thinking_field': 'reasoning',
            'openai_supports_strict_tool_definition': False,
            'supports_json_schema_output': True,
            'supports_json_object_output': True,
            'openai_chat_supports_max_completion_tokens': False,
            'may_tokenize_special_tokens_in_content': True,
        }
    )
    assert _normalize(OllamaProvider.model_profile(model_name)) == _normalize(default) | thinking


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    ('model_name', 'thinking', 'reasoning_efforts'),
    [
        ('nvidia/nemotron-3-ultra-550b-a55b', _HYBRID_THINKING, {'none', 'low', 'medium', 'high'}),
        # Vercel's catalog lists no reasoning controls for Nemotron 3 Super.
        ('nvidia/nemotron-3-super-120b-a12b', _HYBRID_THINKING, set[str]()),
        ('nvidia/nemotron-3.5-lightning-free', _OPT_IN_THINKING, {'none', 'low', 'medium', 'high'}),
        (
            'thinkingmachines/inkling-small',
            _HYBRID_THINKING,
            {'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'},
        ),
        ('xiaomi/mimo-v2.6-flash', _OPT_IN_THINKING, {'none', 'minimal', 'low', 'medium', 'high'}),
        ('stepfun/step-3.7-flash', _ALWAYS_THINKING, {'low', 'medium', 'high'}),
        ('tencent/hy3', _HYBRID_THINKING, {'none', 'low', 'high'}),
        ('tencent/hy4', _HYBRID_THINKING, {'none', 'high'}),
    ],
)
def test_vercel_open_weight_family(model_name: str, thinking: dict[str, bool], reasoning_efforts: set[str]):
    """Vercel's open-weight family slugs add their thinking flags, and the efforts Vercel's catalog lists for the model
    (https://ai-gateway.vercel.sh/v1/models), to the profile `tencent/hy-mt2-pro` keeps."""
    default = VercelProvider.model_profile('tencent/hy-mt2-pro')
    assert _normalize(default) == snapshot(
        {'json_schema_transformer': OpenAIJsonSchemaTransformer, 'may_tokenize_special_tokens_in_content': True}
    )
    assert _normalize(VercelProvider.model_profile(model_name)) == _normalize(default) | thinking | {
        'openai_reasoning_efforts': frozenset(reasoning_efforts)
    }


@pytest.mark.skipif(not openai_imports(), reason='openai not installed')
@pytest.mark.parametrize(
    ('model_name', 'unprofiled_model_name', 'thinking'),
    [
        ('nvidia/nemotron-3-super-120b-a12b', 'nvidia/nemotron-mini-4b-instruct', _HYBRID_THINKING),
        ('stepfun/step-5-preview', 'stepfun/step-4', _ALWAYS_THINKING),
    ],
)
@pytest.mark.parametrize('provider_name', ['stav', 'otari'])
def test_family_map_routes_add_only_open_weight_thinking(
    provider_name: _RouteProvider, model_name: str, unprofiled_model_name: str, thinking: dict[str, bool]
):
    """Stav and Otari resolve the open-weight families through the shared family map, which adds only the thinking
    flags to what an id the family doesn't describe gets."""
    if provider_name == 'otari':
        # Otari names the host before the model.
        model_name, unprofiled_model_name = f'together:{model_name}', f'together:{unprofiled_model_name}'
    provider = _route_provider(provider_name)
    default = provider.model_profile(unprofiled_model_name)
    profile = provider.model_profile(model_name)
    assert default is not None and profile is not None
    assert _normalize(profile) == _normalize(default) | thinking


def _forcing_allowed_while_thinking(provider_name: _RouteProvider, model_name: str) -> bool:
    """Whether a route lets a forced tool choice through while the model thinks.

    This is the AND of `supports_forced_tool_choice` and `supports_forced_tool_choice_with_thinking`, with an absent
    flag counting as allowed. Routes are compared on this derived value rather than the raw flags, because a route may
    restrict forcing unconditionally (Together on DeepSeek V4) where another restricts it only while thinking
    (`DeepSeekProvider`).
    """
    profile = _route_provider(provider_name).model_profile(model_name)
    assert profile is not None
    return (
        profile.get('supports_forced_tool_choice', True) is not False
        and profile.get('supports_forced_tool_choice_with_thinking', True) is not False
    )


def _diverges(owner: str, why: str) -> pytest.MarkDecorator:
    """Mark a route that disagrees with its family today; the PR that fixes it has to remove the marker."""
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=f'{owner}: {why}')


_CLAUDE_OPUS_5_5: tuple[_RouteProvider, str] = ('anthropic', 'claude-opus-5-5')
_DEEPSEEK_V4: tuple[_RouteProvider, str] = ('deepseek', 'deepseek-v4-pro')
_DEEPSEEK_V4_1: tuple[_RouteProvider, str] = ('deepseek', 'deepseek-flash')
"""DeepSeek's API serves V4.1 Flash as `deepseek-flash`."""
_GPT_OSS: tuple[_RouteProvider, str] = ('cerebras', 'gpt-oss-120b')
"""gpt-oss follows the Harmony format, whose profile restricts forced tool choice."""


@pytest.mark.skipif(
    not (anthropic_imports() and bedrock_imports() and groq_imports() and openai_imports()),
    reason='extras not installed',
)
@pytest.mark.parametrize(
    ('reference', 'route'),
    [
        pytest.param(_CLAUDE_OPUS_5_5, ('bedrock', 'us.anthropic.claude-opus-5-5'), id='claude-opus-5.5-bedrock'),
        # OpenRouter also restricts forcing while thinking, which the derived value absorbs.
        pytest.param(_CLAUDE_OPUS_5_5, ('openrouter', 'anthropic/claude-opus-5.5'), id='claude-opus-5.5-openrouter'),
        pytest.param(_CLAUDE_OPUS_5_5, ('vercel', 'anthropic/claude-opus-5-5'), id='claude-opus-5.5-vercel'),
        pytest.param(_DEEPSEEK_V4, ('deepseek', 'deepseek-v4-flash'), id='deepseek-v4-deepseek-flash'),
        # Together restricts forcing outright, as whether it honors DeepSeek's thinking toggle is unverified.
        pytest.param(_DEEPSEEK_V4, ('together', 'deepseek-ai/DeepSeek-V4-Pro'), id='deepseek-v4-together'),
        pytest.param(
            _DEEPSEEK_V4,
            ('openrouter', 'deepseek/deepseek-v4-pro'),
            id='deepseek-v4-openrouter',
            marks=_diverges('#12104', 'OpenRouter allows forcing while DeepSeek V4 thinks'),
        ),
        pytest.param(
            _DEEPSEEK_V4,
            ('stav', 'deepseek-ai/deepseek-v4-flash-0731'),
            id='deepseek-v4-stav',
            marks=_diverges('#12104', 'Stav allows forcing while DeepSeek V4 thinks'),
        ),
        pytest.param(
            _DEEPSEEK_V4,
            ('nebius', 'deepseek-ai/DeepSeek-V4-Pro'),
            id='deepseek-v4-nebius',
            marks=_diverges('#12104', 'Nebius allows forcing while DeepSeek V4 thinks'),
        ),
        pytest.param(
            _DEEPSEEK_V4,
            ('vercel', 'deepseek/deepseek-v4-pro'),
            id='deepseek-v4-vercel',
            marks=_diverges('#12104', 'Vercel allows forcing while DeepSeek V4 thinks'),
        ),
        pytest.param(
            _DEEPSEEK_V4,
            ('otari', 'together:deepseek-ai/DeepSeek-V4-Pro'),
            id='deepseek-v4-otari',
            marks=_diverges('#12104', 'Otari allows forcing while DeepSeek V4 thinks'),
        ),
        pytest.param(
            _DEEPSEEK_V4_1,
            ('together', 'deepseek-ai/DeepSeek-V4.1-Flash'),
            id='deepseek-v4.1-together',
        ),
        # OpenRouter's `/models` lists both `deepseek/deepseek-v4.1-flash` and this dated id (checked 2026-11-04).
        pytest.param(
            _DEEPSEEK_V4_1,
            ('openrouter', 'deepseek/deepseek-v4.1-flash-1017'),
            id='deepseek-v4.1-openrouter',
            marks=_diverges('#12104', 'OpenRouter allows forcing while DeepSeek V4.1 thinks'),
        ),
        pytest.param(
            _DEEPSEEK_V4_1,
            ('nebius', 'deepseek-ai/DeepSeek-V4.1-Flash'),
            id='deepseek-v4.1-nebius',
            marks=_diverges('#12104', 'Nebius allows forcing while DeepSeek V4.1 thinks'),
        ),
        pytest.param(
            _DEEPSEEK_V4_1,
            ('vercel', 'deepseek/deepseek-v4.1-flash-1017'),
            id='deepseek-v4.1-vercel',
            marks=_diverges('#12104', 'Vercel allows forcing while DeepSeek V4.1 thinks'),
        ),
        pytest.param(_GPT_OSS, ('ollama', 'gpt-oss:20b'), id='gpt-oss-ollama'),
        pytest.param(_GPT_OSS, ('nebius', 'openai/gpt-oss-120b'), id='gpt-oss-nebius'),
        pytest.param(
            _GPT_OSS,
            ('groq', 'openai/gpt-oss-120b'),
            id='gpt-oss-groq',
            marks=_diverges('#12101', 'Groq resolves `openai/gpt-oss-*` to the OpenAI profile, not Harmony'),
        ),
        pytest.param(
            _GPT_OSS,
            ('openrouter', 'openai/gpt-oss-120b'),
            id='gpt-oss-openrouter',
            marks=_diverges('#12101', 'OpenRouter resolves `openai/gpt-oss-*` to the OpenAI profile, not Harmony'),
        ),
        pytest.param(
            _GPT_OSS,
            ('together', 'openai/gpt-oss-120b'),
            id='gpt-oss-together',
        ),
    ],
)
def test_forced_tool_choice_guard_agrees_across_routes(
    reference: tuple[_RouteProvider, str], route: tuple[_RouteProvider, str]
):
    """Whether a model can be forced to call a tool is a property of the model, so every route serving it agrees.

    Each route is compared with its family's first route. A route that disagrees today is a strict expected failure
    naming the issue that owns it, so the PR fixing it has to remove its marker, and a route that agrees today fails
    as soon as it regresses.
    """
    assert _forcing_allowed_while_thinking(*route) == _forcing_allowed_while_thinking(*reference)


@pytest.mark.skipif(not (huggingface_imports() and openai_imports()), reason='extras not installed')
@pytest.mark.parametrize(
    ('provider_name', 'model_name', 'supports_thinking'),
    [
        ('deepseek', 'deepseek-flash', True),
        ('together', 'deepseek-ai/DeepSeek-V4.1-Flash', True),
        ('nebius', 'deepseek-ai/DeepSeek-V4.1-Flash', True),
        ('huggingface', 'deepseek-ai/DeepSeek-V4.1-Flash', True),
        ('vllm', 'deepseek-ai/DeepSeek-V4.1-Flash', True),
        ('vercel', 'deepseek/deepseek-v4.1-flash-1017', True),
        ('litellm', 'deepseek/deepseek-v4.1-flash-1017', True),
        ('ollama', 'deepseek-v4.1-flash:1017', True),
        ('fireworks', 'accounts/fireworks/models/deepseek-v4p1-flash', True),
        ('crusoe', 'deepseek-ai/DeepSeek-V4.1-Flash', True),
        ('otari', 'together:deepseek-ai/DeepSeek-V4.1-Flash', True),
        ('together', 'deepseek-ai/DeepSeek-V3.2', False),
    ],
)
def test_deepseek_v4_point_release_thinks_on_every_route(provider_name: str, model_name: str, supports_thinking: bool):
    """DeepSeek V4.1 thinks on every route, whether the route spells its version `v4.1` or `v4p1`; V3.2 does not."""
    profile = infer_provider_class(provider_name).model_profile(model_name)
    assert profile is not None
    assert profile.get('supports_thinking') is supports_thinking


def test_deepseek_v4_hyphenated_point_release_spelling():
    """Pins existing behavior: Mistral's V4.1 spelling `deepseek-v4-1-flash-1017` already starts with `deepseek-v4-`."""
    profile = deepseek_model_profile('deepseek-v4-1-flash-1017')
    assert profile is not None
    assert profile.get('supports_thinking') is True
