from __future__ import annotations as _annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from .._json_schema import (
    DEFINITION_KEYS,
    InlineDefsJsonSchemaTransformer,
    JsonSchema,
    JsonSchemaTransformer,
    definition_key as _definition_key,
    inline_objects,
    resolve_json_pointer,
    split_definitions,
)
from ..exceptions import UserError
from ..native_tools import (
    CodeExecutionTool,
    FileSearchTool,
    ImageGenerationTool,
    MCPServerTool,
    WebSearchTool,
)
from ..native_tools._tool_search import ToolSearchTool
from ..settings import ThinkingLevel
from . import ModelProfile

if TYPE_CHECKING:
    from ..realtime.profiles import RealtimeModelProfile

_OPENAI_BASE_BUILTINS = frozenset(
    {WebSearchTool, CodeExecutionTool, FileSearchTool, MCPServerTool, ImageGenerationTool}
)
"""Builtin tool types OpenAI supports — the union of what `OpenAIChatModel` and
`OpenAIResponsesModel` can handle. `ToolSearchTool` is gated per-model in the
profile below. `OpenAIProvider` adds `ComputerTool` for the models that OpenAI offers it on."""

OpenAIReasoningEffort = Literal['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max']
"""A `reasoning_effort` value accepted by the OpenAI API, from least to most reasoning."""

OPENAI_REASONING_EFFORT_MAP: dict[ThinkingLevel, OpenAIReasoningEffort] = {
    True: 'medium',
    False: 'none',
    'minimal': 'minimal',
    'low': 'low',
    'medium': 'medium',
    'high': 'high',
    'xhigh': 'xhigh',
    'max': 'xhigh',
}
"""Maps unified thinking values to OpenAI reasoning_effort strings.

`'max'` maps to `'xhigh'` here; `OpenAIChatModel` and `OpenAIResponsesModel` send `'max'` instead on models whose
profile sets `openai_chat_supports_max_reasoning_effort` or `openai_responses_supports_max_reasoning_effort`.
"""

SAMPLING_PARAMS = (
    'temperature',
    'top_p',
    'presence_penalty',
    'frequency_penalty',
    'logit_bias',
    'openai_logprobs',
    'openai_top_logprobs',
)
"""Sampling parameter names that are incompatible with reasoning.

These parameters are not supported when reasoning is enabled (reasoning_effort != 'none').
See https://platform.openai.com/docs/guides/reasoning for details.
"""

OpenAISystemPromptRole = Literal['system', 'developer', 'user']


@dataclass(frozen=True)
class _ReasoningSupport:
    """How an OpenAI model family supports reasoning, as three orthogonal facts."""

    enabled_by_default: bool
    """Reasoning is on when `reasoning_effort` is omitted (the model's default effort is active, e.g. `'medium'`)."""

    can_be_disabled: bool
    """The model accepts `reasoning_effort='none'`, which turns reasoning off and allows sampling parameters."""

    supports_mode: bool
    """The Responses API accepts `reasoning.mode` (`'standard' | 'pro'`) for the model."""

    supports_context: bool
    """The Responses API accepts `reasoning.context='all_turns'` for the model."""

    efforts: frozenset[OpenAIReasoningEffort] | None = None
    """The `reasoning.effort` values the Responses API accepts for the model, or `None` where they aren't pinned."""

    @property
    def supported(self) -> bool:
        """Whether the model reasons at all."""
        return self.enabled_by_default or self.can_be_disabled

    @property
    def always_enabled(self) -> bool:
        """Whether the model reasons and can't be turned off."""
        return self.enabled_by_default and not self.can_be_disabled


_NO_REASONING = _ReasoningSupport(
    enabled_by_default=False, can_be_disabled=False, supports_mode=False, supports_context=False
)
"""The model doesn't reason at all."""

_OPT_IN_REASONING = _ReasoningSupport(
    enabled_by_default=False, can_be_disabled=True, supports_mode=False, supports_context=False
)
"""The model defaults to `reasoning_effort='none'` (reasoning off, sampling parameters allowed) and reasons on request."""

_O_SERIES_REASONING = _ReasoningSupport(
    enabled_by_default=True,
    can_be_disabled=False,
    supports_mode=False,
    supports_context=False,
    efforts=frozenset(('low', 'medium', 'high')),
)
"""The o-series models always reason, at efforts `low` through `high`."""

_CHAT_LATEST_REASONING = _ReasoningSupport(
    enabled_by_default=True,
    can_be_disabled=False,
    supports_mode=False,
    supports_context=False,
    efforts=frozenset(('medium',)),
)
"""The GPT-5.1+ chat variants always reason at a fixed `'medium'` effort."""

_GPT_5_PRO_EFFORTS: frozenset[OpenAIReasoningEffort] = frozenset(('medium', 'high', 'xhigh'))
"""The efforts GPT-5.2+ -pro models accept (live-verified for gpt-5.2-pro, gpt-5.4-pro and gpt-5.5-pro, 2026-10)."""

_GPT_6_2_MODEL_PREFIXES = ('gpt-6.2-sol', 'gpt-6.2-astra')

_GPT_6_3_MODEL_PREFIXES = ('gpt-6.3-astra',)

_RESPONSES_AUDIO_INPUT_MODEL_PREFIXES = ('gpt-6.3-astra',)
"""The models live-verified to take `input_audio` on Responses, kept apart from the family's other facts."""

_INSTRUCTIONS_AFTER_INPUT_MODEL_PREFIXES = (*_GPT_6_2_MODEL_PREFIXES, *_GPT_6_3_MODEL_PREFIXES)
"""The models that put the top-level `instructions` after `input`, outside the cached prefix."""

_GPT_6_MODEL_PREFIXES = (
    'gpt-6-astra',
    'gpt-6-sol',
    'gpt-6-luna',
    'gpt-6.1-sol',
    'gpt-6.1-terra',
    *_GPT_6_2_MODEL_PREFIXES,
    *_GPT_6_3_MODEL_PREFIXES,
)

_GPT_6_ALWAYS_ON_REASONING = _ReasoningSupport(
    enabled_by_default=True,
    can_be_disabled=False,
    supports_mode=True,
    supports_context=True,
    efforts=frozenset(('low', 'medium', 'high', 'xhigh', 'max')),
)
"""The GPT-6 models that always reason, at efforts `low` through `max`: they reject `effort='none'` and `'minimal'`."""

_GPT_6_3_ASTRA_REASONING = _ReasoningSupport(
    enabled_by_default=True,
    can_be_disabled=False,
    supports_mode=False,
    supports_context=True,
    efforts=frozenset(('low', 'medium', 'high', 'xhigh', 'max')),
)
"""GPT-6.3 Astra reasons like GPT-6.2 Astra but rejects `reasoning.mode` (live-verified 2026-12-11)."""

_REASONING_SUPPORT_BY_PREFIX: dict[str, _ReasoningSupport] = {
    # GPT-6 Astra reasons by default and does not accept `effort='none'` (its guide migrates
    # `none`/`minimal` users to `low`); it carries over GPT-5.6's `reasoning.mode` and
    # `reasoning.context='all_turns'` per https://developers.openai.com/api/docs/models/gpt-6-astra.
    'gpt-6-astra': _GPT_6_ALWAYS_ON_REASONING,
    # GPT-6.1 Sol follows GPT-6 Astra rather than GPT-6 Sol: it rejects `effort='none'`.
    # https://developers.openai.com/api/docs/models/gpt-6.1-sol
    'gpt-6.1-sol': _GPT_6_ALWAYS_ON_REASONING,
    # GPT-6.2 Sol and Astra follow GPT-6 Astra too (live-verified 2026-11).
    # https://developers.openai.com/api/docs/guides/latest-model
    'gpt-6.2-sol': _GPT_6_ALWAYS_ON_REASONING,
    'gpt-6.2-astra': _GPT_6_ALWAYS_ON_REASONING,
    # GPT-6.3 Astra drops `reasoning.mode` ("doesn't support Pro mode"); the rest follows GPT-6.2 Astra.
    # https://developers.openai.com/api/docs/guides/latest-model/gpt-6.3-astra
    'gpt-6.3-astra': _GPT_6_3_ASTRA_REASONING,
    # GPT-6.1 Terra, GPT-6 Sol and Luna retain GPT-5.6's default medium reasoning and accept `effort='none'`.
    # https://developers.openai.com/api/docs/guides/latest-model
    'gpt-6.1-terra': _ReasoningSupport(
        enabled_by_default=True, can_be_disabled=True, supports_mode=True, supports_context=True
    ),
    'gpt-6-sol': _ReasoningSupport(
        enabled_by_default=True, can_be_disabled=True, supports_mode=True, supports_context=True
    ),
    'gpt-6-luna': _ReasoningSupport(
        enabled_by_default=True, can_be_disabled=True, supports_mode=True, supports_context=True
    ),
    # GPT-5.6 (sol/terra/luna) reasons by default (at 'medium') and accepts `effort='none'` to turn
    # reasoning off (GPT-6 Astra shares `reasoning.mode`). The GPT-5.4, -5.5 and
    # -5.6 families all accept `reasoning.context='all_turns'` (live-verified 2026-07).
    'gpt-5.6': _ReasoningSupport(
        enabled_by_default=True, can_be_disabled=True, supports_mode=True, supports_context=True
    ),
    # gpt-5.5 reasons by default like gpt-5.6, but has no `reasoning.mode`. The -pro variant can't
    # be disabled; both accept `reasoning.context='all_turns'`.
    'gpt-5.5-pro': _ReasoningSupport(
        enabled_by_default=True,
        can_be_disabled=False,
        supports_mode=False,
        supports_context=True,
        efforts=_GPT_5_PRO_EFFORTS,
    ),
    'gpt-5.5': _ReasoningSupport(
        enabled_by_default=True, can_be_disabled=True, supports_mode=False, supports_context=True
    ),
    # gpt-5.4 is opt-in like gpt-5.3 below, but (with its -pro variant) accepts
    # `reasoning.context='all_turns'`.
    'gpt-5.4-pro': _ReasoningSupport(
        enabled_by_default=True,
        can_be_disabled=False,
        supports_mode=False,
        supports_context=True,
        efforts=_GPT_5_PRO_EFFORTS,
    ),
    'gpt-5.4': _ReasoningSupport(
        enabled_by_default=False, can_be_disabled=True, supports_mode=False, supports_context=True
    ),
    # The GPT-5.1+ chat variants always reason at a fixed 'medium' effort: they reject sampling
    # parameters and any other `reasoning.effort` value, including 'none'.
    'gpt-5.3-chat': _CHAT_LATEST_REASONING,
    'gpt-5.3': _OPT_IN_REASONING,
    'gpt-5.2-pro': _ReasoningSupport(
        enabled_by_default=True,
        can_be_disabled=False,
        supports_mode=False,
        supports_context=False,
        efforts=_GPT_5_PRO_EFFORTS,
    ),
    'gpt-5.2-chat': _CHAT_LATEST_REASONING,
    'gpt-5.2': _OPT_IN_REASONING,
    # Covers gpt-5.1-codex and gpt-5.1-codex-max; the gpt-5.3+ codex variants match their
    # mainline prefix instead (gpt-5.3-codex is opt-in like gpt-5.4). Retired, so their efforts aren't pinned.
    'gpt-5.1-codex': _ReasoningSupport(
        enabled_by_default=True, can_be_disabled=False, supports_mode=False, supports_context=False
    ),
    'gpt-5.1-chat': _CHAT_LATEST_REASONING,
    'gpt-5.1': _OPT_IN_REASONING,
    # gpt-5-chat-latest doesn't reason at all.
    'gpt-5-chat': _NO_REASONING,
    # gpt-5-pro only accepts `effort='high'` (live-verified 2026-10).
    'gpt-5-pro': _ReasoningSupport(
        enabled_by_default=True,
        can_be_disabled=False,
        supports_mode=False,
        supports_context=False,
        efforts=frozenset(('high',)),
    ),
    # gpt-5-codex reasons by default; it's retired (404 since 2026-07), so its efforts aren't pinned.
    'gpt-5-codex': _ReasoningSupport(
        enabled_by_default=True, can_be_disabled=False, supports_mode=False, supports_context=False
    ),
    # The original GPT-5 family (incl. -mini/-nano) reasons at 'medium' by default, and accepts
    # `minimal` through `high`. See https://platform.openai.com/docs/guides/reasoning
    'gpt-5': _ReasoningSupport(
        enabled_by_default=True,
        can_be_disabled=False,
        supports_mode=False,
        supports_context=False,
        efforts=frozenset(('minimal', 'low', 'medium', 'high')),
    ),
    # Match o-series families explicitly so gateway prefixes like `openrouter/` don't match.
    'o1': _O_SERIES_REASONING,
    'o3': _O_SERIES_REASONING,
    'o4': _O_SERIES_REASONING,
}
"""Reasoning support per model-name prefix; the first matching prefix wins, so a more specific
prefix (e.g. `'gpt-5.3-chat'`) must be listed before the broader one it would otherwise match
(e.g. `'gpt-5.3'`), and every newer family before the plain `'gpt-5'` catch-all.
Models that don't match any prefix don't reason. Every cell was verified against the live
Responses API (2026-07; the GPT-6 family 2026-09; the accepted efforts of models that always reason 2026-10). The full resolved matrix is pinned in
`tests/profiles/test_openai.py`."""


def _reasoning_support(model_name: str) -> _ReasoningSupport:
    return next(
        (support for prefix, support in _REASONING_SUPPORT_BY_PREFIX.items() if model_name.startswith(prefix)),
        _NO_REASONING,
    )


class OpenAIModelProfile(ModelProfile, total=False):
    """Profile for models used with `OpenAIChatModel`.

    ALL FIELDS MUST BE `openai_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.
    """

    openai_chat_thinking_field: str | None
    """Non-standard field name used by some providers for model thinking content in Chat Completions API responses. Default: `None`.

    Plenty of providers use custom field names for thinking content. Ollama and newer versions of vLLM use `reasoning`,
    while DeepSeek, older vLLM and some others use `reasoning_content`.

    Notice that the thinking field configured here is currently limited to `str` type content.

    If `openai_chat_send_back_thinking_parts` is set to `'field'`, this field must be set to a non-None value."""

    openai_chat_send_back_thinking_parts: Literal['auto', 'tags', 'field', False]
    """Whether the model includes thinking content in requests. Default: `'auto'`.

    This can be:
    * `'auto'` (default): Automatically detects how to send thinking content. Thinking received from this provider
    (tracked via `ThinkingPart.provider_name`) is sent back in a field only when its `ThinkingPart.id` is the
    configured `openai_chat_thinking_field`, or, with none configured, `reasoning` or `reasoning_content`, the fields
    checked by default when receiving responses. Any other thinking is sent using tags, including thinking received in
    a field this profile doesn't name, such as history from another model on the same provider. If your provider uses
    a different field name, you must explicitly set `openai_chat_thinking_field` to that field name. When the request
    sends exactly one of these fields back, it's also sent empty on tool-calling assistant turns after the last user
    message that don't already carry it, such as a step served by another model or provider, since DeepSeek-style APIs
    reject those turns without it.
    * `'tags'`: The thinking content is included in the main `content` field, enclosed within thinking tags as
    specified in `thinking_tags` profile option.
    * `'field'`: The thinking content is included in a separate field specified by `openai_chat_thinking_field`.
    * `False`: No thinking content is sent in the request.

    Thinking sent as text in `'auto'` or `'tags'` mode goes in a user message ahead of the assistant message
    instead when the profile sets
    [`mimics_assistant_message_formatting`][pydantic_ai.profiles.ModelProfile.mimics_assistant_message_formatting].

    Defaults to `'auto'` to ensure thinking is sent back in the format expected by the model/provider."""

    openai_chat_thinking_requires_field_on_tool_calls: bool
    """Whether the API rejects a thinking request whose tool-calling assistant turn lacks `openai_chat_thinking_field`. Default: `False`.

    Only applies when `openai_chat_send_back_thinking_parts` is `'field'`. In that mode, a tool-calling assistant
    turn that lacks the field gets it empty from the first response in the history that holds a `ThinkingPart` on;
    an earlier turn was already sent without it, so it keeps going out that way. Set this for an API that also
    rejects such a turn before any response has thought, such as a step served without thinking: the field is then
    sent empty on every such turn whenever thinking is on for the request, through a setting or
    `thinking_enabled_by_default`."""

    openai_supports_strict_tool_definition: bool
    """This can be set by a provider or user if the OpenAI-"compatible" API doesn't support strict tool definitions. Default: `True`."""

    openai_unsupported_model_settings: Sequence[str]
    """A list of model settings that are not supported by this model. Default: `()`."""

    openai_supports_tool_choice_required: bool
    """Deprecated: use [`supports_forced_tool_choice`][pydantic_ai.profiles.ModelProfile.supports_forced_tool_choice] instead.

    Translated (with a deprecation warning) whenever profiles are merged.
    """

    openai_supports_forced_tool_choice_with_thinking: bool
    """Deprecated: use [`supports_forced_tool_choice_with_thinking`][pydantic_ai.profiles.ModelProfile.supports_forced_tool_choice_with_thinking] instead.

    Translated (with a deprecation warning) whenever profiles are merged.
    """

    openai_system_prompt_role: OpenAISystemPromptRole | None
    """The role to use for the system prompt message. If not provided, defaults to `'system'`."""

    openai_chat_supports_multiple_system_messages: bool
    """Whether the Chat Completions API accepts more than one system-role message at the start of the conversation. Default: `True`.

    OpenAI itself and most compatible providers accept multiple system messages, so this defaults to `True`.
    Set to `False` for strict OpenAI-compatible backends (e.g. some LiteLLM/vLLM deployments) that require
    exactly one initial system message; consecutive system messages at the start will be merged into one
    (joined with two newlines) before being sent, and `OpenAIChatModel` sets `supports_inline_system_prompts` to
    `False` (unless the profile passed in sets it) so no system message is sent mid-conversation."""

    openai_chat_streaming_requires_finish_reason: bool
    """Whether a streamed Chat Completions response must include a non-null `finish_reason`. Default: `False`.

    When enabled, reaching clean EOF before any chunk supplies a `finish_reason` raises
    [`ModelConnectionError`][pydantic_ai.exceptions.ModelConnectionError] with `phase='read'`, as a stream that was
    cut off, instead of treating the response as a `'stop'`.
    This defaults to `False` because OpenAI-compatible APIs do not consistently guarantee the field."""

    openai_chat_streaming_repeats_usage_totals: bool
    """Whether every streamed Chat Completions chunk repeats the running usage totals unprompted. Default: `False`.

    When enabled, each chunk's usage replaces the usage recorded so far instead of adding to it, as
    [`openai_continuous_usage_stats`][pydantic_ai.models.openai.OpenAIChatModelSettings.openai_continuous_usage_stats]
    does, without sending `stream_options.continuous_usage_stats`.

    [`OpenAIProvider`][pydantic_ai.providers.openai.OpenAIProvider] enables it for `gemini*` model names, including
    through a custom `base_url`. A server that serves these names and reports per-chunk deltas instead would have its
    usage under-reported, so turn this off in the model's profile.

    [`CloudflareProvider`][pydantic_ai.providers.cloudflare.CloudflareProvider] enables it because Workers AI ends a
    stream with the totals of the per-chunk counts before them. A stream that stops early reports only its last count."""

    openai_chat_completion_tokens_omit_reasoning: bool
    """Whether Chat Completions `usage` leaves reasoning tokens out of `completion_tokens` and counts them only in `total_tokens`. Default: `False`.

    When enabled and `usage` carries no `completion_tokens_details`, the amount by which `total_tokens` exceeds
    `prompt_tokens + completion_tokens` counts as output and reasoning tokens, in each streamed chunk too.

    [`OpenAIProvider`][pydantic_ai.providers.openai.OpenAIProvider] enables it for `gemini*` model names, including
    through a custom `base_url`. A server that serves these names and counts anything else in that gap would have its
    output tokens over-reported, so turn this off in the model's profile."""

    openai_chat_supports_web_search: bool
    """Whether the model supports web search in Chat Completions API. Default: `False`."""

    openai_chat_url_citation_content_offsets: bool
    """Whether a Chat Completions `url_citation` annotation's offsets span the cited text. Default: `False`.

    The Chat Completions counterpart of
    [`openai_responses_url_citation_content_offsets`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_responses_url_citation_content_offsets].
    """

    openai_chat_audio_input_encoding: Literal['base64', 'uri']
    """The encoding to use for audio input in Chat Completions requests. Default: `'base64'`.

    - `'base64'`: Raw base64 encoded string. (Default, used by OpenAI)
    - `'uri'`: Data URI (e.g. `data:audio/wav;base64,...`).
    """

    openai_chat_supports_file_urls: bool
    """Whether the Chat API supports file URLs directly in the `file_data` field. Default: `False`.

    OpenAI's native Chat API only supports base64-encoded data, but some providers
    like OpenRouter support passing URLs directly.
    """

    openai_supports_encrypted_reasoning_content: bool
    """Whether the model supports including encrypted reasoning content in the response. Default: `False`."""

    openai_supports_reasoning: bool
    """Whether the model supports reasoning (o-series, GPT-5+). Default: `False`.

    When True, sampling parameters may need to be dropped depending on reasoning_effort setting."""

    openai_reasoning_enabled_by_default: bool
    """Deprecated: use [`thinking_enabled_by_default`][pydantic_ai.profiles.ModelProfile.thinking_enabled_by_default] instead.

    Translated (with a deprecation warning) whenever profiles are merged.
    """

    openai_supports_reasoning_effort_none: bool
    """Whether the model accepts `reasoning_effort='none'` and allows sampling parameters (temperature, top_p, etc.)
    while reasoning is off. Default: `False`.

    The GPT-5.1+ mainline models support turning reasoning off via `effort='none'`, and sampling params are
    accepted in that mode. When reasoning is enabled (low/medium/high/xhigh), sampling params are not supported.
    Whether the model reasons by default is tracked separately by `thinking_enabled_by_default`.

    Ignored when `openai_reasoning_efforts` is set: `'none'` in that set decides it instead."""

    openai_supports_minimal_reasoning_effort: bool
    """Whether the model accepts `reasoning_effort='minimal'`. Default: `True`.

    Disabled for GPT-5.6 models, whose documented reasoning efforts exclude `minimal`. When disabled,
    unified `thinking='minimal'` falls back to `reasoning_effort='low'`.
    See https://developers.openai.com/api/docs/guides/latest-model.
    Explicit `openai_reasoning_effort='minimal'` settings are still passed through unchanged.

    `OpenAIProvider` also disables it for the GPT-5.1 through GPT-5.5 families, which OpenAI's API answers with a 400
    for `minimal` (verified live on gpt-5.1, gpt-5.2, gpt-5.3-codex, gpt-5.4, gpt-5.4-mini, gpt-5.4-nano, gpt-5.5
    and their dated snapshots). gpt-5.5-cyber-preview and gpt-5.3-codex-spark are covered by the prefix only. The
    `-pro` and `-chat` variants set `openai_reasoning_efforts`, which decides instead; the other ids under these
    prefixes return 404 (shut down or nonexistent). `openai_model_profile` leaves it on,
    because OpenRouter accepts `minimal` for these models. `OpenAIProvider(base_url=...)` keeps the flag off, as a
    proxy to OpenAI should; for another server that serves these model names and accepts `minimal`, pass
    `profile=OpenAIModelProfile(openai_supports_minimal_reasoning_effort=True)`.

    Ignored when `openai_reasoning_efforts` is set."""

    openai_reasoning_efforts: frozenset[OpenAIReasoningEffort]
    """The `reasoning_effort` values the model accepts. Default: unset.

    When set, the unified [`thinking`][pydantic_ai.settings.ModelSettings.thinking] setting resolves to the
    closest accepted effort: the lowest one at or above the requested level, else the highest. `thinking=False`
    sends `'none'` where it's accepted, and otherwise the lowest accepted effort, so a model that always
    reasons (`thinking_always_enabled`) thinks as little as it can. An empty set means the model has no
    effort knob, so the unified setting sends nothing.

    When set, it also decides whether the model takes `'none'` and `'minimal'`, in place of
    `openai_supports_reasoning_effort_none` and `openai_supports_minimal_reasoning_effort`. When unset, unified
    levels map one-to-one (see `openai_supports_minimal_reasoning_effort`), and `thinking=False` sends nothing on a
    model that always reasons.
    Explicit `openai_reasoning_effort` settings are passed through unchanged.

    `OpenAIProvider` sets an empty set for `gpt-5-search-api`, which OpenAI's API answers with a 400 for any
    `reasoning_effort` (verified live, 2026-11). `openai_model_profile` keeps the `'gpt-5'` efforts, as the
    restriction is unverified on the OpenAI-compatible endpoints that share it. `OpenAIProvider(base_url=...)` keeps
    the empty set, as a proxy to OpenAI should; for another server that serves this model name and accepts an effort,
    pass `profile=OpenAIModelProfile(openai_reasoning_efforts=...)` with the efforts it accepts."""

    openai_chat_supports_max_reasoning_effort: bool
    """Whether the Chat Completions API accepts `reasoning_effort='max'` for this model. Default: `False`.

    When enabled, unified `thinking='max'` is sent as `reasoning_effort='max'`; otherwise it falls back to `'xhigh'`.
    OpenAI's own Chat Completions API rejects `'max'` on every model, so only providers that accept it set this
    (DeepSeek V4, and Kimi K3, K2.6 and K2.7). Explicit `openai_reasoning_effort='max'` settings are still passed through unchanged."""

    openai_chat_function_tools_require_reasoning_off: bool
    """Whether the Chat Completions API rejects function tools while reasoning is on. Default: `False`.

    When enabled, `OpenAIChatModel` raises a `ModelRequestRejectedError` for a request that sends tools, output tools
    included, with reasoning on, before anything is sent: the API rejects the combination with a 400 pointing at
    `/v1/responses` or `reasoning_effort='none'`. `OpenAIProvider` enables it for the GPT-5.4, GPT-5.6 and GPT-6
    families (verified live on gpt-5.4, gpt-5.4-mini, gpt-5.4-nano, gpt-5.6, gpt-5.6-sol, gpt-5.6-luna,
    gpt-5.6-terra, gpt-6-luna, gpt-6-sol, gpt-6.1-terra, gpt-6-astra, gpt-6.1-sol, gpt-6.2-sol, gpt-6.2-astra and
    gpt-6.3-astra).
    GPT-5.4 reasons only when asked, so its tool requests are rejected only with reasoning turned on.
    `openai_model_profile` leaves it off, because the restriction is unverified on the OpenAI-compatible endpoints
    that share that profile.
    `OpenAIProvider(base_url=...)` keeps the flag, as a proxy to OpenAI should; for another server that serves
    these model names, pass `profile=OpenAIModelProfile(openai_chat_function_tools_require_reasoning_off=False)`.
    On models that pin `openai_reasoning_efforts` (e.g. gpt-6-astra), `thinking=False` maps to the lowest
    accepted effort rather than `'none'`, so it is not a way out there."""

    openai_chat_thinking_false_body: dict[str, Any]
    """Request body fields that unified `thinking=False` sends on the Chat Completions API, in place of
    `reasoning_effort`. Default: unset.

    For providers whose off switch isn't `reasoning_effort='none'`, or whose lowest effort on a model that always
    reasons isn't known from `openai_reasoning_efforts`. `MoonshotAIProvider` sets it to
    `{'thinking': {'type': 'disabled'}}` on Kimi K2.5 and K2.6, and to `{'reasoning_effort': 'low'}` on Kimi K3,
    which always reasons. The fields go out through `extra_body`, where keys the caller set in `extra_body` win,
    and nothing is added when `openai_reasoning_effort` is set explicitly."""

    openai_chat_thinking_summary_false_body: dict[str, Any]
    """Request body fields that unified `thinking_summary=False` sends on the Chat Completions API, to ask it not to
    return the model's thinking. Default: unset.

    Unset for an API with no such switch, where `thinking_summary=False` is ignored. Set by OpenAI-compatible
    providers that have one, such as vLLM (`{'include_reasoning': False}`). The fields go out through `extra_body`,
    where keys the caller set in `extra_body` win."""

    openai_responses_supports_max_reasoning_effort: bool
    """Whether the Responses API accepts `reasoning.effort='max'` for this model. Default: `False`.

    `OpenAIProvider` enables it for the GPT-5.6 and GPT-6 families. `openai_model_profile` leaves it off, because
    `max` is unverified on the OpenAI-compatible endpoints that share that profile, and so do the Codex and ChatGPT
    plan usage profiles. When enabled, unified `thinking='max'` is sent as `reasoning.effort='max'`; otherwise it
    falls back to `'xhigh'`. Explicit `openai_reasoning_effort='max'` settings are still passed through unchanged."""

    openai_responses_supports_reasoning_mode: bool
    """Whether the Responses API supports `reasoning.mode` (`'standard' | 'pro'`) for this model. Default: `False`.

    Supported by the GPT-5.6 and GPT-6 families, except `gpt-6.3-astra`."""

    openai_responses_supports_reasoning_context: bool
    """Whether the Responses API accepts `reasoning.context='all_turns'` for this model. Default: `False`.

    `auto` and `current_turn` are accepted by every reasoning model, so they are gated on
    `openai_supports_reasoning` instead; only `all_turns` requires this flag.

    Currently supported by the GPT-5.4, GPT-5.5, and GPT-5.6 families."""

    openai_responses_requires_function_call_status_none: bool
    """Whether the Responses API requires the `status` field on function tool calls to be `None`. Default: `False`.

    This is required by vLLM Responses API versions before https://github.com/vllm-project/vllm/pull/26706.
    See https://github.com/pydantic/pydantic-ai/issues/3245 for more details.
    """

    openai_responses_supports_json_schema_output: bool
    """Whether the Responses API accepts `text.format` of type `json_schema` for this model. Default: `False`.

    Only needed when the Responses API is more capable than Chat Completions for the same model, as with
    DeepSeek, whose Chat Completions endpoint rejects `response_format` of type `json_schema` with
    `This response_format type is unavailable now` while its Responses endpoint honors the schema. When set,
    `OpenAIResponsesModel` enables `supports_json_schema_output` on its resolved profile, so
    [`NativeOutput`][pydantic_ai.output.NativeOutput] becomes available on the Responses API alone."""

    openai_responses_tool_call_ids_are_response_scoped: bool
    """Deprecated: use [`tool_call_ids_are_response_scoped`][pydantic_ai.profiles.ModelProfile.tool_call_ids_are_response_scoped] instead.

    Translated (with a deprecation warning) whenever profiles are merged; an explicit
    `tool_call_ids_are_response_scoped` in the same profile wins.
    """

    openai_responses_url_citation_content_offsets: bool
    """Whether a Responses `url_citation` annotation's offsets span the cited text. Default: `False`.

    OpenAI's offsets span the citation marker the model wrote, such as a Markdown link, so they map to a
    [`MarkerCitationAnchor`][pydantic_ai.messages.MarkerCitationAnchor]. With `True`, they map to a
    [`ContentCitationAnchor`][pydantic_ai.messages.ContentCitationAnchor], as DeepSeek's do.
    """

    openai_responses_supports_interleaved_function_calls: bool
    """Whether the Responses API accepts function calls interleaved with other assistant items in one
    assistant turn. Default: `True`.

    [DeepSeek's Responses endpoint](https://api-docs.deepseek.com/guides/responses_api) merges each
    function call into the assistant message next to it, so an assistant item between two calls
    splits them into separate messages that each carry an unanswered call
    ([#7430](https://github.com/pydantic/pydantic-ai/issues/7430)). When this is `False`, such a turn
    has its calls moved to the end before the request goes out; the message history you hold is
    unchanged.

    Reordering is best-effort: a turn carrying a native or compaction item, or a call still waiting
    on its result, is sent in its original order.
    """

    openai_supports_phase: bool
    """Whether the Responses API supports the `phase` field on assistant messages. Default: `False`.

    `phase` labels an assistant message as intermediate `commentary` or the `final_answer`. When the model
    supports it, OpenAI recommends preserving and sending it back unchanged on every assistant message in
    follow-up requests; dropping it can cause preambles to be interpreted as final answers and degrade
    behavior in long-running or tool-heavy flows.

    Supported by `gpt-5.3-codex`, `gpt-5.4` and later mainline models. The official OpenAI Responses API
    silently ignores the field on older models, but defaults to `False` so we don't risk sending an
    unrecognized field to OpenAI-compatible APIs (vLLM, Bifrost, ...) that haven't been verified to accept it.
    """

    openai_chat_supports_document_input: bool
    """Whether the Chat Completions API supports document content parts (`type='file'`). Default: `True`.

    Some OpenAI-compatible providers (e.g. Azure) do not support document input via the Chat Completions API.
    """

    openai_chat_supports_max_completion_tokens: bool
    """Whether the Chat Completions API accepts the `max_completion_tokens` field for the `max_tokens` setting. Default: `True`.

    OpenAI itself (including the o-series reasoning models) uses `max_completion_tokens`, the field that caps
    visible output plus reasoning tokens, so this defaults to `True`. Many OpenAI-compatible providers (e.g.
    OpenRouter) only accept the older `max_tokens` field; set this to `False` for those so the `max_tokens`
    setting is sent as `max_tokens` instead.
    """

    openai_chat_supports_allowed_tools: bool
    """Whether the Chat Completions API accepts an `allowed_tools` `tool_choice`. Default: `False`.

    When `True`, a [`tool_choice`][pydantic_ai.settings.ModelSettings.tool_choice] that restricts the model to a
    subset of tools is sent as `allowed_tools`, keeping the full `tools` array (and so the prompt cache) intact.
    When `False`, the `tools` array is filtered down to the subset instead. Set by `OpenAIProvider`, including when
    its `base_url` points at an OpenAI-compatible server. Set it to `False` in the model's `profile` for a server that
    rejects or ignores `allowed_tools`, as OpenRouter and xAI do (their own providers leave it off).
    """

    openai_supports_prompt_cache_breakpoints: bool
    """Whether the model supports OpenAI explicit prompt cache breakpoints. Default: False.

    When enabled, [`CachePoint`][pydantic_ai.messages.CachePoint] markers are translated into
    `prompt_cache_breakpoint` fields on the preceding content block, on both the Chat Completions and
    Responses APIs. When disabled, `CachePoint` markers are filtered out.
    """

    openai_responses_stable_instructions_as_input: bool
    """Whether the Responses API gets the instructions that keep the prompt prefix stable as leading input messages.
    Default: `False`.

    Those are the literal instructions and the [`on_change='append'`](../agent.md#appending-instruction-changes)
    blocks, whose changes are appended to the history. The instructions that rewrite the prefix when they change stay
    in the top-level `instructions` field, and with
    [`openai_cache_instructions`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_cache_instructions]
    too. All of them stay there on a request that sets a concrete `openai_previous_response_id` or
    `openai_conversation_id`, continues a provider's compaction, has a dynamic system prompt, or uses the `'user'`
    system prompt role. With `openai_previous_response_id='auto'` (which `openai_transport='websocket'` sets by default), they
    lead the input when the chain starts or resends the history, and are left out while it continues: each response's
    history digest records them, so a request with different ones resends the history.

    Set by `OpenAIProvider` for `gpt-6.2-sol`, `gpt-6.2-astra` and `gpt-6.3-astra`, and by `AzureProvider` for the
    first two (matched against the deployment name), which put the top-level `instructions` after
    `input` and bill them at the uncached rate on every request:
    https://developers.openai.com/api/docs/guides/prompt-caching#how-prefix-matching-works.
    """

    openai_responses_tool_choice_accepts_additional_tools: bool
    """Whether the Responses API accepts a `tool_choice` naming a tool that only an `additional_tools` input item
    declares. Default: `False`.

    Set by `OpenAIProvider` for GPT-5.6 and later models, which accept it by name and in `allowed_tools`. Earlier
    models reject it with `Tool choice '<name>' not found in 'tools' parameter.`, so when a request's `tool_choice`
    names a tool revealed that way, `OpenAIResponsesModel` declares it in `tools` for that request instead, which
    changes that request's cached prompt prefix. A request with `openai_previous_response_id` or
    `openai_conversation_id` set keeps the tool in the item alone, so earlier models still reject it: declaring it in
    `tools` would leave the item out of the stored response and hide the tool from every request that continues it.
    """

    openai_responses_supports_prompt_cache_diagnostics: bool
    """Whether the Responses endpoint serves prompt cache diagnostics for this model. Default: `False`.

    When `True`, requests pass the most recent response from the same provider as
    `prompt_cache_options.comparison_response_id`, unless the
    [`openai_prompt_cache_diagnostics`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_prompt_cache_diagnostics]
    setting is `False`. Set by `OpenAIProvider` for GPT-5.6 and later models; OpenAI-compatible Responses
    endpoints may reject the field (OpenRouter does), so it stays off for them.
    """

    openai_responses_supports_audio_input: bool
    """Whether the model takes audio files as `input_audio` on the Responses API. Default: `False`.

    `OpenAIResponsesModel` takes it as its default for `supports_audio_file_input`, which the profile shares with
    Chat Completions and a user's `profile=` can still set. Set by `OpenAIProvider` for `gpt-6.3-astra`.
    https://developers.openai.com/api/docs/guides/audio-understanding
    """

    openai_responses_supports_websocket: bool
    """Whether the model can send Responses requests over a WebSocket. Default: `True`.

    When `False`, [`openai_transport='websocket'`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_transport]
    warns with an [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning] and sends each request
    over HTTP. Set by `AzureProvider`, and by `OpenAIResponsesModel` for an `AsyncAzureOpenAI` client and the
    Pydantic AI Gateway; a `True` in the model's `profile=` wins over these. It stays `False` whatever `profile=` says
    for providers that add OAuth credentials to HTTP requests only (`openai-chatgpt`, `openai-codex`),
    and `OpenAICodexModel`, whose HTTP authentication or session headers cannot configure the SDK socket client.
    Per-request credentials are a runtime fallback instead: API key callbacks, workload identities, Azure AD token
    providers and HTTP client authentication use HTTP regardless of this capability flag.
    """

    openai_responses_supports_websocket_stream_id: bool
    """Whether the Responses WebSocket endpoint runs concurrent responses on separate `stream_id` lanes.

    When `True`, concurrent requests that
    [`openai_transport='websocket'`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_transport] sends
    over the model's socket each run on their own named `stream_id` lane. When `False`, requests send no `stream_id`
    and the socket runs one at a time, sending the others over HTTP, since an endpoint that doesn't route events by
    `stream_id` would hand one request another's events. When unset, the socket decides by the host of the SDK
    client's WebSocket URL when it opens: lanes on `api.openai.com`, one at a time on any other host, including
    services and proxies reached through `OpenAIProvider`. An explicit value wins, set either in the model's
    `profile=` or in a provider subclass's `model_profile`.
    """

    openai_responses_requires_streaming: bool
    """Whether the Responses endpoint serves streaming responses only. Default: `False`.

    When `True`, nominally non-streaming requests are sent with `stream=True` and aggregated from the
    terminal `response.completed` event, so callers see an ordinary non-streaming [`ModelResponse`][pydantic_ai.messages.ModelResponse].
    Set for subscription-auth endpoints (e.g. OpenAI Codex) that reject `stream=False`.
    """

    openai_responses_requires_store_false: bool
    """Whether the Responses endpoint requires `store=false` on every request. Default: `False`.

    When `True`, `store=false` is sent even when no `openai_store` setting is given (the field cannot be
    omitted), and an explicit `openai_store=True` setting is silently overridden, consistent with how
    other backend-rejected settings are dropped.
    """

    openai_responses_rejects_cut_off_reasoning: bool
    """Whether the Responses API rejects a reasoning item whose stream was cut off before the item finished.
    Default: `False`.

    When enabled, `OpenAIResponsesModel` sends the part of the reasoning summary it received as text in the model's
    thinking tags instead of as a reasoning item, unless storage is off for the request, or the response was created
    in background mode or over a WebSocket. In testing, OpenAI answered a request that sent such an item from a
    response that was created with storage on (the default) with a 404 (`Item with id 'rs_…' not found`), and accepted
    it from a response created with `openai_store=False`. `OpenAIProvider` enables it, and `OpenAIResponsesModel` turns
    it off for an Azure OpenAI client. `openai_model_profile` leaves it off, because the behavior is unverified on the
    OpenAI-compatible endpoints that share that profile. `OpenAIProvider(base_url=...)` keeps the flag, as a proxy to
    OpenAI should; for another server that accepts the item, pass
    `profile=OpenAIModelProfile(openai_responses_rejects_cut_off_reasoning=False)`."""

    openai_responses_rejects_cut_off_previous_response: bool
    """Whether the Responses API can refuse a request that continues from a response whose stream was cut off.
    Default: `False`.

    When enabled, `OpenAIResponsesModel` sends a request refused with a 400 once more, without continuing from any
    cut-off response, if `openai_previous_response_id='auto'` continued from one. This doesn't apply to background
    responses or over a WebSocket. `OpenAIProvider` enables it. The Codex, ChatGPT and Gateway Doubleword profiles, and
    Muse models reached through `OpenAIProvider`, turn it off, and `OpenAIResponsesModel` turns it off for an Azure
    OpenAI client. `openai_model_profile` leaves it off. The refusal was reproduced on the OpenAI API only.
    `OpenAIProvider(base_url=...)` keeps the flag, as a proxy to OpenAI should; to raise the refusal instead, pass
    `profile=OpenAIModelProfile(openai_responses_rejects_cut_off_previous_response=False)`.

    It also covers a request in an `openai_conversation_id` conversation refused with a 400 after a cut-off response:
    the function calls of that response that the history lacks are answered as interrupted, and the request is sent
    once more.

    Setting some fields in `extra_body` also raises the refusal: `previous_response_id`, `input` or `conversation` for
    the resend after a cut-off response, and `conversation` or `input` for the conversation one."""

    openai_responses_stored_items_expire: bool
    """Whether the Responses API can stop having a stored response or item that a request names, because it expired
    or was deleted. Default: `False`.

    When enabled, `OpenAIResponsesModel` sends such a request once more without naming what's gone:

    - When an `openai_previous_response_id='auto'` request is answered with `previous_response_not_found`, over HTTP
      or a WebSocket, it is sent with the whole history, no `previous_response_id` and no image generation calls.
      Over HTTP, a request that continued from a response whose stream was cut off is left to
      [`openai_responses_rejects_cut_off_previous_response`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_responses_rejects_cut_off_previous_response]
      instead.
    - When a request is answered with 404 naming an image generation call it sent, whatever the continuation setting,
      it is sent without image generation calls, keeping any `previous_response_id`. Conversation requests raise the
      error.

    Neither runs when `extra_body` sets `previous_response_id`, `input` or `conversation`. `OpenAIProvider` enables
    it. The Codex, ChatGPT and Gateway Doubleword profiles, and Muse models reached through `OpenAIProvider`, turn it
    off, and `OpenAIResponsesModel` turns it off for an Azure OpenAI client. `openai_model_profile` leaves it off.
    `OpenAIProvider(base_url=...)` keeps the flag, as a proxy to OpenAI should; to raise the error instead, pass
    `profile=OpenAIModelProfile(openai_responses_stored_items_expire=False)`."""

    openai_responses_background_items_expire: bool
    """Whether the API deletes a background response's stored items soon after it completes.
    Default: `False`.

    When enabled, `OpenAIResponsesModel` keeps a background response's empty reasoning item,
    sends it back by its ID for 5 minutes after the response completed, and after that sends
    the response without item IDs. `OpenAIProvider` enables it, and it is off for an Azure
    client. Turning it off drops the empty reasoning item and always sends the response's
    other items by their IDs, which OpenAI rejects, so only do that for another server that
    accepts it: `profile=OpenAIModelProfile(openai_responses_background_items_expire=False)`.
    """

    openai_supports_input_token_counting: bool
    """Whether the provider exposes server-side input-token counting (`responses/input_tokens`). Default: `True`.

    When `False`, `count_tokens()` raises a `UserError` that is also a `NotImplementedError` instead of calling a
    missing endpoint.
    """

    openai_supports_batch_api: bool
    """Whether the provider serves the [OpenAI Batch API](https://platform.openai.com/docs/guides/batch) for Responses API
    requests. Default: `False`.

    [`BatchModelRequests`][pydantic_ai.capabilities.BatchModelRequests] and
    [`model_request_batch`][pydantic_ai.direct.model_request_batch] use it with `OpenAIResponsesModel`, which uploads a
    batch's requests with `POST /v1/files` and submits them with `POST /v1/batches` for the `/v1/responses` endpoint.
    Set by `OpenAIProvider`, also for an OpenAI-compatible `base_url`, except with an Azure OpenAI client, whose
    batches need a batch deployment. Set it in a custom profile for another provider that serves these endpoints, or
    to `False` for an endpoint that doesn't.
    """


def validate_openai_profile(profile: ModelProfile) -> None:
    """Validate an OpenAI-compatible profile after resolution. Called from `OpenAIChatModel.__init__`."""
    if profile.get('openai_chat_send_back_thinking_parts') == 'field' and not profile.get('openai_chat_thinking_field'):
        raise UserError(
            'If `openai_chat_send_back_thinking_parts` is "field", '
            '`openai_chat_thinking_field` must be set to a non-None value.'
        )


def openai_model_profile(model_name: str) -> ModelProfile:
    """Get the model profile for an OpenAI model."""
    reasoning = _reasoning_support(model_name)

    # `phase` is supported by gpt-5.3-codex, gpt-5.4 and later mainline models, including gpt-5.6
    # (its responses label messages with `phase`, as recorded in the reasoning-mode cassette) and
    # gpt-6 models (live-verified 2026-09).
    # See https://developers.openai.com/api/docs/guides/prompt-guidance.
    supports_phase = model_name.startswith(('gpt-5.3-codex', 'gpt-5.4', 'gpt-5.5', 'gpt-5.6', *_GPT_6_MODEL_PREFIXES))

    # The o1-mini model doesn't support the `system` role, so we default to `user`.
    # See https://github.com/pydantic/pydantic-ai/issues/974 for more details.
    openai_system_prompt_role = 'user' if model_name.startswith('o1-mini') else None

    # Check if the model supports web search (only specific search-preview models)
    supports_web_search = '-search-preview' in model_name
    supports_image_output = (
        model_name.startswith(('gpt-5', *_GPT_6_MODEL_PREFIXES))
        or 'o3' in model_name
        or '4.1' in model_name
        or '4o' in model_name
    )

    # OpenAI's native `tool_search` tool with `defer_loading` is available on gpt-5.4 and later
    # mainline families (https://developers.openai.com/api/docs/guides/tools-tool-search; GPT-5.6
    # and the GPT-6 family verified live). Like the other gates in
    # this function, this enumerates known versions rather than matching open-endedly, so a new
    # family must be added here explicitly once confirmed; until then it falls back to local search.
    # gpt-5.4-nano (incl. its dated snapshots) rejects `tool_search` with a 400, and its model page
    # leaves it out of the supported tools: https://developers.openai.com/api/docs/models/gpt-5.4-nano
    supports_tool_search = model_name.startswith(
        ('gpt-5.4', 'gpt-5.5', 'gpt-5.6', *_GPT_6_MODEL_PREFIXES)
    ) and not model_name.startswith('gpt-5.4-nano')
    supported_native_tools = _OPENAI_BASE_BUILTINS | {ToolSearchTool} if supports_tool_search else _OPENAI_BASE_BUILTINS

    # Explicit prompt cache breakpoints are supported on gpt-5.6 and later models, on both the
    # Chat Completions and Responses APIs. Like the other gates in this function, this enumerates
    # known versions rather than matching open-endedly.
    # See https://developers.openai.com/api/docs/guides/prompt-caching#choose-a-caching-mode.
    supports_prompt_cache_breakpoints = model_name.startswith(('gpt-5.6', *_GPT_6_MODEL_PREFIXES))
    # Structured Outputs (output mode 'native') is only supported with the gpt-4o-mini, gpt-4o-mini-2024-07-18,
    # and gpt-4o-2024-08-06 model snapshots and later. We leave it in here for all models because the
    # `default_structured_output_mode` is `'tool'`, so `native` is only used when the user specifically uses
    # the `NativeOutput` marker, so an error from the API is acceptable.
    profile = OpenAIModelProfile(
        json_schema_transformer=(
            _GptOssJsonSchemaTransformer if model_name.startswith('gpt-oss') else OpenAIJsonSchemaTransformer
        ),
        supports_json_schema_output=True,
        supports_json_object_output=True,
        supports_image_output=supports_image_output,
        supports_thinking=reasoning.supported,
        thinking_always_enabled=reasoning.always_enabled,
        openai_system_prompt_role=openai_system_prompt_role,
        openai_chat_supports_web_search=supports_web_search,
        openai_supports_encrypted_reasoning_content=reasoning.supported,
        openai_supports_reasoning=reasoning.supported,
        thinking_enabled_by_default=reasoning.enabled_by_default,
        openai_supports_reasoning_effort_none=reasoning.can_be_disabled,
        openai_responses_supports_reasoning_mode=reasoning.supports_mode,
        openai_responses_supports_reasoning_context=reasoning.supports_context,
        openai_supports_phase=supports_phase,
        openai_supports_prompt_cache_breakpoints=supports_prompt_cache_breakpoints,
        openai_supports_minimal_reasoning_effort=(
            'minimal' in reasoning.efforts
            if reasoning.efforts is not None
            else not model_name.startswith(('gpt-5.6', *_GPT_6_MODEL_PREFIXES))
        ),
        supported_native_tools=supported_native_tools,
    )
    if reasoning.efforts is not None:
        profile['openai_reasoning_efforts'] = reasoning.efforts
    if model_name.startswith('gpt-oss'):
        # gpt-oss gives a mid-conversation `system` message little more weight than the user's own words: on hosts
        # that pass one through as a native system turn, a user message written to look like an application frame
        # can override the application's rule, while `<system>` blocks in a user turn hold on every host measured.
        # That's a fact about the model, not the host, so gpt-oss gets the blocks even from a provider that turns the
        # native role on for OpenAI's other models. A provider whose route measures otherwise sets the flag in its own
        # `model_profile`, which merges after this one.
        profile['supports_inline_system_prompts'] = False
        # gpt-oss keeps to its system prompt more reliably once told what the `<system>` blocks mean, so it gets the
        # announcement from the first request (see the field's docstring). Here rather than in
        # `harmony_model_profile`, which builds on this one, because not every host of gpt-oss uses that.
        profile['default_framing_announcement'] = 'always'
        # The announcement is a system message of its own ahead of the instructions, and OpenAI's reference gpt-oss
        # chat template keeps only the first system message as the developer message and drops any other, so the
        # instructions would be lost: merge the leading system messages into one, as `VLLMProvider` does.
        # https://huggingface.co/openai/gpt-oss-120b/raw/main/chat_template.jinja
        profile['openai_chat_supports_multiple_system_messages'] = False
    elif model_name.startswith('gpt-'):
        # OpenAI's own GPT models, not other models served through an OpenAI-compatible API (see the fields' docstrings).
        profile['delegates_unprompted'] = True
        profile['reinterprets_malformed_inputs'] = True
        profile['omits_handoff_evidence'] = True
        profile['ignores_stated_runtime_constraints'] = True
        if model_name.startswith('gpt-6.1-sol'):
            # With its native mid-conversation system role, GPT-6.1 Sol lost a request-scoped reminder once it called
            # a tool. With sealed `<system>` blocks it kept it, and measured the same on every other cell (see
            # `needs_sealed_system_blocks`).
            profile['supports_inline_system_prompts'] = False
            profile['needs_sealed_system_blocks'] = True
    return profile


def _gpt_oss_schema_profile(model_name: str) -> ModelProfile:  # pyright: ignore[reportUnusedFunction]
    """The gpt-oss schema fix alone, for providers that serve gpt-oss without `openai_model_profile`.

    Callers only pass gpt-oss model names.
    """
    return OpenAIModelProfile(json_schema_transformer=_GptOssJsonSchemaTransformer)


def is_openai_live_model(model_name: str) -> bool:
    """Whether a model name belongs to OpenAI's GPT-Live API rather than its Realtime API.

    The two are different protocols on the same provider, so the model name is what picks between
    them — see [`OpenAILiveModel`][pydantic_ai.realtime.openai_live.OpenAILiveModel].
    """
    return model_name.startswith('gpt-live')


def is_openai_computer_use_model(model_name: str) -> bool:
    """Whether OpenAI offers its native computer tool on this model.

    GPT-5.4 (with mini and pro), GPT-5.5 (with pro), GPT-5.6 and GPT-6 accept it. GPT-5.4 nano, GPT-5.3 Codex and
    GPT-5.2 reject it, though they accept tool search. A new model family gets the `computer` function tool until it
    is added here.
    """
    return model_name.startswith(
        ('gpt-5.4', 'gpt-5.5', 'gpt-5.6', *_GPT_6_MODEL_PREFIXES)
    ) and not model_name.startswith('gpt-5.4-nano')


def openai_live_model_profile(model_name: str) -> RealtimeModelProfile:
    """Get the realtime model profile for an OpenAI GPT-Live model.

    Live is far more constrained than the Realtime API: it owns turn-taking entirely (no manual
    turns, no server-side interruption or truncation), speaks rather than writes, takes an image only
    for its delegated backend to respond to, and seeds from text alone. It also has no end-of-turn frame, so Pydantic AI infers the boundary.
    """
    return {
        # Images go to the delegated backend, which only sees one when it runs on it.
        'supports_image_input': True,
        'image_input_requires_response': True,
        'supports_manual_turn_control': False,
        'supports_interruption': False,
        'supports_output_truncation': False,
        'supports_text_output': False,
        'supports_session_seeding': True,
        # A system prompt asking for a reply goes to the backend as a developer message, and Live hears it as context.
        'supports_system_messages': True,
        'supports_seeding_images': False,
        'supports_seeding_audio': False,
        # The agent's instructions are the backend's; the voice model's own prompt can be added to mid-session.
        'supports_appending_voice_instructions': True,
        # A server relays the browser's offer and attaches a sideband. Live has no client secrets.
        'supports_webrtc': True,
        # Speech and delegated work run independently: the Live model can keep the conversation going
        # while the backend works, so a tool call doesn't hold up speech, and there's no mode that waits.
        'async_tool_call_mode': 'always',
        # The tools are the backend's, and a `session.update` of `delegation.responses.tools` replaces them
        # mid-session: the backend calls a tool it adds from its next response on (checked live).
        'supports_tool_updates': True,
        # The backend runs web search; Live refuses every other native Responses tool (checked live).
        'supported_native_tools': frozenset({WebSearchTool}),
        # The delegated backend does the reasoning, so `thinking` sets its effort. Whether a given backend
        # reasons at all is its own profile's call, so a backend that doesn't still ignores the setting.
        'supports_thinking': True,
        'emits_input_speech_events': False,
        'synthesizes_turn_boundary': True,
        # The spoken replies are inferred turns; the requests that spend tokens are the backend's.
        'responses_are_requests': False,
        # Live reports its own context usage as a fraction; the tokens it reports are the backend's.
        'response_usage_covers_context': False,
        # Not documented, but every `usage_ratio` Live reports is a whole number of tokens over 128,000.
        'context_window': 128_000,
        'audio_input_sample_rate': 24000,
        'audio_output_sample_rate': 24000,
    }


def openai_realtime_model_profile(model_name: str) -> RealtimeModelProfile:
    """Get the realtime model profile for an OpenAI realtime model."""
    if is_openai_live_model(model_name):
        return openai_live_model_profile(model_name)
    return {
        'supports_image_input': True,
        'supports_manual_turn_control': True,
        'supports_interruption': True,
        'supports_output_truncation': True,
        'supports_session_seeding': True,
        # A mid-session `system` message is taken as instructions (checked live on `gpt-realtime` and
        # `gpt-realtime-2.1`, and on Azure).
        'supports_system_messages': True,
        'supports_webrtc': True,
        'supports_seeding_images': True,
        'supports_seeding_audio': True,
        # The realtime models keep talking while a tool call is outstanding — they're tuned to
        # emit filler ("let me check that") rather than going silent — and answer the user before the
        # result is back (verified live 2026-09-25 with a 15-second tool), so there's no per-tool
        # wire flag to set, unlike Gemini. The session already runs tools in the background and
        # defers `response.create` while a response is active, so this is true end to end.
        'async_tool_call_mode': 'always',
        # A `session.update` with a new `tools` array mid-session takes effect: a tool it adds is called from the next
        # response on, and the conversation so far is kept (checked live on `gpt-realtime`, and on Azure).
        'supports_tool_updates': True,
        'emits_input_speech_events': True,
        'audio_input_sample_rate': 24000,
        'audio_output_sample_rate': 24000,
        # Reasoning effort is only accepted by the `gpt-realtime-2*` reasoning models; the GA
        # `gpt-realtime` (and its dated `gpt-realtime-2025-…` snapshots) rejects it ("Unsupported
        # option for this model"), so match the version number at a `-`/`.` boundary.
        'supports_thinking': bool(re.match(r'gpt-realtime-2(?:[.-]|$)', model_name)),
    }


_STRICT_INCOMPATIBLE_KEYS = [
    'minLength',
    'maxLength',
    'patternProperties',
    'unevaluatedProperties',
    'propertyNames',
    'minProperties',
    'maxProperties',
    'unevaluatedItems',
    'contains',
    'minContains',
    'maxContains',
    'uniqueItems',
]

_STRICT_COMPATIBLE_STRING_FORMATS = [
    'date-time',
    'time',
    'date',
    'duration',
    'email',
    'hostname',
    'ipv4',
    'ipv6',
    'uuid',
]

_REGEX_LOOKAROUND_TOKENS = ('(?=', '(?!', '(?<=', '(?<!')

_TYPE_BEARING_KEYS = ('type', '$ref', 'anyOf', 'oneOf', 'allOf', 'enum', 'const')
"""Keywords whose presence means a schema node describes a concrete type.

Used to tell whether an array's `items` actually types its elements. A node without any of these
(e.g. `{}`, `True`, or `{'description': '...'}`) is untyped and rejected by OpenAI strict mode."""

_TOP_LEVEL_DEFINITION_REF = re.compile(r'#/(\$defs|definitions)/[^/]+')
"""A local `$ref` to a top-level definition, the only JSON pointer other than `#` that OpenAI strict mode resolves."""

_sentinel = object()

_STRICT_MAX_NESTING_DEPTH = 10
_STRICT_MAX_PROPERTIES = 5000
"""OpenAI's limits on one strict schema, enforced by both the Chat Completions and Responses APIs.

https://developers.openai.com/api/docs/guides/structured-outputs#objects-have-limitations-on-nesting-depth-and-size
"""


def _exceeds_strict_size_limits(schema: JsonSchema) -> bool:
    """Whether a schema has more levels of nested objects, or more object properties, than OpenAI's strict mode allows.

    The API counts the schema and each of its definitions on their own, without following `$ref`s.
    """
    root, definitions = split_definitions(schema)
    for part in [root, *definitions]:
        objects = list(inline_objects(part))
        if max((depth for _, depth in objects), default=0) > _STRICT_MAX_NESTING_DEPTH:
            return True
        if sum(len(node['properties']) for node, _ in objects) > _STRICT_MAX_PROPERTIES:
            return True
    return False


def _regex_contains_lookaround(pattern: str) -> bool:
    escaped = False
    for i, char in enumerate(pattern):
        if escaped:
            escaped = False
            continue
        if char == '\\':
            escaped = True
            continue
        if pattern.startswith(_REGEX_LOOKAROUND_TOKENS, i):
            return True
    return False


@dataclass(init=False)
class OpenAIJsonSchemaTransformer(JsonSchemaTransformer):
    """Recursively handle the schema to make it compatible with OpenAI strict mode.

    See https://platform.openai.com/docs/guides/function-calling?api-mode=responses#strict-mode for more details,
    but this basically just requires:
    * `additionalProperties` must be set to false for each object in the parameters
    * all fields in properties must be marked as required
    """

    _strict_supports_length_constraints: ClassVar[bool] = False

    def __init__(self, schema: JsonSchema, *, strict: bool | None = None):
        super().__init__(schema, strict=strict)
        self.root_ref = schema.get('$ref')
        if self.root_ref is not None:
            root_key = _definition_key(self.root_ref, self.defs)
            root_schema = self.defs.get(root_key)
            if isinstance(root_schema, bool):
                if not root_schema:
                    raise UserError('OpenAI does not support boolean `false` root schemas, which reject all inputs.')
                # Resolve boolean roots before the walk can rewrite their references to `#`.
                self.schema = {key: value for key, value in schema.items() if key != '$ref'}
                self.root_ref = None

    def walk(self) -> JsonSchema:
        # Note: OpenAI does not support anyOf at the root in strict mode
        # However, we don't need to check for it here because we ensure in pydantic_ai._utils.check_object_json_schema
        # that the root schema either has type 'object' or is recursive.
        result = super().walk()

        # Draft-07 `definitions` (where zod v4, via the MCP TypeScript SDK, puts a recursive subschema) are referenced
        # like `$defs`, so their entries need the same handling to be valid in strict mode.
        if definitions := result.get('definitions'):
            result['definitions'] = {key: self._handle(value) for key, value in definitions.items()}

        # For recursive models, we need to tweak the schema to make it compatible with strict mode.
        # Because the following should never change the semantics of the schema we apply it unconditionally.
        if self.root_ref is not None:
            self._merge_root_definition(result, self.root_ref)

        return result

    def _merge_root_definition(self, result: JsonSchema, root_ref: str) -> None:
        """Replace the root `$ref` of the walked schema `result` with the content of the definition it names."""
        result.pop('$ref', None)  # We replace references to the root_ref with just '#' in the transform method
        # A transformer that inlines definitions has already written a `definitions` root out.
        if not self.prefer_inlined_defs and root_ref.startswith('#/definitions/'):
            definition = resolve_json_pointer(result, root_ref)
            # The root keeps the document's `definitions` and `$defs` maps, which `$ref`s are resolved against.
            if isinstance(definition, dict) and (
                content := {k: v for k, v in definition.items() if k not in DEFINITION_KEYS}
            ):
                # `transform()` moves a `$ref` that has keys next to it, `definitions` included, into `anyOf`. Beside
                # the root's own content, that `anyOf` would only require the root to match itself.
                if result.get('anyOf') == [{'$ref': '#'}]:
                    del result['anyOf']
                result.update(content)
        else:
            root_schema = self.defs.get(_definition_key(root_ref, self.defs))
            assert not isinstance(root_schema, bool)
            result.update(root_schema or {})

    def transform(self, schema: JsonSchema) -> JsonSchema:
        # Remove unnecessary keys
        schema.pop('title', None)
        schema.pop('$schema', None)
        schema.pop('discriminator', None)

        default = schema.get('default', _sentinel)
        if default is not _sentinel:
            # the "default" keyword is not allowed in strict mode, but including it makes some Ollama models behave
            # better, so we keep it around when not strict
            if self.strict is True:
                schema.pop('default', None)
            elif self.strict is None:  # pragma: no branch
                self.is_strict_compatible = False

        if schema_ref := schema.get('$ref'):
            self._transform_ref(schema, schema_ref)

        self._transform_strict_incompatible_values(schema)

        schema_type = schema.get('type')
        if 'oneOf' in schema:
            # OpenAI does not support oneOf in strict mode
            if self.strict is True:
                schema['anyOf'] = schema.pop('oneOf')
            else:
                self.is_strict_compatible = False

        if schema_type == 'object':
            self._transform_object(schema)

        if schema_type == 'array':
            self._check_array_items(schema)
        return schema

    def _transform_ref(self, schema: JsonSchema, schema_ref: str) -> None:
        if schema_ref == self.root_ref:
            schema['$ref'] = '#'
        elif (
            self.strict is None and schema_ref.startswith('#/') and not _TOP_LEVEL_DEFINITION_REF.fullmatch(schema_ref)
        ):
            # A pointer elsewhere in the schema, like the `#/properties/from` that `zod-to-json-schema`
            # (used by the MCP TypeScript SDK) emits for a reused subschema, is rejected in strict mode.
            self.is_strict_compatible = False
        if len(schema) > 1:
            # OpenAI Strict mode doesn't support siblings to "$ref", but _does_ allow siblings to "anyOf".
            # So if there is a "description" field or any other extra info, we move the "$ref" into an "anyOf":
            schema['anyOf'] = [{'$ref': schema.pop('$ref')}]

    def _transform_strict_incompatible_values(self, schema: JsonSchema) -> None:
        incompatible_values = self._strict_incompatible_values(schema)
        description = schema.get('description')
        if incompatible_values:
            if self.strict is True:
                notes: list[str] = []
                for key, value in incompatible_values.items():
                    schema.pop(key)
                    notes.append(f'{key}={value}')
                notes_string = ', '.join(notes)
                schema['description'] = notes_string if not description else f'{description} ({notes_string})'
            elif self.strict is None:  # pragma: no branch
                self.is_strict_compatible = False

    def _strict_incompatible_values(self, schema: JsonSchema) -> dict[str, Any]:
        """The keywords in `schema` that strict mode doesn't support, with their values."""
        incompatible_values: dict[str, Any] = {}
        for key in _STRICT_INCOMPATIBLE_KEYS:
            if self._strict_supports_length_constraints and key in ('minLength', 'maxLength'):
                continue
            value = schema.get(key, _sentinel)
            if value is not _sentinel:
                incompatible_values[key] = value
        if format := schema.get('format'):
            if format not in _STRICT_COMPATIBLE_STRING_FORMATS:
                incompatible_values['format'] = format
        pattern = schema.get('pattern')
        if isinstance(pattern, str) and _regex_contains_lookaround(pattern):
            incompatible_values['pattern'] = pattern
        return incompatible_values

    def _transform_object(self, schema: JsonSchema) -> None:
        # Always ensure 'properties' key exists - OpenAI drops objects without it
        if 'properties' not in schema:
            schema['properties'] = dict[str, Any]()

        if self.strict is True:
            # additional properties are disallowed
            schema['additionalProperties'] = False

            # all properties are required
            schema['required'] = list(schema['properties'].keys())

        elif self.strict is None:
            if schema.get('additionalProperties', None) not in (None, False):
                self.is_strict_compatible = False
            else:
                # additional properties are disallowed by default
                schema['additionalProperties'] = False

            if 'properties' not in schema or 'required' not in schema:
                self.is_strict_compatible = False
            elif any(k not in schema['required'] for k in schema['properties'].keys()):
                self.is_strict_compatible = False

    def _check_array_items(self, schema: JsonSchema) -> None:
        # OpenAI strict mode requires an array to describe its elements' type via `items`. A bare
        # `list` produces an empty `items: {}`, `list[Any]` a boolean `items: true`, and a schema
        # may omit `items` entirely; none of these give the element a type, so they're rejected by
        # the API in strict mode and there's no way to repair them without inventing an element
        # type. `items` only types its elements when it's a schema object carrying a type-bearing
        # keyword (a boolean node, `{}`, or a metadata-only node like `{'description': ...}` does
        # not).
        # See https://github.com/pydantic/pydantic-ai/issues/4425
        items = schema.get('items')
        has_typed_items = isinstance(items, dict) and any(key in items for key in _TYPE_BEARING_KEYS)
        if not has_typed_items and not schema.get('prefixItems'):
            if self.strict is True:
                raise UserError(
                    'OpenAI strict mode requires array items to have a type, but got an untyped array '
                    '(e.g. a bare `list`). Add a type parameter such as `list[str]`, or set `strict=False`.'
                )
            elif self.strict is None:  # pragma: no branch
                self.is_strict_compatible = False


class _GptOssInlineDefsJsonSchemaTransformer(InlineDefsJsonSchemaTransformer):
    """`InlineDefsJsonSchemaTransformer` for the gpt-oss models, which don't see a tool schema's `$defs` on any host.

    A `$ref` the inliner doesn't walk to, such as one under a `type` list like `['object', 'null']`, would be left
    pointing at a definition it dropped, so such a schema is kept as it was.
    """

    def walk(self) -> JsonSchema:
        inlined = super().walk()
        if any(resolve_json_pointer(inlined, ref, as_written=True) is None for ref in _refs(inlined)):
            return self.schema
        return inlined


class _GptOssJsonSchemaTransformer(OpenAIJsonSchemaTransformer):
    """`OpenAIJsonSchemaTransformer` on a schema whose `$defs` are inlined first, for the gpt-oss models.

    gpt-oss doesn't see a tool schema's `$defs`, wherever it's served, so it guesses the shape of every field that
    refers to one and fails validation. Only recursive definitions, which can't be inlined, are kept under `$defs`.
    """

    def walk(self) -> JsonSchema:
        inlined = _GptOssInlineDefsJsonSchemaTransformer(self.schema).walk()
        transformer = OpenAIJsonSchemaTransformer(inlined, strict=self.strict)
        result = transformer.walk()
        self.is_strict_compatible = transformer.is_strict_compatible
        return result


def _refs(node: object) -> Iterator[str]:
    """Every `$ref` in `node`, at any depth."""
    if isinstance(node, dict):
        for key, value in cast(dict[str, object], node).items():
            if key == '$ref' and isinstance(value, str):
                yield value
            else:
                yield from _refs(value)
    elif isinstance(node, list):
        for value in cast(list[object], node):
            yield from _refs(value)


class _OpenAIGuardedJsonSchemaTransformer(OpenAIJsonSchemaTransformer):
    def transform(self, schema: JsonSchema) -> JsonSchema:
        schema = super().transform(schema)
        if schema.get('type') == 'array' and schema.get('prefixItems'):
            # `prefixItems` alone does not satisfy OpenAI's typed-items requirement; keep unnormalized tuple schemas
            # conservative.
            if self.strict is True:
                raise UserError(
                    'Pydantic AI cannot use this tuple schema with `prefixItems` in OpenAI strict mode. '
                    'Use a bounded list such as `Annotated[list[int], Field(min_length=4, max_length=4)]`, '
                    'or set `strict=False`.'
                )
            elif self.strict is None:
                self.is_strict_compatible = False
        return schema


# Selected by `OpenAIProvider.model_profile`, rather than the shared `openai_model_profile`.
class _OpenAIJsonSchemaTransformer(_OpenAIGuardedJsonSchemaTransformer):  # pyright: ignore[reportUnusedClass]
    _strict_supports_length_constraints = True

    def __init__(self, schema: JsonSchema, *, strict: bool | None = None):
        super().__init__(schema, strict=strict)
        self._has_non_definition_ref = False
        self._normalized_single_item_tuple = False

    def walk(self) -> JsonSchema:
        self._has_non_definition_ref = False
        self._normalized_single_item_tuple = False
        result = super().walk()
        if self._normalized_single_item_tuple and self._has_non_definition_ref:
            # This walk has no path context, so a non-definition ref might target a changed `items` or removed
            # `prefixItems` node. Wait until the full walk to catch refs before or after the array, then rerun the
            # guarded transformer on the original schema to preserve its reference behavior. The base walk never
            # visits `not`, `if`/`then`/`else`, `propertyNames` or `contains`, so a ref inside those subtrees misses
            # this check and can dangle after normalization.
            transformer = _OpenAIGuardedJsonSchemaTransformer(self.schema, strict=self.strict)
            result = transformer.walk()
            self.is_strict_compatible = transformer.is_strict_compatible
        if self.strict is None and self.is_strict_compatible and _exceeds_strict_size_limits(result):
            # OpenAI rejects such a schema in strict mode but accepts it without.
            self.is_strict_compatible = False
        return result

    def _handle_array(self, schema: JsonSchema) -> JsonSchema:
        prefix_items: list[JsonSchema | bool] | None = schema.get('prefixItems')
        if (
            self.strict is not False
            and schema.get('type') == 'array'
            and isinstance(prefix_items, list)
            and len(prefix_items) == 1
            and type(max_items := schema.get('maxItems')) is int
            and max_items == 1
        ):
            schema['items'] = prefix_items[0]
            del schema['prefixItems']
            self._normalized_single_item_tuple = True
        return super()._handle_array(schema)

    def transform(self, schema: JsonSchema) -> JsonSchema:
        if '$dynamicRef' in schema:
            self._has_non_definition_ref = True

        schema_ref = schema.get('$ref')
        if (
            isinstance(schema_ref, str)
            and schema_ref not in ('#', self.root_ref)
            and not _TOP_LEVEL_DEFINITION_REF.fullmatch(schema_ref)
        ):
            self._has_non_definition_ref = True

        return super().transform(schema)
