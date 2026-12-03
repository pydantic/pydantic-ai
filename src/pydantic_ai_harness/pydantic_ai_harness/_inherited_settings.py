"""The run settings a nested model request inherits when it reuses the run's own model.

Data-handling, safety/compliance, attribution/metadata, residency/routing settings and request headers carry over,
so a choice such as `openai_store=False` holds for every request a run makes. Output-shaping, timeout, retry,
reasoning, tool and server-side conversation settings stay scoped to the outer run.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache

from pydantic import ConfigDict, TypeAdapter, with_config

from pydantic_ai.realtime.settings import RealtimeModelSettings
from pydantic_ai.settings import ModelSettings, ToolOrOutput


@with_config(ConfigDict(arbitrary_types_allowed=True))
class _InheritedSummarySettings(ModelSettings, total=False):
    """`ModelSettings` extended with the allowlisted provider-specific keys for `model=None` summaries."""

    # Storage opt-outs, retention limits, and provider data-handling policy.
    openai_store: object
    openai_prompt_cache_retention: object
    xai_store_messages: object
    openrouter_provider: object
    # User/safety identifiers, moderation, and audit metadata/labels.
    openai_user: object
    openai_safety_identifier: object
    openai_moderation: object
    xai_user: object
    anthropic_metadata: object
    google_labels: object
    bedrock_request_metadata: object
    # Data residency, safety settings, guardrails, and regional routing.
    anthropic_inference_geo: object
    bedrock_guardrail_config: object
    bedrock_inference_profile: object
    google_safety_settings: object
    google_model_armor_config: object
    google_interactions_safety_settings: object


# Run settings inherited by a `model=None` summary request: data-handling, safety/compliance,
# attribution/metadata, residency/routing, and request headers. Output-shaping, timeout, retry,
# reasoning, tool, and server-side conversation settings stay scoped to the outer run.
_INHERITED_SUMMARY_SETTINGS: frozenset[str] = (
    _InheritedSummarySettings.__optional_keys__ - ModelSettings.__optional_keys__
) | {'extra_headers'}


@cache
def _inherited_summary_settings_adapter() -> TypeAdapter[_InheritedSummarySettings]:
    return TypeAdapter(_InheritedSummarySettings)


def inherit_run_model_settings(
    ctx_settings: ModelSettings | RealtimeModelSettings | None,
) -> dict[str, object] | None:
    """Copy allowlisted data-handling settings from the run for a `model=None` summary."""
    if not ctx_settings:
        return None
    # Compaction runs in the classic request pipeline, where `ctx.model_settings` never holds `RealtimeModelSettings`.
    raw: Mapping[str, object] = ctx_settings
    inherited: dict[str, object] = {k: v for k, v in raw.items() if k in _INHERITED_SUMMARY_SETTINGS}
    # Preserve an explicit tools-off choice (normalized to `'none'`, since static `[]` is rejected by
    # `Agent._prepare_run`) so native tools configured on `model.settings` stay disabled on the summary request.
    tool_choice = raw.get('tool_choice')
    if tool_choice in ('none', []) or (isinstance(tool_choice, ToolOrOutput) and not tool_choice.function_tools):
        inherited['tool_choice'] = 'none'
    return inherited or None


def inherited_run_settings(ctx_settings: ModelSettings | RealtimeModelSettings | None) -> ModelSettings | None:
    """`inherit_run_model_settings`, validated as `ModelSettings` for a nested agent."""
    inherited = inherit_run_model_settings(ctx_settings)
    return _inherited_summary_settings_adapter().validate_python(inherited) if inherited else None
