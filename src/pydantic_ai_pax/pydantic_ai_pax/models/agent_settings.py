"""How Pax's defaults and saved settings yield to a supplied agent's own model settings."""

from typing import cast

from pydantic_ai.settings import ModelSettings
from pydantic_ai_pax.models.custom_params import BODY_PATHS, without_field

_ANTHROPIC_CACHE = ('anthropic_cache', 'anthropic_cache_instructions', 'anthropic_cache_tool_definitions')


def _covered(own: ModelSettings) -> set[str]:
    """The provider-specific settings that would take precedence over a unified setting `own` sets, or conflict with its own.

    As each model's `_settings_overriding_thinking` and provider cache settings name them, for only the
    provider-specific settings Pax's defaults and saved settings produce: extend it when Pax saves another.
    OpenAI's reasoning effort and deadline can't be combined, so either one in `own` drops the other.
    """
    covered: set[str] = set()
    if 'thinking' in own:
        covered |= {'openai_reasoning_effort', 'openai_reasoning_deadline', 'anthropic_thinking'}
        if isinstance(own['thinking'], str):
            covered.add('anthropic_effort')
    if 'openai_reasoning_effort' in own:
        covered.add('openai_reasoning_deadline')
    if 'openai_reasoning_deadline' in own:
        covered.add('openai_reasoning_effort')
    if 'thinking_summary' in own:
        covered |= {'openai_reasoning_summary', 'anthropic_thinking', 'anthropic_thinking_display'}
    if 'cache' in own:
        covered.update(_ANTHROPIC_CACHE)
    if 'service_tier' in own:
        covered.add('openai_service_tier')
    return covered


def _body_paths(own: ModelSettings) -> list[str]:
    """The request-body fields `own` is sent as; an effort-level `thinking` also as Anthropic's `output_config.effort`."""
    paths = [path for key in own for path in BODY_PATHS.get(key, ())]
    return [*paths, 'output_config.effort'] if isinstance(own.get('thinking'), str) else paths


def settings_beneath(settings: ModelSettings | None, own: ModelSettings | None) -> ModelSettings:
    """Pax's `settings` that only fill what an agent's `own` leave unset.

    A saved `extra_body` keeps the fields `own`'s settings are not sent as (`BODY_PATHS`), such as provider
    routing, beneath `own`'s.
    """
    if not settings or not own:
        return settings or ModelSettings()
    dropped = own.keys() | _covered(own) | {'extra_body'}
    kept = cast(ModelSettings, {key: value for key, value in settings.items() if key not in dropped})
    body = settings.get('extra_body')
    if isinstance(body, dict):
        saved = cast(dict[str, object], body)
        for path in _body_paths(own):
            saved = without_field(saved, path)
        own_body = own.get('extra_body')
        if merged := saved | cast(dict[str, object], own_body) if isinstance(own_body, dict) else saved:
            kept['extra_body'] = merged
    return kept
