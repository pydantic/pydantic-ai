"""The provider for the Pydantic AI Gateway's `doubleword` route, which speaks OpenAI Chat Completions."""

from __future__ import annotations as _annotations

from pydantic_ai.profiles import ModelProfile, merge_profile
from pydantic_ai.profiles._family import vendor_family_model_profile
from pydantic_ai.profiles._special_tokens import special_token_route_profile
from pydantic_ai.profiles.openai import OpenAIModelProfile, OpenAIReasoningEffort

from .openai import OpenAIProvider


class DoublewordGatewayProvider(OpenAIProvider):
    """An `OpenAIProvider` on the Gateway's `doubleword` route, with Doubleword's model profiles."""

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        return doubleword_model_profile(model_name)


def doubleword_model_profile(model_name: str) -> ModelProfile:
    """The profile for a model on the Gateway's `doubleword` route.

    Layers the `vendor/model` family profile that other OpenAI-compatible services use on top of the profile
    `OpenAIProvider` gives the route, so a family profile that only says whether the model thinks keeps the
    route's structured output and system prompt flags. Doubleword takes a top-level `reasoning_effort` for
    thinking, with `'none'` to turn it off, or `'minimal'` (the lowest effort) on a model that always reasons,
    and rejects provider-specific fields such as `thinking` or `chat_template_kwargs`. The controls apply only
    to models the family profile says think, so a model without them isn't sent a field it may reject. The
    special-token setting is the one `OpenAIProvider` gives the route.
    """
    profile = merge_profile(
        OpenAIProvider.model_profile(model_name),
        vendor_family_model_profile(model_name),
        special_token_route_profile('openai', model_name),
        # The resends are for refusals seen on the OpenAI API only, so Doubleword raises them.
        OpenAIModelProfile(
            openai_responses_rejects_cut_off_previous_response=False,
            openai_responses_stored_items_expire=False,
        ),
    )
    if not profile.get('supports_thinking'):
        return profile
    # Doubleword documents `none` plus `minimal` through `max`, and may reject `none` on
    # reasoning-only models: https://docs.doubleword.ai/inference-api/reasoning-controls.md. An always-on
    # model gets the efforts without it: `thinking=False` then sends its lowest accepted effort instead of a
    # `'none'` it cannot represent.
    efforts: frozenset[OpenAIReasoningEffort] = frozenset(
        {'minimal', 'low', 'medium', 'high', 'xhigh', 'max'}
        if profile.get('thinking_always_enabled')
        else {'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'}
    )
    return merge_profile(
        profile,
        OpenAIModelProfile(
            openai_chat_supports_max_reasoning_effort=True,
            openai_reasoning_efforts=efforts,
        ),
    )
