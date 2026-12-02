"""The provider for the Pydantic AI Gateway's `doubleword` route, which speaks OpenAI Chat Completions."""

from __future__ import annotations as _annotations

from pydantic_ai.profiles import ModelProfile, merge_profile
from pydantic_ai.profiles._family import vendor_family_model_profile
from pydantic_ai.profiles._special_tokens import special_token_route_profile
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, OpenAIModelProfile, openai_model_profile

from .openai import OpenAIProvider


class DoublewordGatewayProvider(OpenAIProvider):
    """An `OpenAIProvider` on the Gateway's `doubleword` route, with Doubleword's model profiles."""

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        return doubleword_model_profile(model_name)


def doubleword_model_profile(model_name: str) -> ModelProfile:
    """The profile for a model on the Gateway's `doubleword` route.

    Starts from the OpenAI Chat Completions baseline and the `vendor/model` family profile that other
    OpenAI-compatible services use. Doubleword takes a top-level `reasoning_effort` for thinking, with `'none'`
    to turn it off, and rejects provider-specific fields such as `thinking` or `chat_template_kwargs`. The
    controls apply only to models the family profile says think, so a model without them isn't sent a field it
    may reject. The special-token setting is the one `OpenAIProvider` gives the route.
    """
    family = vendor_family_model_profile(model_name)
    if family is None:
        family = openai_model_profile(model_name)
    profile = merge_profile(
        OpenAIModelProfile(json_schema_transformer=OpenAIJsonSchemaTransformer),
        family,
        special_token_route_profile('openai', model_name),
    )
    if not profile.get('supports_thinking'):
        return profile
    return merge_profile(
        profile,
        OpenAIModelProfile(
            openai_chat_supports_max_reasoning_effort=True,
            openai_chat_thinking_false_body={'reasoning_effort': 'none'},
        ),
    )
