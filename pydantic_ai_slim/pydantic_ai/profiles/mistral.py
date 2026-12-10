from __future__ import annotations as _annotations

from typing import Literal, TypeAlias

from . import InlineDefsJsonSchemaTransformer, ModelProfile, merge_profile

MistralReasoningEffort: TypeAlias = Literal['none', 'minimal', 'low', 'medium', 'high', 'xhigh']
"""Native Mistral `reasoning_effort` values, from least to most reasoning."""


class MistralModelProfile(ModelProfile, total=False):
    """Profile for Mistral models (used with `MistralProvider`).

    ALL FIELDS MUST BE `mistral_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.
    """

    mistral_reasoning_efforts: frozenset[MistralReasoningEffort]
    """Native `reasoning_effort` values the model accepts. Default: unset.

    When unset, a model with adjustable reasoning maps every enabled `thinking` level to `'high'` and
    `thinking=False` to `'none'`. When set, each level maps to the closest accepted effort, and
    `thinking=False` to `'none'` if accepted, else the lowest accepted effort.
    """

    mistral_supports_user_message_after_tool_message: bool
    """Whether the API accepts a `user` message directly after a `tool` message.

    When `False`, `MistralModel` puts an assistant message with the text `'OK'` between the two, for endpoints
    that reject the sequence with `Unexpected role 'user' after role 'tool'`. When unset, `MistralModel` decides by
    the host of the provider's base URL: `True` on Mistral's own API (`api.mistral.ai`), `False` on any other host,
    such as a self-hosted or Mistral-compatible endpoint. An explicit value wins, set either in the model's `profile=`
    or in a provider subclass's `model_profile`.
    """


def mistral_model_profile(model_name: str) -> ModelProfile:
    """Get the model profile for a Mistral model."""
    # Mistral's tool-calling chat template uses tool call IDs of exactly 9 alphanumerics, and a model that
    # validates them rejects any other ID with a 400: `voxtral-small` on La Plateforme does, and so do
    # self-hosted deployments of the template. Most models don't check, but IDs that already fit are sent
    # unchanged, so this is set for every Mistral model rather than tracking which deployments validate.
    # See https://github.com/pydantic/pydantic-ai/issues/9096.
    profile = ModelProfile(tool_call_id_length=9)
    # `zai-glm-5`, `zai-glm-latest` and `glm-5-latest` are aliases of `zai-glm-5-3` on Mistral's API, so they
    # serve the same model.
    if model_name.startswith('zai-glm-5-3-') or model_name in {
        'zai-glm-5-3',
        'zai-glm-5',
        'zai-glm-latest',
        'glm-5-latest',
    }:
        # GLM-5.3 stringifies nested tool arguments when the field schema is a `$ref` into `$defs`.
        # See https://github.com/pydantic/pydantic-ai/issues/10243 and `zai_model_profile`.
        profile = merge_profile(profile, ModelProfile(json_schema_transformer=InlineDefsJsonSchemaTransformer))
    if model_name.startswith('magistral'):
        return merge_profile(profile, ModelProfile(supports_thinking=True, thinking_always_enabled=True))
    return profile
