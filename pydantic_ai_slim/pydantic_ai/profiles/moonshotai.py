from __future__ import annotations as _annotations

from . import ModelProfile


def moonshotai_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for a MoonshotAI model."""
    # Kimi reasoning models (kimi-k2.5/k2.6/k2.7-code, …) accept reasoning_effort and emit
    # reasoning_content; the moonshot-v1/instruct models don't. `thinking_always_enabled` is left
    # to the direct provider, since the `reasoning_effort='none'` quirk is specific to the
    # `api.moonshot.ai` endpoint and this profile is also routed through OpenRouter, Heroku and Bedrock.
    is_reasoning = model_name.lower().startswith(
        ('kimi-k2.5', 'kimi-k2.6', 'kimi-k2.7', 'kimi-k2-thinking', 'kimi-k3', 'kimi-thinking')
    )
    profile = ModelProfile(
        ignore_streamed_leading_whitespace=True,
        supports_thinking=is_reasoning,
    )
    if model_name.lower().startswith('kimi-k3'):
        # Kimi K3 resists a copied frame much better with sealed `<system verified>` blocks than with plain ones, and
        # loses nothing measured on the routes without a mid-conversation system role.
        profile['needs_sealed_system_blocks'] = True
    return profile
