"""Named hosted endpoints using core's OpenAI-compatible model and provider."""

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, TypeAlias

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model, infer_model
from pydantic_ai.providers import Provider

if TYPE_CHECKING:
    from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

InferenceProvider: TypeAlias = 'Provider[object] | OpenAICompatibleProvider'
"""A core provider class, or the named OpenAI-compatible provider these services use."""

# Each link documents the service's base URL and API key.
# OrcaRouter and Synthetic are checked against their docs and model lists only, with no live inference call.
ENDPOINTS = {
    # https://docs.orcarouter.ai/compatibility/openai-sdk.md
    'orcarouter': 'https://api.orcarouter.ai/v1',
    # https://docs.refuseless.com/quickstart.md
    'refuseless': 'https://api.refuseless.com/v1',
    # https://dev.synthetic.new/docs/api/overview
    'synthetic': 'https://api.synthetic.new/openai/v1',
    # https://deepinfra.com/docs/openai_api
    'deepinfra': 'https://api.deepinfra.com/v1/openai',
}

MODELS = (
    'orcarouter:deepseek/deepseek-v4.1-flash',
    'refuseless:glm-5.3-abliterated',
    'synthetic:syn:small:text',
    'deepinfra:Qwen/Qwen4-Max',
)
"""Starter catalog entries; any model ID can also be added explicitly."""


def key_variable(name: str) -> str:
    """The environment variable `name`'s API key is read from."""
    return f'{name.upper()}_API_KEY'


def provider(name: str, *, api_key: str | None = None, base_url: str | None = None) -> 'OpenAICompatibleProvider':
    """Build a named service without falling back to OpenAI's credentials or endpoint."""
    from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

    variable = key_variable(name)
    key = api_key if api_key is not None else os.environ.get(variable)
    if not key:
        raise UserError(f'Set `{variable}` or connect with `/login {name}`.')
    return OpenAICompatibleProvider(name, base_url=base_url or ENDPOINTS[name], api_key=key)


def model(name: str, *, provider_factory: Callable[[str], InferenceProvider]) -> Model:
    """Resolve hosted names locally and leave core's names on its own inference path."""
    prefix, _, model_name = name.partition(':')
    if prefix not in ENDPOINTS:
        return infer_model(name, provider_factory=provider_factory)
    return infer_model(f'openai-chat:{model_name}', provider_factory=lambda _: provider_factory(prefix))
