"""A small sibling of the run's model, for capabilities that make their own model calls."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlparse

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai.models.decision import DecisionModel
from pydantic_ai.models.instrumented import InstrumentedModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers import Provider
from pydantic_ai.providers.gateway import is_gateway_provider
from pydantic_ai.tools import RunContext

from ._models import is_request_response_model

CHEAP_MODELS: Mapping[str, str] = {
    'anthropic': 'claude-haiku-5-5',
    'openai': 'gpt-6-luna',
    'google': 'gemini-3.1-flash-lite',
}
"""The small model of each provider, keyed by the provider's `canonical_system`.

These are the ids behind the `small` tier of the documentation's model aliases.
"""

_API_HOSTS: Mapping[str, str] = {
    'anthropic': 'api.anthropic.com',
    'openai': 'api.openai.com',
    'google': 'generativelanguage.googleapis.com',
}


def cheap_model(ctx: RunContext[Any]) -> Model[Any]:
    """The small model of the run's provider, for a capability that makes its own model calls.

    The returned model has the same class and provider instance as the run's model, so it keeps its
    credentials and any gateway route (`gateway/anthropic:` stays on the gateway), but none of its settings,
    which were tuned for the larger model. `InstrumentedModel` is looked through.

    The run's model itself is returned when its provider has no entry in `CHEAP_MODELS` or doesn't send
    to that service's own API or the gateway, such as a Bedrock, Vertex AI, Foundry or Azure client or
    an OpenAI-compatible server; for a `DecisionModel`, which takes its own model ids; when another
    wrapper, such as `ConcurrencyLimitedModel`, adds behaviour a sibling would skip; for a `FallbackModel`,
    which has no single provider; and when it is already the small model.

    Args:
        ctx: The run context, whose `model` the sibling is derived from.

    Raises:
        UserError: If the run's model is not a request-response model, such as a realtime session's.
    """
    run_model = ctx.model
    if not is_request_response_model(run_model):
        raise UserError(f'`cheap_model` needs a request-response model, not {type(run_model).__name__}.')
    model = run_model
    while isinstance(model, InstrumentedModel):
        model = model.wrapped
    provider = model.provider
    # A `DecisionModel` takes its own model ids, not the language models in `CHEAP_MODELS`.
    if isinstance(model, WrapperModel | DecisionModel) or provider is None:
        return run_model
    cheap_name = CHEAP_MODELS.get(provider.canonical_system)
    if cheap_name is None or not _on_provider_api(provider):
        return run_model
    if model.model_name == cheap_name:
        return run_model
    return _sibling(type(model), cheap_name, provider)


def _sibling(model_cls: Callable[..., Model[Any]], name: str, provider: Provider[Any]) -> Model[Any]:
    """A `model_cls` named `name` on `provider`."""
    return model_cls(name, provider=provider)


def _on_provider_api(provider: Provider[Any]) -> bool:
    """Whether the provider sends to its service's own API or the gateway, which take the ids in `CHEAP_MODELS`."""
    return (
        is_gateway_provider(provider) or urlparse(provider.base_url).hostname == _API_HOSTS[provider.canonical_system]
    )


__all__ = ('CHEAP_MODELS', 'cheap_model')
