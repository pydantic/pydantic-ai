"""A small sibling of the run's model, for capabilities that make their own model calls."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers import Provider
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


def cheap_model(ctx: RunContext[Any]) -> Model[Any]:
    """The small model of the run's provider, for a capability that makes its own model calls.

    The returned model has the same class and provider instance as the run's model, so it keeps its
    credentials and any gateway route (`gateway/anthropic:` stays on the gateway). Wrappers such as
    `InstrumentedModel` are looked through.

    The run's model itself is returned when its provider has no entry in `CHEAP_MODELS`, such as a
    Bedrock, Vertex AI or Azure client, an OpenAI-compatible provider, or a `FallbackModel`, which has
    no single provider. It is also returned when it is already the small model.

    Args:
        ctx: The run context, whose `model` the sibling is derived from.

    Raises:
        UserError: If the run's model is not a request-response model, such as a realtime session's.
    """
    run_model = ctx.model
    if not is_request_response_model(run_model):
        raise UserError(f'`cheap_model` needs a request-response model, not {type(run_model).__name__}.')
    model = run_model
    while isinstance(model, WrapperModel):
        model = model.wrapped
    provider = model.provider
    if provider is None:
        return run_model
    cheap_name = CHEAP_MODELS.get(provider.canonical_system)
    if cheap_name is None or not _on_provider_api(provider):
        return run_model
    if model.model_name == cheap_name:
        return run_model
    model_cls: Callable[..., Model[Any]] = type(model)
    return model_cls(cheap_name, provider=provider)


def _on_provider_api(provider: Provider[Any]) -> bool:
    """Whether the provider talks to the service's own API, whose model ids `CHEAP_MODELS` holds.

    A Bedrock or Vertex AI Anthropic client shares the `anthropic` system but names its models differently.
    """
    client = provider.client
    if type(client).__module__.split('.')[0] == 'anthropic':
        from anthropic import AsyncAnthropic

        return isinstance(client, AsyncAnthropic)
    return True


__all__ = ('CHEAP_MODELS', 'cheap_model')
