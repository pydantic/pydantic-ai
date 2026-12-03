from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, get_args

from opentelemetry.trace import get_current_span

from pydantic_ai import exceptions
from pydantic_ai._fallback import FallbackOn, SpecModelError, spec_exception_types, spec_list
from pydantic_ai._utils import replace_no_init
from pydantic_ai.exceptions import (
    ContentFilterError,
    ModelAPIError,
    OutputTokenLimitExceeded,
    UnsupportedSettingWarning,
    UserError,
)
from pydantic_ai.models import KnownModelName, Model, parse_model_id
from pydantic_ai.tools import AgentDepsT, RunContext

from .abstract import AbstractCapability, AgentModel
from .combined import CombinedCapability
from .model_fallback import ModelFallback

__all__ = ('AvailableModels',)

_SpecFallbackError = Literal[SpecModelError, 'UnsupportedSettingWarning']
"""The exceptions an agent spec can name in `fallback_on`, as for `ModelFallback`."""

_SPEC_FALLBACK_ERRORS: dict[
    str, type[ModelAPIError | ContentFilterError | OutputTokenLimitExceeded | UnsupportedSettingWarning]
] = {name: getattr(exceptions, name) for name in get_args(_SpecFallbackError)}

_SPAN_ATTRIBUTE = 'pydantic_ai.available_models'


@dataclass(init=False)
class AvailableModels(ModelFallback[AgentDepsT]):
    """Use the models whose provider credentials are set in the environment when a run starts.

    Each candidate is a model ID, in order of preference. A candidate is usable when one of the environment
    variables its provider reads its API key from is set. That's checked when each run starts, not when the
    capability is built, so a key set after the agent was built counts. Nothing is sent to the provider to check it.

    The usable candidates then work as [`ModelFallback`][pydantic_ai.capabilities.ModelFallback]'s models: when
    the agent has no model of its own, the first usable one serves the run, and the others are fallen back to
    when it fails. When the agent has a model, it's attempted first and the usable candidates follow it.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import AvailableModels

    # The default candidates: one model per major provider, the Pydantic AI Gateway first.
    agent = Agent(capabilities=[AvailableModels()])

    # Your own candidates, in your order.
    agent = Agent(capabilities=[AvailableModels('anthropic:claude-sonnet-5-5', 'openai:gpt-6.1-sol')])
    ```
    """

    default_models: ClassVar[tuple[KnownModelName, ...]] = (
        'gateway/anthropic:claude-sonnet-5-5',
        'anthropic:claude-sonnet-5-5',
        'openai:gpt-6.1-sol',
        'google:gemini-4-hydrogen',
        'xai:grok-4.7',
    )
    """The candidates used when none are given: the Pydantic AI Gateway first, then one model per major provider.

    These change between releases, as new models come out.
    """

    provider_credentials: ClassVar[Mapping[str, tuple[str, ...]]] = {
        'gateway': ('PYDANTIC_AI_GATEWAY_API_KEY', 'PAIG_API_KEY'),
        'anthropic': ('ANTHROPIC_API_KEY',),
        'openai': ('OPENAI_API_KEY',),
        'openai-chat': ('OPENAI_API_KEY',),
        'openai-responses': ('OPENAI_API_KEY',),
        'google': ('GOOGLE_API_KEY', 'GEMINI_API_KEY'),
        'google-interactions': ('GOOGLE_API_KEY', 'GEMINI_API_KEY'),
        'xai': ('XAI_API_KEY',),
        'groq': ('GROQ_API_KEY',),
        'mistral': ('MISTRAL_API_KEY',),
        'openrouter': ('OPENROUTER_API_KEY',),
        'deepseek': ('DEEPSEEK_API_KEY',),
        'cerebras': ('CEREBRAS_API_KEY',),
        'cohere': ('CO_API_KEY',),
        'fireworks': ('FIREWORKS_API_KEY',),
        'together': ('TOGETHER_API_KEY',),
        'moonshotai': ('MOONSHOTAI_API_KEY',),
        'huggingface': ('HF_TOKEN',),
        'zai': ('ZAI_API_KEY',),
        'meta': ('META_API_KEY',),
        'crusoe': ('CRUSOE_API_KEY',),
        'heroku': ('HEROKU_INFERENCE_KEY',),
        'typesafe': ('TYPESAFE_API_KEY',),
    }
    """The environment variables each provider reads its API key from, keyed by the provider prefix of a model ID.

    The first of a provider's variables that's set decides whether its candidates are usable: set to an empty
    value, it makes them unusable even when a later one is set, as the Gateway provider reads them. A `gateway/...`
    model ID uses the
    `gateway` entry. Providers that authenticate in other ways, like Bedrock's and Google Cloud's credential
    chains, aren't listed: pass the variables that hold their credentials as `credentials`.
    """

    credentials: dict[str, tuple[str, ...]]
    """The environment variables that hold each provider's credentials, on top of `provider_credentials`."""

    _checked: bool = field(repr=False)
    """Whether `models` holds only the usable candidates, as on the copy `for_run` returns."""

    def __init__(
        self,
        *models: Model | KnownModelName | str,
        credentials: Mapping[str, str | Sequence[str]] | None = None,
        fallback_on: FallbackOn = (ModelAPIError, ContentFilterError, OutputTokenLimitExceeded),
        sticky: bool = False,
    ):
        """Initialize the capability.

        Args:
            models: The candidates, in order of preference. A model ID is usable when its provider's credentials
                are set in the environment. A `Model` instance is always usable: it was given its credentials when
                it was built. Defaults to `default_models`.
            credentials: The environment variables that hold the credentials of a provider not in
                `provider_credentials`, or that replace a listed provider's, keyed by the provider prefix of a
                model ID, like `{'ollama': 'OLLAMA_BASE_URL'}`. Any of a provider's variables being set makes its
                candidates usable.
            fallback_on: Conditions that trigger fallback to the next usable model, as for
                [`ModelFallback`][pydantic_ai.capabilities.ModelFallback].
            sticky: Whether a conversation that fell back keeps using the candidate that answered, as for
                [`ModelFallback`][pydantic_ai.capabilities.ModelFallback].
        """
        super().__init__(*(models or self.default_models), fallback_on=fallback_on, sticky=sticky)
        self.credentials = {
            provider: (env_vars,) if isinstance(env_vars, str) else tuple(env_vars)
            for provider, env_vars in (credentials or {}).items()
        }
        self._checked = False
        unknown = [model for model in self.models if isinstance(model, str) and not self._env_vars(model)]
        if unknown:
            raise UserError(
                f'`AvailableModels` has no environment variables to check for {", ".join(f"`{m}`" for m in unknown)}. '
                "Pass the ones that hold the provider's credentials as `credentials`, "
                "keyed by the model ID's provider prefix, like `credentials={'my-provider': 'MY_PROVIDER_API_KEY'}`."
            )

    def get_model(self) -> AgentModel[AgentDepsT] | None:
        if not self._supplies_model or self._checked:
            return super().get_model()
        # The run's first model is picked before `for_run`, so the environment is read here too.
        return self._usable_models()[0]

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        """Return a copy for the run whose models are the candidates usable now."""
        usable = self._usable()
        if not usable:
            # The run has a model of its own, as `get_model` would otherwise have raised, and nothing to fall back to:
            # it runs as it would without this capability, with its model's errors raised as they are.
            return CombinedCapability([])
        return await super(AvailableModels, replace_no_init(self, models=usable, _checked=True)).for_run(ctx)

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Record the run's usable candidates on the agent run span."""
        span = get_current_span()
        if span.is_recording():
            span.set_attribute(
                _SPAN_ATTRIBUTE, [model if isinstance(model, str) else model.model_id for model in self.models]
            )

    def _env_vars(self, model_id: str) -> tuple[str, ...]:
        provider, _ = parse_model_id(model_id)
        if provider is None:
            return ()
        if provider.startswith('gateway/'):
            provider = 'gateway'
        return self.credentials.get(provider) or self.provider_credentials.get(provider, ())

    def _is_usable(self, model: Model | str) -> bool:
        if isinstance(model, Model):
            return True
        for env_var in self._env_vars(model):
            value = os.environ.get(env_var)
            if value is not None:
                return bool(value)
        return False

    def _usable(self) -> list[Model | KnownModelName | str]:
        return [model for model in self.models if self._is_usable(model)]

    def _usable_models(self) -> list[Model | KnownModelName | str]:
        usable = self._usable()
        if not usable:
            checked = ', '.join(
                f'`{model}` ({" or ".join(f"`{env_var}`" for env_var in self._env_vars(model))})'
                for model in self.models
                if isinstance(model, str)
            )
            raise UserError(
                f'No model has credentials available: checked {checked}. '
                'Set one of these environment variables, or give the agent a model.'
            )
        return usable

    @classmethod
    def from_spec(
        cls,
        models: KnownModelName | str | Sequence[KnownModelName | str] | None = None,
        *,
        credentials: Mapping[str, str | Sequence[str]] | None = None,
        fallback_on: _SpecFallbackError | Sequence[_SpecFallbackError] = (
            'ModelAPIError',
            'ContentFilterError',
            'OutputTokenLimitExceeded',
        ),
        sticky: bool = False,
    ) -> AvailableModels[Any]:
        """Build from an agent spec, which names the candidates and the exceptions to fall back on.

        YAML form:

            capabilities:
              - AvailableModels
              - AvailableModels:
                  models: [anthropic:claude-sonnet-5-5, ollama:qwen3]
                  credentials: {ollama: OLLAMA_BASE_URL}
                  sticky: true
        """
        given_models = [] if models is None else spec_list(models, owner='AvailableModels', param='models')
        model_names = [model for model in given_models if isinstance(model, str)]
        if len(model_names) != len(given_models):
            invalid = [model for model in given_models if not isinstance(model, str)]
            raise UserError(f'`AvailableModels` in an agent spec takes model names, got {invalid!r}.')
        error_types = spec_exception_types(
            fallback_on, _SPEC_FALLBACK_ERRORS, owner='AvailableModels', param='fallback_on'
        )
        return cls(*model_names, credentials=credentials, fallback_on=error_types, sticky=sticky)
