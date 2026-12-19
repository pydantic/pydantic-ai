from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, NoReturn

from pydantic_ai._fallback import SPEC_FALLBACK_ERRORS, FallbackOn, SpecFallbackError, spec_exception_types, spec_list
from pydantic_ai._utils import replace_no_init
from pydantic_ai.exceptions import (
    ContentFilterError,
    ModelAPIError,
    ModelEmptyResponseError,
    OutputTokenLimitExceeded,
    UserError,
)
from pydantic_ai.models import KnownModelName, Model, ModelSelectionContext, parse_model_id
from pydantic_ai.providers import infer_provider_class
from pydantic_ai.tools import AgentDepsT, RunContext

from .abstract import AbstractCapability, AgentModel
from .combined import CombinedCapability
from .model_fallback import ModelFallback

__all__ = ('ModelFromCredentials',)

if TYPE_CHECKING:
    from pydantic_ai.durable_exec import DurabilityEngineSpec

_USABLE_MODELS_ATTRIBUTE = 'pydantic_ai.usable_models.models'


def _unusable() -> None:
    return None


def _credential_key(provider: str) -> str:
    return 'gateway' if provider.startswith('gateway/') else provider


def _provider_credentials(provider: str) -> tuple[tuple[str, ...] | None, Callable[[], object]]:
    """The variables a provider reads its key from and its reader; `None` variables if its package isn't installed."""
    try:
        provider_class = infer_provider_class(provider)
    except ValueError:
        provider_class = None
    except ImportError:
        return None, _unusable
    if provider.startswith('gateway/'):
        from pydantic_ai.providers import gateway

        return gateway.API_KEY_ENV_VARS, gateway.api_key_from_env
    if provider_class is None:
        return (), _unusable
    return provider_class.credential_env_vars, provider_class.credential_from_env


@dataclass(init=False)
class ModelFromCredentials(ModelFallback[AgentDepsT]):
    """Use the models whose provider credentials are set in the environment when a run starts.

    Each candidate is a model ID, in order of preference. A candidate is usable when one of the environment
    variables its provider reads its API key from, its
    [`credential_env_vars`][pydantic_ai.providers.Provider.credential_env_vars], is set. That's checked when each run starts, not when the
    capability is built, so a key set after the agent was built counts. Nothing is sent to the provider to check it.

    The usable candidates then work as [`ModelFallback`][pydantic_ai.capabilities.ModelFallback]'s models: when
    the agent has no model of its own, the first usable one serves the run, and the others are fallen back to
    when it fails. When the agent has a model, it's attempted first and the usable candidates follow it.

    ```python {run_agent="agent"}
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import ModelFromCredentials

    # The default candidates: one model per major provider, the Pydantic AI Gateway first.
    agent = Agent(capabilities=[ModelFromCredentials()])
    ```

    Or your own candidates, in your order:

    ```python {run_agent="agent"}
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import ModelFromCredentials

    agent = Agent(capabilities=[ModelFromCredentials('anthropic:claude-sonnet-5-5', 'openai:gpt-6.1-sol')])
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

    credentials: dict[str, tuple[str, ...]]
    """The environment variables that hold the credentials of the providers given, by model ID provider prefix."""

    telemetry_namespace: ClassVar[str | None] = 'usable_models'

    _checked: bool = field(repr=False)
    """Whether `models` holds only the usable candidates, as on the copy `for_run` returns."""

    def __init__(
        self,
        *models: Model | KnownModelName | str,
        credentials: Mapping[str, str | Sequence[str]] | None = None,
        fallback_on: FallbackOn = (
            ModelAPIError,
            ModelEmptyResponseError,
            ContentFilterError,
            OutputTokenLimitExceeded,
        ),
        sticky: bool = False,
        passes: int = 1,
        initial_delay: float = 1.0,
        max_delay: float = 30.0,
    ):
        """Initialize the capability.

        Args:
            models: The candidates, in order of preference. A model ID is usable when its provider's credentials
                are set in the environment. A `Model` instance is always usable: it was given its credentials when
                it was built. Defaults to `default_models`.
            credentials: The environment variables that say a provider that declares none in
                [`Provider.credential_env_vars`][pydantic_ai.providers.Provider.credential_env_vars] is set up,
                keyed by the provider prefix of a model ID, like `{'ollama': 'OLLAMA_BASE_URL'}`. Any of them being
                set makes its candidates usable.
            fallback_on: Conditions that trigger fallback to the next usable model, as for
                [`ModelFallback`][pydantic_ai.capabilities.ModelFallback].
            sticky: Whether a conversation that fell back keeps using the candidate that answered, as for
                [`ModelFallback`][pydantic_ai.capabilities.ModelFallback].
            passes: How many times to go through the whole chain, as for
                [`ModelFallback`][pydantic_ai.capabilities.ModelFallback].
            initial_delay: The first wait between passes, in seconds.
            max_delay: The longest wait between passes, in seconds.
        """
        super().__init__(
            *(models or self.default_models),
            fallback_on=fallback_on,
            sticky=sticky,
            passes=passes,
            initial_delay=initial_delay,
            max_delay=max_delay,
        )
        self.credentials = {
            provider: (env_vars,) if isinstance(env_vars, str) else tuple(env_vars)
            for provider, env_vars in (credentials or {}).items()
        }
        self._checked = False
        if declared := [
            model
            for model in self.models
            if isinstance(model, str)
            and (provider := parse_model_id(model)[0]) is not None
            and _credential_key(provider) in self.credentials
            and _provider_credentials(provider)[0]
        ]:
            raise UserError(
                f'`ModelFromCredentials` checks {", ".join(f"`{m}`" for m in declared)} with the variables its '
                'provider reads its key from, so `credentials` can only name providers that declare none.'
            )
        unknown = [model for model in self.models if isinstance(model, str) and self._credentials(model)[0] == ()]
        if unknown:
            raise UserError(
                f'`ModelFromCredentials` has no environment variables to check for {", ".join(f"`{m}`" for m in unknown)}. '
                "Pass the ones that hold the provider's credentials as `credentials`, "
                "keyed by the model ID's provider prefix, like `credentials={'my-provider': 'MY_PROVIDER_API_KEY'}`."
            )

    def get_model(self) -> AgentModel[AgentDepsT] | None:
        if not self._supplies_model or self._checked:
            return super().get_model()
        # The run's first model is picked before `for_run`, so the environment is read here too. With nothing usable,
        # a selector raises only if the run picks it, so a model from the run or another capability still serves.
        usable = self._usable()
        return usable[0] if usable else self._no_usable_model

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        """Return a copy for the run whose models are the candidates usable now."""
        usable = self._usable()
        if not usable:
            # The run has a model of its own (from the agent, the run, an override or another capability), as
            # `_no_usable_model` would otherwise have raised before `for_run`, and nothing to fall back to: it runs as it
            # would without this capability, with its model's errors raised as they are.
            return CombinedCapability([])
        return await super(ModelFromCredentials, replace_no_init(self, models=usable, _checked=True)).for_run(ctx)

    def durable_unsupported_reason(self, spec: DurabilityEngineSpec) -> str | None:
        """Refuse every durable engine: the usable candidates are read from the environment in workflow code."""
        return f'which models are usable is read from the worker environment, which can differ on {spec.durable_unit_noun} replay'

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Record the run's usable candidates."""
        ctx.instrumentation.record_decision(
            'usable models',
            attributes={
                _USABLE_MODELS_ATTRIBUTE: [model if isinstance(model, str) else model.model_id for model in self.models]
            },
        )

    def _credentials(self, model_id: str) -> tuple[tuple[str, ...] | None, Callable[[], object]]:
        """The variables holding the credentials of the model ID's provider, and how the provider reads them."""
        provider, _ = parse_model_id(model_id)
        if provider is None:
            return (), _unusable
        declared = _provider_credentials(provider)
        if declared[0] is not None and (env_vars := self.credentials.get(_credential_key(provider))) is not None:
            return env_vars, lambda: any(os.environ.get(env_var) for env_var in env_vars)
        return declared

    def _is_usable(self, model: Model | str) -> bool:
        return isinstance(model, Model) or bool(self._credentials(model)[1]())

    def _usable(self) -> list[Model | KnownModelName | str]:
        return [model for model in self.models if self._is_usable(model)]

    def _no_usable_model(self, ctx: ModelSelectionContext[AgentDepsT]) -> NoReturn:
        """Stand in for the run's model when nothing is usable, raising when the run would use it."""
        checked = ', '.join(
            f'`{model}` ({self._describe_env_vars(self._credentials(model)[0])})'
            for model in self.models
            if isinstance(model, str)
        )
        raise UserError(
            f'No model has credentials available: checked {checked}. '
            'Set one of these environment variables, or give the agent a model.'
        )

    @staticmethod
    def _describe_env_vars(env_vars: tuple[str, ...] | None) -> str:
        if env_vars is None:
            return "its provider's package isn't installed"
        return ' or '.join(f'`{env_var}`' for env_var in env_vars)

    @classmethod
    def from_spec(
        cls,
        models: KnownModelName | str | Sequence[KnownModelName | str] | None = None,
        *,
        credentials: Mapping[str, str | Sequence[str]] | None = None,
        fallback_on: SpecFallbackError | Sequence[SpecFallbackError] = (
            'ModelAPIError',
            'ModelEmptyResponseError',
            'ContentFilterError',
            'OutputTokenLimitExceeded',
        ),
        sticky: bool = False,
        passes: int = 1,
        initial_delay: float = 1.0,
        max_delay: float = 30.0,
    ) -> ModelFromCredentials[Any]:
        """Build from an agent spec, which names the candidates and the exceptions to fall back on.

        YAML form:

            capabilities:
              - ModelFromCredentials
              - ModelFromCredentials:
                  models: [anthropic:claude-sonnet-5-5, ollama:qwen3]
                  credentials: {ollama: OLLAMA_BASE_URL}
                  sticky: true
        """
        given_models = () if models is None else spec_list(models, owner='ModelFromCredentials', param='models')
        model_names = [model for model in given_models if isinstance(model, str)]
        if len(model_names) != len(given_models):
            invalid = [model for model in given_models if not isinstance(model, str)]
            raise UserError(f'`ModelFromCredentials` in an agent spec takes model names, got {invalid!r}.')
        error_types = spec_exception_types(
            fallback_on, SPEC_FALLBACK_ERRORS, owner='ModelFromCredentials', param='fallback_on'
        )
        return cls(
            *model_names,
            credentials=credentials,
            fallback_on=error_types,
            sticky=sticky,
            passes=passes,
            initial_delay=initial_delay,
            max_delay=max_delay,
        )
