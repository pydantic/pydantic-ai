"""The `ModelFromCredentials` capability.

Offline tests: model IDs with made-up provider prefixes are resolved to `FunctionModel`s by `ResolveModelId`, so a
run never builds a real provider, and the environment is set and cleared with `monkeypatch`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from pydantic_ai import Agent, AgentRunResult, ModelMessage, ModelResponse, TextPart
from pydantic_ai.capabilities import (
    CAPABILITY_TYPES,
    Instrumentation,
    ModelFallback,
    ModelFromCredentials,
    ResolveModelId,
    SelectModel,
)
from pydantic_ai.exceptions import ModelAPIError, ModelRateLimitError, UserError
from pydantic_ai.models import KnownModelName, known_model_names
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel

from ._inline_snapshot import snapshot
from .conftest import try_import

with try_import() as logfire_imports_successful:
    from logfire.testing import CaptureLogfire


def _answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('ok')])


def _fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ModelAPIError(model_name='failing', message='boom')


def _rate_limited(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ModelRateLimitError(model_name='limited', message='slow down')


_MODELS = {
    'alpha:model': FunctionModel(_answer, model_name='alpha'),
    'beta:model': FunctionModel(_answer, model_name='beta'),
    'failing:model': FunctionModel(_fail, model_name='failing'),
    'limited:model': FunctionModel(_rate_limited, model_name='limited'),
}

_CREDENTIALS = {'alpha': 'ALPHA_API_KEY', 'beta': ('BETA_API_KEY', 'BETA_TOKEN'), 'failing': 'FAILING_API_KEY'}


def resolve_models() -> ResolveModelId[Any]:
    """Resolves the made-up model IDs to `FunctionModel`s, which stand in for providers."""
    return ResolveModelId(lambda ctx, model_id: _MODELS.get(model_id))


_DECLARED_ENV_VARS: dict[str, tuple[str, ...]] = {
    'anthropic': ('ANTHROPIC_API_KEY',),
    'openai': ('OPENAI_API_KEY',),
    'google': ('GOOGLE_API_KEY', 'GEMINI_API_KEY'),
    'xai': ('XAI_API_KEY',),
}
"""What the default candidates' providers declare, standing in for them when their packages aren't installed."""


class _DeclaredProvider:
    credential_env_vars: tuple[str, ...] = ()

    @classmethod
    def credential_from_env(cls) -> str | None:
        return next((value for name in cls.credential_env_vars if (value := os.environ.get(name))), None)


def _declared_provider_class(provider: str) -> type[_DeclaredProvider]:
    if provider not in _DECLARED_ENV_VARS:
        raise ValueError(f'Unknown provider: {provider}')
    return type(provider, (_DeclaredProvider,), {'credential_env_vars': _DECLARED_ENV_VARS[provider]})


@pytest.fixture(autouse=True)
def no_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear every environment variable the tests' candidates check, so only what a test sets counts."""
    monkeypatch.setattr(
        'pydantic_ai.capabilities.model_from_credentials.infer_provider_class', _declared_provider_class
    )
    gateway_env_vars = (
        'PYDANTIC_AI_GATEWAY_API_KEY',
        'PAIG_API_KEY',
        'LOGFIRE_API_KEY',
        'LOGFIRE_BASE_URL',
        'PYDANTIC_AI_GATEWAY_BASE_URL',
        'PAIG_BASE_URL',
    )
    test_env_vars = (
        'ALPHA_API_KEY',
        'BETA_API_KEY',
        'BETA_TOKEN',
        'FAILING_API_KEY',
        'LIMITED_API_KEY',
        'MY_ANTHROPIC_KEY',
    )
    for names in (*_DECLARED_ENV_VARS.values(), gateway_env_vars, test_env_vars):
        for name in names:
            monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize('provider', sorted(_DECLARED_ENV_VARS))
def test_declared_env_vars_are_the_providers(provider: str):
    from pydantic_ai.providers import infer_provider_class

    try:
        provider_class = infer_provider_class(provider)
    except ImportError:  # pragma: lax no cover
        pytest.skip(f'the `{provider}` provider needs an optional dependency')
    assert provider_class.credential_env_vars == _DECLARED_ENV_VARS[provider]


def answered_by(result: AgentRunResult[Any]) -> list[str | None]:
    """The models the run's last request attempted, in order, ending with the one that answered."""
    response = result.response
    return [attempt.model_name for attempt in response.failed_attempts or []] + [response.model_name]


async def test_first_usable_candidate_serves_the_run(monkeypatch: pytest.MonkeyPatch):
    agent = Agent(
        capabilities=[ModelFromCredentials('alpha:model', 'beta:model', credentials=_CREDENTIALS), resolve_models()]
    )
    monkeypatch.setenv('BETA_TOKEN', 'secret')
    result = await agent.run('x')
    assert answered_by(result) == ['beta']
    assert result.response.model_id == 'beta:model'

    # A key set after the agent was built, and after a run, counts at the next run.
    monkeypatch.setenv('ALPHA_API_KEY', 'secret')
    result = await agent.run('x')
    assert answered_by(result) == ['alpha']


async def test_empty_variable_is_not_a_credential(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('ALPHA_API_KEY', '')
    monkeypatch.setenv('BETA_API_KEY', 'secret')
    agent = Agent(
        capabilities=[ModelFromCredentials('alpha:model', 'beta:model', credentials=_CREDENTIALS), resolve_models()]
    )
    assert answered_by(await agent.run('x')) == ['beta']


async def test_falls_back_to_the_next_usable_candidate(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('FAILING_API_KEY', 'secret')
    monkeypatch.setenv('BETA_API_KEY', 'secret')
    agent = Agent(
        capabilities=[
            ModelFromCredentials('failing:model', 'alpha:model', 'beta:model', credentials=_CREDENTIALS),
            resolve_models(),
        ]
    )
    # `alpha` has no key, so it's never attempted.
    assert answered_by(await agent.run('x')) == ['failing', 'beta']


async def test_nothing_usable_lists_what_was_checked():
    agent = Agent(capabilities=[ModelFromCredentials()])
    with pytest.raises(UserError) as exc_info:
        await agent.run('x')
    assert str(exc_info.value) == snapshot(
        'No model has credentials available: checked `gateway/anthropic:claude-sonnet-5-5` '
        '(`PYDANTIC_AI_GATEWAY_API_KEY` or `PAIG_API_KEY`), `anthropic:claude-sonnet-5-5` (`ANTHROPIC_API_KEY`), '
        '`openai:gpt-6.1-sol` (`OPENAI_API_KEY`), `google:gemini-4-hydrogen` (`GOOGLE_API_KEY` or `GEMINI_API_KEY`), '
        '`xai:grok-4.7` (`XAI_API_KEY`). Set one of these environment variables, or give the agent a model.'
    )


async def test_agent_model_is_attempted_first(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('ALPHA_API_KEY', 'secret')
    monkeypatch.setenv('BETA_API_KEY', 'secret')
    capability = ModelFromCredentials('alpha:model', 'beta:model', credentials=_CREDENTIALS)
    agent = Agent('failing:model', capabilities=[capability, resolve_models()])
    assert answered_by(await agent.run('x')) == ['failing', 'alpha']

    # An agent model that answers is the only one attempted.
    agent = Agent(FunctionModel(_answer, model_name='own'), capabilities=[capability])
    assert answered_by(await agent.run('x')) == ['own']


async def test_agent_model_without_credentials_runs_without_fallbacks():
    agent = Agent(FunctionModel(_answer, model_name='own'), capabilities=[ModelFromCredentials()])
    assert answered_by(await agent.run('x')) == ['own']

    # With no usable candidate to fall back to, the agent's model's error is the run's, as without the capability.
    agent = Agent(
        _MODELS['failing:model'], capabilities=[ModelFromCredentials('alpha:model', credentials=_CREDENTIALS)]
    )
    with pytest.raises(ModelAPIError, match='boom'):
        await agent.run('x')


async def test_explicit_run_model_without_credentials():
    agent = Agent(capabilities=[ModelFromCredentials()])
    assert answered_by(await agent.run('x', model=FunctionModel(_answer, model_name='run'))) == ['run']
    with agent.override(model=TestModel(custom_output_text='overridden')):
        assert (await agent.run('x')).output == 'overridden'
        async with agent:
            assert (await agent.run('x')).output == 'overridden'
    # Entering the agent, as to start its MCP servers, doesn't need a model when the run is given one.
    async with agent:
        assert answered_by(await agent.run('x', model=FunctionModel(_answer, model_name='run'))) == ['run']
        with pytest.raises(UserError, match='No model has credentials available'):
            await agent.run('x')


async def test_real_providers_decide(monkeypatch: pytest.MonkeyPatch):
    """Without the stand-in providers, each candidate is checked with its real provider's reader."""
    from pydantic_ai.providers import infer_provider_class

    try:
        infer_provider_class('anthropic')
    except ImportError:  # pragma: lax no cover
        pytest.skip('the `anthropic` provider needs an optional dependency')
    monkeypatch.setattr('pydantic_ai.capabilities.model_from_credentials.infer_provider_class', infer_provider_class)
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'secret')
    agent = Agent(
        capabilities=[
            ModelFromCredentials(
                'gateway/anthropic:claude-sonnet-5-5', 'openai:gpt-6.1-sol', 'anthropic:claude-sonnet-5-5'
            ),
            ResolveModelId(lambda ctx, model_id: FunctionModel(_answer, model_name=model_id.split(':')[0])),
        ]
    )
    assert answered_by(await agent.run('x')) == ['anthropic']


async def test_another_capability_model_outranks_it_without_credentials():
    selected = FunctionModel(_answer, model_name='selected')
    agent = Agent(capabilities=[SelectModel(lambda ctx: selected), ModelFromCredentials()])
    assert answered_by(await agent.run('x')) == ['selected']


async def test_explicit_run_model_falls_back_to_usable_candidates(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('BETA_API_KEY', 'secret')
    agent = Agent(
        capabilities=[ModelFromCredentials('alpha:model', 'beta:model', credentials=_CREDENTIALS), resolve_models()]
    )
    assert answered_by(await agent.run('x', model='failing:model')) == ['failing', 'beta']


async def test_model_instance_is_always_usable():
    agent = Agent(
        capabilities=[
            ModelFromCredentials('alpha:model', FunctionModel(_answer, model_name='instance'), credentials=_CREDENTIALS)
        ]
    )
    assert answered_by(await agent.run('x')) == ['instance']


async def test_sticky_stays_on_the_usable_candidate_that_answered(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('FAILING_API_KEY', 'secret')
    monkeypatch.setenv('ALPHA_API_KEY', 'secret')
    agent = Agent(
        capabilities=[
            ModelFromCredentials('failing:model', 'alpha:model', credentials=_CREDENTIALS, sticky=True),
            resolve_models(),
        ]
    )
    result = await agent.run('x')
    assert answered_by(result) == ['failing', 'alpha']
    result = await agent.run('y', message_history=result.all_messages())
    assert answered_by(result) == ['alpha']


async def test_fallback_on_is_passed_to_the_chain(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('FAILING_API_KEY', 'secret')
    monkeypatch.setenv('ALPHA_API_KEY', 'secret')
    agent = Agent(
        capabilities=[
            ModelFromCredentials(
                'failing:model', 'alpha:model', credentials=_CREDENTIALS, fallback_on=(ModelRateLimitError,)
            ),
            resolve_models(),
        ]
    )
    with pytest.raises(ModelAPIError, match='boom'):
        await agent.run('x')

    monkeypatch.setenv('LIMITED_API_KEY', 'secret')
    agent = Agent(
        capabilities=[
            ModelFromCredentials(
                'limited:model',
                'alpha:model',
                credentials={**_CREDENTIALS, 'limited': 'LIMITED_API_KEY'},
                fallback_on=(ModelRateLimitError,),
            ),
            resolve_models(),
        ]
    )
    assert answered_by(await agent.run('x')) == ['limited', 'alpha']


async def test_gateway_model_ids_use_the_gateway_credentials(monkeypatch: pytest.MonkeyPatch):
    gateway = FunctionModel(_answer, model_name='gateway')
    agent = Agent(
        capabilities=[
            ModelFromCredentials('gateway/anthropic:claude-sonnet-5-5', 'anthropic:claude-sonnet-5-5'),
            ResolveModelId(lambda ctx, model_id: gateway if model_id.startswith('gateway/') else None),
        ]
    )
    monkeypatch.setenv('PAIG_API_KEY', 'secret')
    assert answered_by(await agent.run('x')) == ['gateway']


@pytest.mark.parametrize(
    ('variables', 'usable'),
    [
        pytest.param({'LOGFIRE_API_KEY': 'pylf_v1_us_secret'}, True, id='logfire-key-own-region'),
        pytest.param(
            {'LOGFIRE_API_KEY': 'pylf_v1_us_secret', 'PYDANTIC_AI_GATEWAY_BASE_URL': 'https://proxy.example.com'},
            False,
            id='custom-base-url',
        ),
        pytest.param(
            {'LOGFIRE_API_KEY': 'pylf_v1_us_secret', 'LOGFIRE_BASE_URL': 'https://logfire.example.com'},
            False,
            id='self-hosted-logfire',
        ),
        pytest.param({'LOGFIRE_API_KEY': 'logfire-key'}, False, id='key-without-region'),
    ],
)
async def test_gateway_logfire_key_counts_on_gateway_terms(
    monkeypatch: pytest.MonkeyPatch, variables: dict[str, str], usable: bool
):
    # Detection reads the Gateway key as `gateway_provider()` does: `LOGFIRE_API_KEY` counts only when it would
    # be used as a Gateway key (its own region, no custom base URL, no self-hosted Logfire).
    gateway = FunctionModel(_answer, model_name='gateway')
    anthropic = FunctionModel(_answer, model_name='anthropic')
    agent = Agent(
        capabilities=[
            ModelFromCredentials('gateway/anthropic:claude-sonnet-5-5', 'anthropic:claude-sonnet-5-5'),
            ResolveModelId(lambda ctx, model_id: gateway if model_id.startswith('gateway/') else anthropic),
        ]
    )
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'secret')
    assert answered_by(await agent.run('x')) == (['gateway'] if usable else ['anthropic'])


async def test_first_set_variable_decides(monkeypatch: pytest.MonkeyPatch):
    # The Gateway provider uses `PYDANTIC_AI_GATEWAY_API_KEY` whenever it's set, even when empty, and only then
    # falls back to `PAIG_API_KEY`, so an empty primary variable makes its candidates unusable.
    gateway = FunctionModel(_answer, model_name='gateway')
    anthropic = FunctionModel(_answer, model_name='anthropic')
    agent = Agent(
        capabilities=[
            ModelFromCredentials('gateway/anthropic:claude-sonnet-5-5', 'anthropic:claude-sonnet-5-5'),
            ResolveModelId(lambda ctx, model_id: gateway if model_id.startswith('gateway/') else anthropic),
        ]
    )
    monkeypatch.setenv('PYDANTIC_AI_GATEWAY_API_KEY', '')
    monkeypatch.setenv('PAIG_API_KEY', 'secret')
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'secret')
    assert answered_by(await agent.run('x')) == ['anthropic']


async def test_empty_gateway_variable_skips_logfire_key_in_detection(monkeypatch: pytest.MonkeyPatch):
    # The same empty primary variable decides in detection: the regional `LOGFIRE_API_KEY` does not count either.
    gateway = FunctionModel(_answer, model_name='gateway')
    anthropic = FunctionModel(_answer, model_name='anthropic')
    agent = Agent(
        capabilities=[
            ModelFromCredentials('gateway/anthropic:claude-sonnet-5-5', 'anthropic:claude-sonnet-5-5'),
            ResolveModelId(lambda ctx, model_id: gateway if model_id.startswith('gateway/') else anthropic),
        ]
    )
    monkeypatch.setenv('PYDANTIC_AI_GATEWAY_API_KEY', '')
    monkeypatch.setenv('LOGFIRE_API_KEY', 'pylf_v1_us_secret')
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'secret')
    assert answered_by(await agent.run('x')) == ['anthropic']


async def test_either_google_variable_is_a_credential(monkeypatch: pytest.MonkeyPatch):
    google = FunctionModel(_answer, model_name='google')
    agent = Agent(
        capabilities=[
            ModelFromCredentials('google:gemini-4-hydrogen'),
            ResolveModelId(lambda ctx, model_id: google),
        ]
    )
    monkeypatch.setenv('GOOGLE_API_KEY', '')
    monkeypatch.setenv('GEMINI_API_KEY', 'secret')
    assert answered_by(await agent.run('x')) == ['google']


def test_credential_from_env(monkeypatch: pytest.MonkeyPatch):
    from pydantic_ai.providers import Provider

    class TwoVariables(Provider[None]):
        credential_env_vars = ('FIRST_API_KEY', 'SECOND_API_KEY')

    monkeypatch.delenv('FIRST_API_KEY', raising=False)
    monkeypatch.delenv('SECOND_API_KEY', raising=False)
    assert TwoVariables.credential_from_env() is None
    monkeypatch.setenv('FIRST_API_KEY', '')
    monkeypatch.setenv('SECOND_API_KEY', 'second')
    assert TwoVariables.credential_from_env() == 'second'
    monkeypatch.setenv('FIRST_API_KEY', 'first')
    assert TwoVariables.credential_from_env() == 'first'


async def test_uninstalled_provider_is_unusable(monkeypatch: pytest.MonkeyPatch):
    def not_installed(provider: str):
        raise ImportError(provider)

    monkeypatch.setattr('pydantic_ai.capabilities.model_from_credentials.infer_provider_class', not_installed)
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'secret')
    monkeypatch.setenv('PAIG_API_KEY', 'secret')
    with pytest.raises(UserError) as exc_info:
        await Agent(
            capabilities=[ModelFromCredentials('gateway/anthropic:claude-sonnet-5-5', 'anthropic:claude-sonnet-5-5')]
        ).run('x')
    assert str(exc_info.value) == snapshot(
        "No model has credentials available: checked `gateway/anthropic:claude-sonnet-5-5` (its provider's package "
        "isn't installed), `anthropic:claude-sonnet-5-5` (its provider's package isn't installed). Set one of these "
        'environment variables, or give the agent a model.'
    )


async def test_credentials_do_not_make_an_uninstalled_provider_usable(monkeypatch: pytest.MonkeyPatch):
    def not_installed(provider: str):
        raise ImportError(provider)

    monkeypatch.setattr('pydantic_ai.capabilities.model_from_credentials.infer_provider_class', not_installed)
    monkeypatch.setenv('OLLAMA_BASE_URL', 'http://localhost:11434')
    capability = ModelFromCredentials(
        'ollama:qwen3', FunctionModel(_answer, model_name='instance'), credentials={'ollama': 'OLLAMA_BASE_URL'}
    )
    assert answered_by(await Agent(capabilities=[capability]).run('x')) == ['instance']


def test_credentials_cannot_name_a_declaring_provider():
    with pytest.raises(UserError) as exc_info:
        ModelFromCredentials(
            'anthropic:claude-sonnet-5-5',
            'gateway/anthropic:claude-sonnet-5-5',
            credentials={'anthropic': 'MY_ANTHROPIC_KEY', 'gateway': 'MY_GATEWAY_KEY'},
        )
    assert str(exc_info.value) == snapshot(
        '`ModelFromCredentials` checks `anthropic:claude-sonnet-5-5`, `gateway/anthropic:claude-sonnet-5-5` with the '
        'variables its provider reads its key from, so `credentials` can only name providers that declare none.'
    )


@pytest.mark.parametrize('model', ['unlisted:model', 'no-provider-prefix'])
def test_model_id_without_known_credentials_is_rejected(model: str):
    with pytest.raises(UserError) as exc_info:
        ModelFromCredentials(model)
    assert str(exc_info.value) == (
        f'`ModelFromCredentials` has no environment variables to check for `{model}`. '
        "Pass the ones that hold the provider's credentials as `credentials`, keyed by the model ID's provider "
        "prefix, like `credentials={'my-provider': 'MY_PROVIDER_API_KEY'}`."
    )


def test_default_models():
    capability = ModelFromCredentials()
    assert capability.models == list(ModelFromCredentials.default_models)
    assert ModelFromCredentials.default_models == snapshot(
        (
            'gateway/anthropic:claude-sonnet-5-5',
            'anthropic:claude-sonnet-5-5',
            'openai:gpt-6.1-sol',
            'google:gemini-4-hydrogen',
            'xai:grok-4.7',
        )
    )
    known: set[KnownModelName | str] = set(known_model_names())
    assert all(model in known for model in ModelFromCredentials.default_models)
    assert isinstance(capability, ModelFallback)


def test_default_models_follow_the_medium_aliases():
    """Each default candidate is its provider's `medium` docs alias, so repointing an alias flags the table too."""
    aliases = json.loads((Path(__file__).parents[1] / 'docs' / 'model_aliases' / 'aliases.json').read_text())
    gateway, *direct = ModelFromCredentials.default_models
    assert direct == [aliases[f'{provider}:medium'] for provider in ('anthropic', 'openai', 'google', 'xai')]
    assert gateway == f'gateway/{aliases["anthropic:medium"]}'


def test_agent_with_a_model_gets_no_model_from_the_capability(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('ALPHA_API_KEY', 'secret')
    capability = ModelFromCredentials('alpha:model', credentials=_CREDENTIALS)
    assert capability.for_agent(Agent(TestModel())).get_model() is None
    assert capability.for_agent(Agent()).get_model() == 'alpha:model'


@pytest.mark.parametrize(
    'spec, answered, env_var',
    [
        pytest.param('ModelFromCredentials', 'anthropic', 'ANTHROPIC_API_KEY', id='name'),
        pytest.param(
            {'ModelFromCredentials': ['anthropic:claude-sonnet-5-5', 'openai:gpt-6.1-sol']},
            'openai',
            'OPENAI_API_KEY',
            id='list',
        ),
        pytest.param({'ModelFromCredentials': 'openai:gpt-6.1-sol'}, 'openai', 'OPENAI_API_KEY', id='single'),
        pytest.param(
            {
                'ModelFromCredentials': {
                    'models': ['openai:gpt-6.1-sol', 'ollama:qwen3'],
                    'credentials': {'ollama': ['OLLAMA_BASE_URL']},
                    'fallback_on': ['ModelRateLimitError'],
                    'sticky': True,
                    'passes': 2,
                }
            },
            'ollama',
            'OLLAMA_BASE_URL',
            id='mapping',
        ),
    ],
)
async def test_spec(spec: str | dict[str, Any], answered: str, env_var: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ModelFromCredentials, 'default_models', ('anthropic:claude-sonnet-5-5',))
    monkeypatch.setenv(env_var, 'secret')
    by_provider = {
        'anthropic': FunctionModel(_answer, model_name='anthropic'),
        'openai': FunctionModel(_answer, model_name='openai'),
        'ollama': FunctionModel(_answer, model_name='ollama'),
    }
    resolve = ResolveModelId(lambda ctx, model_id: by_provider[model_id.split(':')[0]])
    agent = Agent.from_spec({'capabilities': [spec]}, capabilities=[resolve])
    assert answered_by(await agent.run('x'))[-1] == answered
    assert CAPABILITY_TYPES['ModelFromCredentials'] is ModelFromCredentials


def test_spec_arguments():
    capability = ModelFromCredentials.from_spec(
        ['ollama:qwen3'],
        credentials={'ollama': 'OLLAMA_BASE_URL'},
        fallback_on='ModelRateLimitError',
        sticky=True,
        passes=2,
        initial_delay=0.5,
        max_delay=5.0,
    )
    assert capability.models == ['ollama:qwen3']
    assert capability.credentials == {'ollama': ('OLLAMA_BASE_URL',)}
    assert (capability.sticky, capability.passes, capability.initial_delay, capability.max_delay) == (
        True,
        2,
        0.5,
        5.0,
    )


def test_spec_rejects_model_instances():
    with pytest.raises(UserError, match=r'`ModelFromCredentials` in an agent spec takes model names, got \[1\]'):
        ModelFromCredentials.from_spec(['openai:gpt-6.1-sol', 1])  # pyright: ignore[reportArgumentType]


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_usable_candidates_are_recorded_on_the_run_span(capfire: CaptureLogfire, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('ALPHA_API_KEY', 'secret')
    monkeypatch.setenv('BETA_API_KEY', 'secret')
    agent = Agent(
        capabilities=[
            ModelFromCredentials(
                'failing:model', 'alpha:model', FunctionModel(_answer, model_name='instance'), credentials=_CREDENTIALS
            ),
            resolve_models(),
            Instrumentation(settings=InstrumentationSettings()),
        ],
    )
    await agent.run('x')
    run_spans = [span for span in capfire.exporter.exported_spans_as_dict() if span['name'] == 'usable models']
    assert [span['attributes']['pydantic_ai.usable_models.models'] for span in run_spans] == [
        ('alpha:model', 'function:instance')
    ]
