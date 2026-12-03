"""The `AvailableModels` capability.

Offline tests: model IDs with made-up provider prefixes are resolved to `FunctionModel`s by `ResolveModelId`, so a
run never builds a real provider, and the environment is set and cleared with `monkeypatch`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pydantic_ai import Agent, AgentRunResult, ModelMessage, ModelResponse, TextPart
from pydantic_ai.capabilities import CAPABILITY_TYPES, AvailableModels, Instrumentation, ModelFallback, ResolveModelId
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


@pytest.fixture(autouse=True)
def no_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear every environment variable the capability checks, so only what a test sets counts."""
    test_env_vars = ('ALPHA_API_KEY', 'BETA_API_KEY', 'BETA_TOKEN', 'FAILING_API_KEY', 'MY_ANTHROPIC_KEY')
    for names in (*AvailableModels.provider_credentials.values(), test_env_vars):
        for name in names:
            monkeypatch.delenv(name, raising=False)


def answered_by(result: AgentRunResult[Any]) -> list[str | None]:
    """The models the run's last request attempted, in order, ending with the one that answered."""
    response = result.response
    return [attempt.model_name for attempt in response.failed_attempts or []] + [response.model_name]


async def test_first_usable_candidate_serves_the_run(monkeypatch: pytest.MonkeyPatch):
    agent = Agent(
        capabilities=[AvailableModels('alpha:model', 'beta:model', credentials=_CREDENTIALS), resolve_models()]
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
        capabilities=[AvailableModels('alpha:model', 'beta:model', credentials=_CREDENTIALS), resolve_models()]
    )
    assert answered_by(await agent.run('x')) == ['beta']


async def test_falls_back_to_the_next_usable_candidate(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('FAILING_API_KEY', 'secret')
    monkeypatch.setenv('BETA_API_KEY', 'secret')
    agent = Agent(
        capabilities=[
            AvailableModels('failing:model', 'alpha:model', 'beta:model', credentials=_CREDENTIALS),
            resolve_models(),
        ]
    )
    # `alpha` has no key, so it's never attempted.
    assert answered_by(await agent.run('x')) == ['failing', 'beta']


async def test_nothing_usable_lists_what_was_checked():
    agent = Agent(capabilities=[AvailableModels()])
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
    capability = AvailableModels('alpha:model', 'beta:model', credentials=_CREDENTIALS)
    agent = Agent('failing:model', capabilities=[capability, resolve_models()])
    assert answered_by(await agent.run('x')) == ['failing', 'alpha']

    # An agent model that answers is the only one attempted.
    agent = Agent(FunctionModel(_answer, model_name='own'), capabilities=[capability])
    assert answered_by(await agent.run('x')) == ['own']


async def test_agent_model_without_credentials_runs_without_fallbacks():
    agent = Agent(FunctionModel(_answer, model_name='own'), capabilities=[AvailableModels()])
    assert answered_by(await agent.run('x')) == ['own']

    # With no usable candidate to fall back to, the agent's model's error is the run's, as without the capability.
    agent = Agent(_MODELS['failing:model'], capabilities=[AvailableModels('alpha:model', credentials=_CREDENTIALS)])
    with pytest.raises(ModelAPIError, match='boom'):
        await agent.run('x')


async def test_explicit_run_model_without_credentials():
    agent = Agent(capabilities=[AvailableModels()])
    assert answered_by(await agent.run('x', model=FunctionModel(_answer, model_name='run'))) == ['run']
    with agent.override(model=TestModel(custom_output_text='overridden')):
        assert (await agent.run('x')).output == 'overridden'


async def test_explicit_run_model_falls_back_to_usable_candidates(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('BETA_API_KEY', 'secret')
    agent = Agent(
        capabilities=[AvailableModels('alpha:model', 'beta:model', credentials=_CREDENTIALS), resolve_models()]
    )
    assert answered_by(await agent.run('x', model='failing:model')) == ['failing', 'beta']


async def test_model_instance_is_always_usable():
    agent = Agent(
        capabilities=[
            AvailableModels('alpha:model', FunctionModel(_answer, model_name='instance'), credentials=_CREDENTIALS)
        ]
    )
    assert answered_by(await agent.run('x')) == ['instance']


async def test_sticky_stays_on_the_usable_candidate_that_answered(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('FAILING_API_KEY', 'secret')
    monkeypatch.setenv('ALPHA_API_KEY', 'secret')
    agent = Agent(
        capabilities=[
            AvailableModels('failing:model', 'alpha:model', credentials=_CREDENTIALS, sticky=True),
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
            AvailableModels(
                'failing:model', 'alpha:model', credentials=_CREDENTIALS, fallback_on=(ModelRateLimitError,)
            ),
            resolve_models(),
        ]
    )
    with pytest.raises(ModelAPIError, match='boom'):
        await agent.run('x')


async def test_gateway_model_ids_use_the_gateway_credentials(monkeypatch: pytest.MonkeyPatch):
    gateway = FunctionModel(_answer, model_name='gateway')
    agent = Agent(
        capabilities=[
            AvailableModels('gateway/anthropic:claude-sonnet-5-5', 'anthropic:claude-sonnet-5-5'),
            ResolveModelId(lambda ctx, model_id: gateway if model_id.startswith('gateway/') else None),
        ]
    )
    monkeypatch.setenv('PAIG_API_KEY', 'secret')
    assert answered_by(await agent.run('x')) == ['gateway']


async def test_first_set_variable_decides(monkeypatch: pytest.MonkeyPatch):
    # The Gateway provider uses `PYDANTIC_AI_GATEWAY_API_KEY` whenever it's set, even when empty, and only then
    # falls back to `PAIG_API_KEY`, so an empty primary variable makes its candidates unusable.
    anthropic = FunctionModel(_answer, model_name='anthropic')
    agent = Agent(
        capabilities=[
            AvailableModels('gateway/anthropic:claude-sonnet-5-5', 'anthropic:claude-sonnet-5-5'),
            ResolveModelId(lambda ctx, model_id: anthropic),
        ]
    )
    monkeypatch.setenv('PYDANTIC_AI_GATEWAY_API_KEY', '')
    monkeypatch.setenv('PAIG_API_KEY', 'secret')
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'secret')
    assert answered_by(await agent.run('x')) == ['anthropic']


@pytest.mark.parametrize('provider', sorted(AvailableModels.provider_credentials))
def test_provider_credentials_match_what_each_provider_reads(provider: str, monkeypatch: pytest.MonkeyPatch):
    """Without its variables a provider can't be built, and with only the first one set, it can."""
    from pydantic_ai.providers import infer_provider

    provider_id = 'gateway/anthropic' if provider == 'gateway' else provider
    for env_vars in AvailableModels.provider_credentials.values():
        for env_var in env_vars:
            monkeypatch.delenv(env_var, raising=False)
    try:
        with pytest.raises(UserError):
            infer_provider(provider_id)
    except ImportError:  # pragma: no cover
        pytest.skip(f'the `{provider}` provider needs an optional dependency')
    if provider == 'gateway':
        # A key that doesn't encode a region also needs a base URL.
        monkeypatch.setenv('PYDANTIC_AI_GATEWAY_BASE_URL', 'https://gateway.example.com')
    monkeypatch.setenv(AvailableModels.provider_credentials[provider][0], 'dummy')
    infer_provider(provider_id)


async def test_credentials_replace_a_listed_provider(monkeypatch: pytest.MonkeyPatch):
    anthropic = FunctionModel(_answer, model_name='anthropic')
    agent = Agent(
        capabilities=[
            AvailableModels('anthropic:claude-sonnet-5-5', credentials={'anthropic': 'MY_ANTHROPIC_KEY'}),
            ResolveModelId(lambda ctx, model_id: anthropic),
        ]
    )
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'secret')
    with pytest.raises(UserError, match=r'`anthropic:claude-sonnet-5-5` \(`MY_ANTHROPIC_KEY`\)'):
        await agent.run('x')
    monkeypatch.setenv('MY_ANTHROPIC_KEY', 'secret')
    assert answered_by(await agent.run('x')) == ['anthropic']


@pytest.mark.parametrize('model', ['unlisted:model', 'no-provider-prefix'])
def test_model_id_without_known_credentials_is_rejected(model: str):
    with pytest.raises(UserError) as exc_info:
        AvailableModels(model)
    assert str(exc_info.value) == (
        f'`AvailableModels` has no environment variables to check for `{model}`. '
        "Pass the ones that hold the provider's credentials as `credentials`, keyed by the model ID's provider "
        "prefix, like `credentials={'my-provider': 'MY_PROVIDER_API_KEY'}`."
    )


def test_default_models():
    capability = AvailableModels()
    assert capability.models == list(AvailableModels.default_models)
    assert AvailableModels.default_models == snapshot(
        (
            'gateway/anthropic:claude-sonnet-5-5',
            'anthropic:claude-sonnet-5-5',
            'openai:gpt-6.1-sol',
            'google:gemini-4-hydrogen',
            'xai:grok-4.7',
        )
    )
    known: set[KnownModelName | str] = set(known_model_names())
    assert all(model in known for model in AvailableModels.default_models)
    assert isinstance(capability, ModelFallback)


def test_default_models_follow_the_medium_aliases():
    """Each default candidate is its provider's `medium` docs alias, so repointing an alias flags the table too."""
    aliases = json.loads((Path(__file__).parents[1] / 'docs' / 'model_aliases' / 'aliases.json').read_text())
    gateway, *direct = AvailableModels.default_models
    assert direct == [aliases[f'{provider}:medium'] for provider in ('anthropic', 'openai', 'google', 'xai')]
    assert gateway == f'gateway/{aliases["anthropic:medium"]}'


def test_agent_with_a_model_gets_no_model_from_the_capability(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('ALPHA_API_KEY', 'secret')
    capability = AvailableModels('alpha:model', credentials=_CREDENTIALS)
    assert capability.for_agent(Agent(TestModel())).get_model() is None
    assert capability.for_agent(Agent()).get_model() == 'alpha:model'


@pytest.mark.parametrize(
    'spec',
    [
        pytest.param('AvailableModels', id='name'),
        pytest.param({'AvailableModels': ['alpha:model', 'beta:model']}, id='list'),
        pytest.param({'AvailableModels': 'beta:model'}, id='single'),
        pytest.param(
            {
                'AvailableModels': {
                    'models': ['alpha:model', 'beta:model'],
                    'credentials': {'alpha': 'ALPHA_API_KEY', 'beta': ['BETA_API_KEY']},
                    'fallback_on': ['ModelAPIError'],
                    'sticky': True,
                }
            },
            id='mapping',
        ),
    ],
)
async def test_spec(spec: str | dict[str, Any], monkeypatch: pytest.MonkeyPatch):
    custom_credentials = {'alpha': ('ALPHA_API_KEY',), 'beta': ('BETA_API_KEY',)}
    monkeypatch.setattr(
        AvailableModels, 'provider_credentials', {**AvailableModels.provider_credentials, **custom_credentials}
    )
    monkeypatch.setattr(AvailableModels, 'default_models', ('beta:model',))
    monkeypatch.setenv('BETA_API_KEY', 'secret')
    agent = Agent.from_spec({'capabilities': [spec]}, capabilities=[resolve_models()])
    assert answered_by(await agent.run('x')) == ['beta']
    assert CAPABILITY_TYPES['AvailableModels'] is AvailableModels


def test_spec_rejects_model_instances():
    with pytest.raises(UserError, match=r'`AvailableModels` in an agent spec takes model names, got \[1\]'):
        AvailableModels.from_spec(['openai:gpt-6.1-sol', 1])  # pyright: ignore[reportArgumentType]


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_usable_candidates_are_recorded_on_the_run_span(capfire: CaptureLogfire, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('ALPHA_API_KEY', 'secret')
    monkeypatch.setenv('BETA_API_KEY', 'secret')
    agent = Agent(
        capabilities=[
            AvailableModels(
                'failing:model', 'alpha:model', FunctionModel(_answer, model_name='instance'), credentials=_CREDENTIALS
            ),
            resolve_models(),
            Instrumentation(settings=InstrumentationSettings()),
        ],
    )
    await agent.run('x')
    run_spans = [span for span in capfire.exporter.exported_spans_as_dict() if span['name'] == 'invoke_agent agent']
    assert [span['attributes']['pydantic_ai.available_models'] for span in run_spans] == [
        ('alpha:model', 'function:instance')
    ]
