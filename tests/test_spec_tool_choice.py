"""A `tool_choice` written in a spec as a mapping is read as the `ToolOrOutput` it stands for."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from pydantic_ai import Agent, ModelMessage, ModelResponse, RunContext, TextPart
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models.anthropic import AnthropicModelSettings
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings, ToolOrOutput

from .conftest import try_import

with try_import() as yaml_imports_successful:
    import yaml  # pyright: ignore[reportUnusedImport]  # noqa: F401

_MAPPING = {'function_tools': ['lookup']}
_READ = ToolOrOutput(function_tools=['lookup'])

_seen: list[object] = []


def _reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _seen.append((info.model_settings or {}).get('tool_choice'))
    return ModelResponse(parts=[TextPart('done')])


def _lookup() -> str:
    raise AssertionError('not called')  # pragma: no cover


def _agent() -> Agent[None, str]:
    return Agent(FunctionModel(_reply), tools=[_lookup])


def _from_spec(spec: dict[str, Any]) -> None:
    Agent.from_spec(spec, model=FunctionModel(_reply)).run_sync('go')


def _from_agent_spec(spec: dict[str, Any]) -> None:
    Agent.from_spec(AgentSpec.model_validate(spec), model=FunctionModel(_reply)).run_sync('go')


def _run(spec: dict[str, Any]) -> None:
    _agent().run_sync('go', spec=spec)


def _override(spec: dict[str, Any]) -> None:
    agent = _agent()
    with agent.override(spec=spec):
        agent.run_sync('go')


@pytest.mark.parametrize('load', [_from_spec, _from_agent_spec, _run, _override])
def test_spec_tool_choice_reaches_model_as_tool_or_output(load: Callable[[dict[str, Any]], None]):
    """Not a VCR test: what is under test is how a spec is loaded, which no provider sees."""
    _seen.clear()
    settings = {'tool_choice': dict(_MAPPING)}

    load({'model_settings': settings})

    assert _seen == [_READ]
    assert settings == {'tool_choice': _MAPPING}, 'the caller keeps their own dict'


@pytest.mark.skipif(not yaml_imports_successful(), reason='pyyaml not installed')
@pytest.mark.parametrize('suffix', ['yaml', 'json'])
def test_spec_file_round_trips_tool_choice(tmp_path: Path, suffix: str):
    """Not a VCR test: what is under test is how a spec is loaded, which no provider sees."""
    path = tmp_path / f'agent.{suffix}'
    AgentSpec(model_settings={'tool_choice': _READ}).to_file(path, schema_path=None)
    _seen.clear()

    Agent.from_file(path, model=FunctionModel(_reply), tools=[_lookup]).run_sync('go')

    assert _seen == [_READ]


@dataclass
class _Judge(AbstractCapability[None]):
    model_settings: ModelSettings | None = None


@dataclass
class _ProviderJudge(AbstractCapability[None]):
    settings: AnthropicModelSettings | None = None


@dataclass
class _FromSpecJudge(_Judge):
    @classmethod
    def from_spec(cls, model_settings: ModelSettings | Callable[[RunContext[None]], ModelSettings]) -> _FromSpecJudge:
        assert not callable(model_settings)
        return cls(model_settings)


@dataclass
class _Unrelated(AbstractCapability[None]):
    model_settings: dict[str, Any] | None = None


def _load_capability(
    capability_type: type[AbstractCapability[None]], arguments: dict[str, Any]
) -> AbstractCapability[None]:
    agent = Agent.from_spec(
        {'capabilities': [{capability_type.__name__: arguments}]},
        model=FunctionModel(_reply),
        custom_capability_types=[capability_type],
    )
    (loaded,) = [c for c in agent.root_capability.capabilities if isinstance(c, capability_type)]
    return loaded


@pytest.mark.parametrize(
    ('capability_type', 'parameter'),
    [(_Judge, 'model_settings'), (_ProviderJudge, 'settings'), (_FromSpecJudge, 'model_settings')],
)
def test_capability_settings_argument_is_read(capability_type: type[AbstractCapability[None]], parameter: str):
    """Not a VCR test: what is under test is how a spec is loaded, which no provider sees."""
    settings = {'tool_choice': dict(_MAPPING)}

    loaded = _load_capability(capability_type, {parameter: settings})

    assert getattr(loaded, parameter) == {'tool_choice': _READ}
    assert settings == {'tool_choice': _MAPPING}


def test_capability_argument_of_another_type_is_passed_as_given():
    """A parameter's name alone doesn't make it model settings.

    Not a VCR test: what is under test is how a spec is loaded, which no provider sees.
    """
    loaded = _load_capability(_Unrelated, {'model_settings': {'tool_choice': dict(_MAPPING)}})

    assert isinstance(loaded, _Unrelated)
    assert loaded.model_settings == {'tool_choice': _MAPPING}


_BAD_MAPPINGS = [
    pytest.param({'function_tool': []}, 'unknown key `function_tool`', id='misspelled'),
    pytest.param({'function_tools': [], 'extra': 1}, 'unknown key `extra`', id='extra'),
    pytest.param({}, 'missing key `function_tools`', id='empty'),
    pytest.param({'function_tools': 'lookup'}, '`function_tools` is not a list of tool names', id='not-a-list'),
    pytest.param({'function_tools': [1]}, '`function_tools` is not a list of tool names', id='not-names'),
]


@pytest.mark.parametrize(('mapping', 'problem'), _BAD_MAPPINGS)
def test_bad_mapping_fails_when_the_spec_loads(mapping: dict[str, Any], problem: str):
    """Not a VCR test: what is under test is how a spec is loaded, which no provider sees."""
    with pytest.raises(ValueError) as error:
        AgentSpec.model_validate({'model_settings': {'tool_choice': mapping}})

    message = str(error.value)
    assert 'AgentSpec' in message and 'model_settings' in message
    assert problem in message
    assert "{'function_tools': ['tool_name']}" in message


def test_bad_capability_mapping_names_the_capability():
    """Not a VCR test: what is under test is how a spec is loaded, which no provider sees."""
    with pytest.raises(ValueError, match=r"capability '_Judge'.*unknown key `function_tool`"):
        _load_capability(_Judge, {'model_settings': {'tool_choice': {'function_tool': []}}})


@pytest.mark.parametrize('tool_choice', ['bogus', 3, ['lookup'], None])
def test_tool_choice_that_is_not_a_mapping_is_left_as_given(tool_choice: object):
    """Not a VCR test: what is under test is how a spec is loaded, which no provider sees."""
    spec = AgentSpec.model_validate({'model_settings': {'tool_choice': tool_choice}})

    assert spec.model_settings == {'tool_choice': tool_choice}
