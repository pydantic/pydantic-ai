"""A `tool_choice` written in a spec as a mapping is read as the `ToolOrOutput` it stands for."""

from __future__ import annotations

import json
from collections.abc import Callable
from enum import Enum
from pathlib import Path

import pytest

from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ToolOrOutput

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


def _from_spec(spec: dict[str, object] | AgentSpec) -> None:
    Agent.from_spec(spec, model=FunctionModel(_reply)).run_sync('go')


def _from_agent_spec(spec: dict[str, object]) -> None:
    Agent.from_spec(AgentSpec.model_validate(spec), model=FunctionModel(_reply)).run_sync('go')


def _run(spec: dict[str, object] | AgentSpec) -> None:
    _agent().run_sync('go', spec=spec)


def _override(spec: dict[str, object] | AgentSpec) -> None:
    agent = _agent()
    with agent.override(spec=spec):
        agent.run_sync('go')


@pytest.mark.parametrize('load', [_from_spec, _from_agent_spec, _run, _override])
def test_spec_tool_choice_reaches_model_as_tool_or_output(load: Callable[[dict[str, object]], None]):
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


@pytest.mark.parametrize('load', [_from_spec, _run, _override])
def test_spec_edited_after_loading_is_read(load: Callable[[AgentSpec], None]):
    """Not a VCR test: what is under test is how a spec is loaded, which no provider sees."""
    _seen.clear()
    spec = AgentSpec(model_settings={})
    spec.model_settings = {'tool_choice': dict(_MAPPING)}

    load(spec)

    assert _seen == [_READ]


class _ToolName(str, Enum):  # noqa: UP042 - must stay `(str, Enum)`: a `StrEnum` passes on main, hiding the rename
    LOOKUP = 'lookup'


@pytest.mark.parametrize('load', [_from_spec, _run, _override])
def test_spec_tool_name_keeps_its_value(load: Callable[[dict[str, object]], None]):
    """A `(str, Enum)` tool name in a spec built in memory reaches the model as it was given.

    Not a VCR test: what is under test is how a spec is loaded, which no provider sees.
    """
    _seen.clear()

    load({'model_settings': {'tool_choice': {'function_tools': [_ToolName.LOOKUP]}}})

    assert _seen == [ToolOrOutput(function_tools=[_ToolName.LOOKUP])]


def test_parsed_spec_settings_stay_json_serializable():
    """A spec keeps what was written in it, also after an agent is built from it.

    Not a VCR test: what is under test is how a spec is loaded, which no provider sees.
    """
    spec = AgentSpec.model_validate({'model_settings': {'tool_choice': dict(_MAPPING)}})

    Agent.from_spec(spec, model=FunctionModel(_reply))

    assert json.dumps(spec.model_settings) == '{"tool_choice": {"function_tools": ["lookup"]}}'


def test_spec_value_a_keyword_overrides_is_never_judged():
    """Not a VCR test: what is under test is how a spec is loaded, which no provider sees."""
    _seen.clear()
    agent = Agent.from_spec(
        {'model_settings': {'tool_choice': {}}}, model=FunctionModel(_reply), model_settings={'tool_choice': 'auto'}
    )

    agent.run_sync('go')

    assert _seen == ['auto']


@pytest.mark.parametrize(
    'tool_choice',
    [
        {'function_tool': []},
        {'function_tools': [], 'extra': 1},
        {},
        {'function_tools': 'lookup'},
        {'function_tools': [1]},
        'bogus',
        3,
        None,
    ],
)
def test_tool_choice_that_is_not_the_exact_form_is_left_as_given(tool_choice: object):
    """Not a VCR test: what is under test is how a spec is loaded, which no provider sees."""
    _seen.clear()

    _run({'model_settings': {'tool_choice': tool_choice}})

    assert _seen == [tool_choice]
