# pyright: reportUnknownLambdaType=false, reportUnknownArgumentType=false
"""`max_retries` is a capability's tool retry budget, and a timeout is `timeout`, in seconds; the old names warn."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness import HarnessDeprecationWarning
from pydantic_ai_harness.exa import ExaAgent
from pydantic_ai_harness.shell import Shell, ShellToolset
from pydantic_ai_harness.sub_agents import SubAgent, SubAgents

_AGENT = Agent(TestModel(), name='helper')


@pytest.mark.parametrize(
    ('build', 'owner', 'old', 'new', 'value', 'expected', 'other'),
    [
        (lambda **kw: SubAgents(agents=[], **kw), 'SubAgents', 'tool_retries', 'max_retries', None, None, 5),
        (lambda **kw: SubAgent(_AGENT, **kw), 'SubAgent', 'timeout_seconds', 'timeout', 5, 5, 6),
        (lambda **kw: ExaAgent[None](**kw), 'ExaAgent', 'timeout_ms', 'timeout', 60_000, 60.0, 6),
    ],
)
def test_an_old_name_warns_and_sets_the_new_one(
    build: Callable[..., Any], owner: str, old: str, new: str, value: Any, expected: Any, other: Any
) -> None:
    with pytest.warns(
        HarnessDeprecationWarning, match=rf'`{owner}\({old}=\.\.\.\)` has been renamed to `{owner}\({new}=\.\.\.\)`'
    ):
        capability = build(**{old: value})
    assert getattr(capability, new) == expected
    with pytest.raises(TypeError, match=f'Pass `{new}` only: `{old}` is its deprecated'):
        build(**{old: value, new: other})


def test_run_command_schema_says_timeout_and_still_takes_timeout_seconds() -> None:
    toolset = Shell[None]().get_toolset()
    assert isinstance(toolset, ShellToolset)
    run_command = toolset.tools['run_command']
    assert set(run_command.function_schema.json_schema['properties']) == {'command', 'timeout'}
    args = run_command.function_schema.validator.validate_python({'command': 'ls', 'timeout_seconds': 1})
    assert args['timeout_seconds'] == 1
