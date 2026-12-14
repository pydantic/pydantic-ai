"""A safety control deferred on its own does nothing until the model loads it, so it warns when built (#17805).

Unit tests, not VCR: the warning comes from construction, which makes no model request for a cassette to record.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import pytest

from pydantic_ai.capabilities import AbstractCapability, CombinedCapability
from pydantic_ai.capabilities.abstract import DeferLoading
from pydantic_ai_harness import RequireVerification, ToolCallJudge, TrajectoryJudge
from pydantic_ai_harness.guardrails import ToolGuardrail
from pydantic_ai_harness.permissions import Permissions

CONTROLS: dict[str, Callable[[DeferLoading], AbstractCapability[None]]] = {
    'Permissions': lambda d: Permissions('read-only', id='c', defer_loading=d),
    'Permissions.from_spec': lambda d: Permissions.from_spec('read-only', id='c', defer_loading=d),
    'ToolCallJudge': lambda d: ToolCallJudge(model='test', question='Safe?', id='c', defer_loading=d),
    'ToolCallJudge.from_spec': lambda d: ToolCallJudge.from_spec(
        model='test', question='Safe?', id='c', defer_loading=d
    ),
    'ToolGuardrail': lambda d: ToolGuardrail(lambda call: True, id='c', defer_loading=d),
    'TrajectoryJudge': lambda d: TrajectoryJudge(model='test', id='c', defer_loading=d),
    'RequireVerification': lambda d: RequireVerification(id='c', defer_loading=d),
}


@pytest.mark.parametrize('name', CONTROLS)
def test_deferred_control_warns(name: str):
    owner = name.split('.')[0]
    with pytest.warns(UserWarning, match=rf'`{owner}\(defer_loading=True\)` does nothing until the model loads it'):
        CONTROLS[name](True)


@pytest.mark.parametrize('name', CONTROLS)
def test_control_deferred_behind_approval_warns(name: str):
    owner = name.split('.')[0]
    with pytest.warns(
        UserWarning, match=rf"`{owner}\(defer_loading='require_approval'\)` does nothing until the model loads it"
    ):
        CONTROLS[name]('require_approval')


@pytest.mark.parametrize('name', CONTROLS)
def test_always_on_or_bundled_control_is_silent(name: str):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        CombinedCapability([CONTROLS[name](False)], id='workflow', defer_loading=True)
