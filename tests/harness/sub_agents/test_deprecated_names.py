"""Tests for the deprecated `pydantic_ai_harness.subagents` import shim and renamed arguments."""

from __future__ import annotations

import importlib
import re
import sys
import warnings

import pytest

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness import HarnessDeprecationWarning, sub_agents
from pydantic_ai_harness.sub_agents import SubAgent, SubAgents


def test_old_module_warns_and_reexports() -> None:
    sys.modules.pop('pydantic_ai_harness.subagents', None)
    message = '`pydantic_ai_harness.subagents` has been renamed to `pydantic_ai_harness.sub_agents`.'
    with pytest.warns(HarnessDeprecationWarning, match=re.escape(message)):
        shim = importlib.import_module('pydantic_ai_harness.subagents')

    assert set(shim.__all__) - set(sub_agents.__all__) == {'MINIMUM_EFFORT_FLOOR', 'clamp_effort'}
    assert all(getattr(shim, name) is getattr(sub_agents, name) for name in sub_agents.__all__)
    with pytest.raises(AttributeError, match='has no attribute'):
        getattr(shim, 'DoesNotExist')


def test_deprecated_names_stay_in_the_old_module() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', HarnessDeprecationWarning)
        shim = importlib.import_module('pydantic_ai_harness.subagents')

    with pytest.warns(
        HarnessDeprecationWarning, match='renamed to `pydantic_ai_harness.sub_agents.DelegationFinishedEvent`'
    ) as caught:
        getattr(shim, 'DelegationEndEvent')
    assert [warning.filename for warning in caught] == [__file__]
    assert not hasattr(sub_agents, 'DelegationEndEvent')


def test_tool_retries_is_a_deprecated_name_for_max_retries() -> None:
    for value in (None, 2, 5):
        with pytest.warns(
            HarnessDeprecationWarning,
            match=r'`SubAgents\(tool_retries=\.\.\.\)` has been renamed to `SubAgents\(max_retries=\.\.\.\)`',
        ):
            assert SubAgents(agents=[], tool_retries=value).max_retries == value
    with pytest.raises(TypeError, match='Pass `max_retries` only'):
        SubAgents(agents=[], tool_retries=2, max_retries=5)


def test_timeout_seconds_is_a_deprecated_name_for_timeout() -> None:
    with pytest.warns(
        HarnessDeprecationWarning,
        match=r'`SubAgent\(timeout_seconds=\.\.\.\)` has been renamed to `SubAgent\(timeout=\.\.\.\)`',
    ):
        assert SubAgent(Agent(TestModel()), timeout_seconds=5).timeout == 5
    with pytest.raises(TypeError, match='Pass `timeout` only'):
        SubAgent(Agent(TestModel()), timeout_seconds=5, timeout=6)
