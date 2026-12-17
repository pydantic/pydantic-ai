"""Tests for `SubAgents` and `SubAgent` arguments renamed during the #12986 interface review."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness import HarnessDeprecationWarning
from pydantic_ai_harness.sub_agents import SubAgent, SubAgents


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
