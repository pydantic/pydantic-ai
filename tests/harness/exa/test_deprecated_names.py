"""`ExaAgent(timeout_ms=...)`, in milliseconds, is a deprecated form of `timeout`, in seconds."""

from __future__ import annotations

import pytest

from pydantic_ai_harness import HarnessDeprecationWarning
from pydantic_ai_harness.exa import ExaAgent


def test_timeout_ms_is_a_deprecated_form_of_timeout() -> None:
    for milliseconds in (60_000, 3_600_000):
        with pytest.warns(
            HarnessDeprecationWarning, match=r'`ExaAgent\(timeout=\.\.\.\)`, which takes seconds, not milliseconds'
        ):
            assert ExaAgent[None](timeout_ms=milliseconds).timeout == milliseconds / 1000
    with pytest.raises(TypeError, match='Pass `timeout` only'):
        ExaAgent[None](timeout_ms=60_000, timeout=6)


def test_spec_timeout_ms_is_a_deprecated_form_of_timeout() -> None:
    with pytest.warns(HarnessDeprecationWarning, match=r'`ExaAgent\(timeout=\.\.\.\)`'):
        assert ExaAgent[None].from_spec(timeout_ms=120_000).timeout == 120


def test_old_positional_arguments_keep_their_slots() -> None:
    with pytest.warns(HarnessDeprecationWarning) as caught:
        agent = ExaAgent[None](None, 'inline', None, None, 1000, 3_600_000, 'guide')  # pyright: ignore[reportCallIssue]
    assert (agent.timeout, agent.guidance) == (3600, 'guide')
    assert any('timeout_ms' in str(w.message) for w in caught)
