"""`ExaAgent` no longer takes `timeout_ms`, the deprecated form of `timeout` in milliseconds."""

from __future__ import annotations

import pytest

from pydantic_ai_harness.exa import ExaAgent


def test_a_positional_argument_in_the_timeout_ms_slot_raises() -> None:
    with pytest.raises(TypeError, match='positional argument for `timeout_ms`, which it no longer takes'):
        ExaAgent[None](None, 'inline', None, None, 1000, 3_600_000, 'guide')  # pyright: ignore[reportCallIssue]
