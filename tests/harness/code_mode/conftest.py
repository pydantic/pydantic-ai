"""Fixtures shared by the CodeMode test modules."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator

import pytest

from tests.harness.code_mode.grpc_relay import MontyRelay, serve_monty_relay


@pytest.fixture(autouse=True)
def _reset_duration_ignored_warnings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Let each test see the once-per-process `max_duration_seconds` warning."""
    monkeypatch.setattr('pydantic_ai_harness.code_mode._toolset.warned_duration_ignored', set[str]())
    yield


@pytest.fixture
async def monty_relay() -> AsyncIterator[MontyRelay]:
    """Serve remote Monty workers on an ephemeral loopback port."""
    async with serve_monty_relay() as relay:
        yield relay
