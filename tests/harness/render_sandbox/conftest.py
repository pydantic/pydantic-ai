"""Shared deterministic fixtures, and the gate for the live tier."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from ...conftest import try_import

with try_import():
    from .workspace_helpers import WorkspaceHarness, make_workspace_harness


@pytest.fixture
async def workspace_harness(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AsyncIterator[WorkspaceHarness]:
    harness = make_workspace_harness(monkeypatch, tmp_path)
    yield harness
    await harness.aclose()


# Only the process-lifecycle conformance rules exercise supervisor semantics (detached children, cancellation,
# timeout, and sandbox destruction mid-command); `test_supervisor.py` covers `_command_runner.py` directly.
_SUPERVISED_CONFORMANCE_TESTS = frozenset(
    {
        'test_a_missing_program_exits_127',
        'test_background_child_does_not_hold_up_completed_command',
        'test_run_starts_in_cwd',
        'test_timeout_raises_workspace_timeout_error',
        'test_cancellation_stops_foreground_work',
        'test_a_backend_attached_by_ref_reaches_a_detached_process',
        'test_destroying_environment_during_command_raises_unavailable',
        'test_stdin_is_at_eof',
        'test_argv_items_are_literal',
        'test_undecodable_command_bytes_are_replaced',
    }
)


@pytest.fixture
async def isolated_workspace_harness(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> AsyncIterator[WorkspaceHarness]:
    harness = make_workspace_harness(monkeypatch, tmp_path, isolated_filesystems=True)
    harness.supervised = request.node.originalname in _SUPERVISED_CONFORMANCE_TESTS
    yield harness
    await harness.aclose()


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Gate the live tier, before any live fixture can start a sandbox.

    It runs only with `PYDANTIC_AI_HARNESS_RENDER_LIVE=1`, `RENDER_API_KEY` and `RENDER_WORKSPACE_ID`.
    Otherwise it skips, unless `RENDER_REQUIRE_LIVE=1`, where missing credentials fail instead: a live
    job that tested nothing must not pass as a silent skip.
    """
    if item.get_closest_marker('render_live') is None:
        return
    if (
        os.getenv('PYDANTIC_AI_HARNESS_RENDER_LIVE') == '1'
        and os.getenv('RENDER_API_KEY')
        and os.getenv('RENDER_WORKSPACE_ID')
    ):  # pragma: no cover - live job
        return
    reason = 'requires PYDANTIC_AI_HARNESS_RENDER_LIVE=1, RENDER_API_KEY and RENDER_WORKSPACE_ID'
    if os.getenv('RENDER_REQUIRE_LIVE') == '1':  # pragma: no cover - live job
        pytest.fail(f'RENDER_REQUIRE_LIVE=1 but the live tier cannot run: it {reason}.')
    pytest.skip(reason)
