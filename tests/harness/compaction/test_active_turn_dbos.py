"""Keeping the active turn (#20268) under DBOS: a run recorded before replays, and a new run keeps the turn."""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from pathlib import Path

import pytest

try:
    from dbos import DBOS, SetWorkflowID

    from tests.dbos_utils import launch_dbos
    from tests.harness.compaction.main_recorded_dbos_active_turn import (
        MAIN_RECORDED_ACTIVE_TURN_APP,
        MAIN_RECORDED_ACTIVE_TURN_SQL,
        MAIN_RECORDED_ACTIVE_TURN_WORKFLOW_ID,
        main_recorded_active_turn_workflow,
    )
except ImportError:  # pragma: lax no cover
    pytest.skip('dbos not installed', allow_module_level=True)

pytestmark = [
    pytest.mark.xdist_group(name='harness-dbos'),
    pytest.mark.moves_cache_prefix(reason='compaction rewrites the history'),
]


@pytest.fixture(params=[False, True], ids=['patching off', 'patching on'])
def dbos(request: pytest.FixtureRequest, tmp_path: Path) -> Generator[DBOS, None, None]:
    database = tmp_path / 'dbos.sqlite'
    connection = sqlite3.connect(database)
    connection.executescript(MAIN_RECORDED_ACTIVE_TURN_SQL.read_text())
    connection.close()
    instance = launch_dbos(
        {
            'name': MAIN_RECORDED_ACTIVE_TURN_APP,
            'system_database_url': f'sqlite:///{database}',
            'enable_patching': request.param,
        }
    )
    try:
        yield instance
    finally:
        DBOS.destroy()


async def _steps(dbos: DBOS, workflow_id: str) -> list[str]:
    steps = await dbos.list_workflow_steps_async(workflow_id)
    return [step['function_name'].rsplit('.', 1)[-1] for step in steps if not step['function_name'].startswith('DBOS.')]


async def test_dbos_workflow_recorded_before_keeping_the_active_turn_replays(dbos: DBOS) -> None:
    """A fork past the last recorded step replays each step `main` recorded, the summary included."""
    recorded = await dbos.list_workflow_steps_async(MAIN_RECORDED_ACTIVE_TURN_WORKFLOW_ID)
    assert await _steps(dbos, MAIN_RECORDED_ACTIVE_TURN_WORKFLOW_ID) == ['summarize', 'request']

    fork = await dbos.fork_workflow_async(MAIN_RECORDED_ACTIVE_TURN_WORKFLOW_ID, recorded[-1]['function_id'] + 1)

    assert await fork.get_result() == 'done'
    assert await _steps(dbos, fork.workflow_id) == await _steps(dbos, MAIN_RECORDED_ACTIVE_TURN_WORKFLOW_ID)


async def test_a_new_dbos_workflow_keeps_the_active_turn(dbos: DBOS) -> None:
    with SetWorkflowID('new-run'):
        assert await main_recorded_active_turn_workflow() == 'done'

    assert [name for name in await _steps(dbos, 'new-run') if name.endswith('summarize')] == []
