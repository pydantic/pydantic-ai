"""A run compacted while a request enqueued for its first step trails the opening prompt, recorded on `main`.

`main` summarized the opening prompt there, in a step, before the model had read it. `test_active_turn_dbos.py` forks
the workflow in a database loaded from `MAIN_RECORDED_ACTIVE_TURN_SQL`, which replays its recorded steps on the current
code. Regenerate the dump only from a checkout of the code it should stand for, with
`python -m tests.harness.compaction.main_recorded_dbos_active_turn`, and say in the commit which commit it was recorded
at. This one was recorded on `main` at acfda1caa3.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

from dbos import DBOS, SetWorkflowID

from pydantic_ai import Agent
from pydantic_ai.durable_exec.dbos import DBOSDurability
from pydantic_ai.models.function import FunctionModel
from tests.harness.compaction._active_turn import answer, capabilities

MAIN_RECORDED_ACTIVE_TURN_SQL = Path(__file__).parent / 'histories' / 'main_recorded_active_turn.sql'
MAIN_RECORDED_ACTIVE_TURN_WORKFLOW_ID = 'main-recorded-active-turn'
MAIN_RECORDED_ACTIVE_TURN_APP = 'compaction_main_recorded_active_turn'


main_recorded_active_turn_agent = Agent(
    FunctionModel(answer),
    name='compaction_dbos_main_recorded_active_turn_agent',
    deps_type=type(None),
    capabilities=[*capabilities(), DBOSDurability[None]()],
)


@DBOS.workflow(name='compaction_main_recorded_active_turn')
async def main_recorded_active_turn_workflow() -> str:
    return (await main_recorded_active_turn_agent.run('OPENING')).output


async def _record(database: Path) -> None:  # pragma: no cover
    """Run the workflow to completion against a SQLite system database."""
    from tests.dbos_utils import launch_dbos

    launch_dbos(
        {'name': MAIN_RECORDED_ACTIVE_TURN_APP, 'system_database_url': f'sqlite:///{database}', 'executor_id': 'local'}
    )
    try:
        with SetWorkflowID(MAIN_RECORDED_ACTIVE_TURN_WORKFLOW_ID):
            print(await main_recorded_active_turn_workflow())
    finally:
        DBOS.destroy()


def main() -> None:  # pragma: no cover
    with TemporaryDirectory() as directory:
        database = Path(directory) / 'dbos.sqlite'
        asyncio.run(_record(database))
        MAIN_RECORDED_ACTIVE_TURN_SQL.parent.mkdir(exist_ok=True)
        # Text, so the recorded history can be reviewed. The schema's lines end in spaces the commit hooks reject.
        connection = sqlite3.connect(database)
        dump = '\n'.join(connection.iterdump())
        MAIN_RECORDED_ACTIVE_TURN_SQL.write_text(''.join(f'{line.rstrip()}\n' for line in dump.splitlines()))
        connection.close()


if __name__ == '__main__':  # pragma: no cover
    main()
