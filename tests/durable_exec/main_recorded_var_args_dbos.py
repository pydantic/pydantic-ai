"""A DBOS system database of runs whose model left out `*args`, recorded with an earlier release's code.

`test_dbos_var_args_patch.py` loads it and re-executes its workflows with the current code. Regenerate it only from
a checkout of the code it should stand for, with `python -m tests.durable_exec.main_recorded_var_args_dbos` and that
checkout's `pydantic_ai_slim` and `pydantic_graph` on `PYTHONPATH`, and say in the commit which commit it was
recorded at.
"""

from __future__ import annotations

import asyncio
import sqlite3
import tempfile
from pathlib import Path

from dbos import DBOS, DBOSConfig, SetWorkflowID

import pydantic_ai
from pydantic_ai.durable_exec.dbos import DBOSDurability
from tests.dbos_utils import launch_dbos

from .var_args_scenarios import INVALID_LABEL, SCENARIOS, Outcome, outcome, scenario_agent

DUMP = Path(__file__).parent / 'histories' / 'main_recorded_var_args_dbos.sql'

DBOS_SCENARIOS = (*SCENARIOS, INVALID_LABEL)
agents = {
    scenario: scenario_agent(scenario, f'dbos_var_args_{scenario}', DBOSDurability()) for scenario in DBOS_SCENARIOS
}


@DBOS.workflow()
async def var_args_workflow(scenario: str) -> Outcome:
    return outcome(await agents[scenario].run('go'))


def workflow_id(scenario: str) -> str:
    return f'main-recorded-var-args-{scenario}'


def config(database: Path) -> DBOSConfig:
    return {
        'name': 'pydantic_dbos_var_args_tests',
        'system_database_url': f'sqlite:///{database}',
        'enable_otlp': False,
        'executor_id': 'var-args-recorder',
        'application_version': 'var-args',
    }


async def _record() -> None:  # pragma: no cover
    print(pydantic_ai.__file__)
    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / 'dbos.sqlite'
        launch_dbos(config(database))
        try:
            for scenario in DBOS_SCENARIOS:
                with SetWorkflowID(workflow_id(scenario)):
                    print(scenario, await var_args_workflow(scenario))
        finally:
            DBOS.destroy()
        connection = sqlite3.connect(database)
        DUMP.parent.mkdir(exist_ok=True)
        DUMP.write_text(''.join(f'{statement}\n' for statement in connection.iterdump()))
        connection.close()


if __name__ == '__main__':  # pragma: no cover
    asyncio.run(_record())
