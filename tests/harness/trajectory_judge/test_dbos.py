"""`TrajectoryJudge` under `DBOSDurability`: the evaluation is recorded, not re-asked."""

from __future__ import annotations

import uuid
from collections.abc import Generator
from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import UsageLimits
from tests.conftest import try_import

from ._durable_agent import judge_calls, judge_respond, respond, steering, trajectory_judge, work

with try_import() as imports_successful:
    from dbos import DBOS, DBOSConfig, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from tests.dbos_utils import launch_dbos

pytestmark = [
    pytest.mark.xdist_group(name='harness-dbos'),
    pytest.mark.skipif(not imports_successful(), reason='dbos not installed'),
]


@pytest.fixture
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    config: DBOSConfig = {
        'name': 'durable_trajectory_judge',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
    }
    instance = launch_dbos(config)
    try:
        yield instance
    finally:
        DBOS.destroy()


async def test_replay_reuses_the_recorded_evaluation(dbos: DBOS) -> None:
    agent = Agent(
        FunctionModel(respond),
        name='trajectory_judge_dbos',
        deps_type=type(None),
        tools=[work],
        capabilities=[trajectory_judge(FunctionModel(judge_respond)), DBOSDurability[None]()],
    )

    @DBOS.workflow(name='trajectory_judge_dbos')
    async def workflow() -> list[str]:
        return steering((await agent.run('Summarize notes.txt')).all_messages())

    judge_calls.clear()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        first = await workflow()
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert 'trajectory_judge_dbos__capability__judge.evaluate' in {step['function_name'] for step in steps}

    # Re-execute the workflow past its last recorded step, the way recovery does.
    handle = await DBOS.fork_workflow_async(workflow_id, len(steps) + 1)
    assert await handle.get_result(polling_interval_sec=0.01) == first
    assert len(first) == 1
    assert len(judge_calls) == 2, 'the replay asked the judge again'


async def test_evaluation_fits_a_tight_request_limit(dbos: DBOS) -> None:
    """Guard: the parent's two requests and one evaluation are three requests, which `request_limit=3` allows.

    Not a regression pin: the durable inline evaluation also passes without the claim marker, since its claim stands
    in for the parent's request and nothing else reserves it.
    """
    agent = Agent(
        FunctionModel(respond),
        name='trajectory_judge_dbos_limit',
        deps_type=type(None),
        tools=[work],
        capabilities=[trajectory_judge(FunctionModel(judge_respond)), DBOSDurability[None]()],
    )

    @DBOS.workflow(name='trajectory_judge_dbos_limit')
    async def workflow() -> int:
        return (await agent.run('Summarize notes.txt', usage_limits=UsageLimits(request_limit=3))).usage.requests

    judge_calls.clear()
    with SetWorkflowID(str(uuid.uuid4())):
        assert await workflow() == 3
    assert len(judge_calls) == 1
