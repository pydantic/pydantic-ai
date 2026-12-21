"""`DynamicWorkflow` under `DBOSDurability`: gathered sub-agents run concurrently, each in a workflow of its own."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Generator
from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai_harness.dynamic_workflow import DynamicWorkflow
from tests.conftest import try_import
from tests.harness.dynamic_workflow._concurrent_sub_agents import (
    EXPECTED,
    build_orchestrator,
    noop,
    orchestrator_model,
    summarize_model,
)

with try_import() as imports_successful:
    from dbos import DBOS, DBOSConfig, DBOSContextSetAuth, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSDurability

pytestmark = [
    pytest.mark.xdist_group(name='harness-dbos'),
    pytest.mark.skipif(not imports_successful(), reason='dbos not installed'),
]


class _ProcessCrash(BaseException):
    """Stands in for the process dying: DBOS leaves the workflow `PENDING` for recovery."""


@pytest.fixture
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    config: DBOSConfig = {
        'name': 'dynamic_workflow_dbos',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
    }
    instance = DBOS(config=config)
    DBOS.launch()
    try:
        yield instance
    finally:
        DBOS.destroy()


@pytest.fixture
def model_calls() -> list[str]:
    return []


@pytest.fixture
def tool_calls() -> list[str]:
    return []


@pytest.fixture
def workflow(dbos: DBOS, model_calls: list[str], tool_calls: list[str]) -> Callable[[], Awaitable[str]]:
    @DBOS.step(name='noop_step')
    def noop_step() -> str:
        tool_calls.append('noop')
        return 'ok'

    # Built outside the event loop: registering a DBOS workflow reads its source.
    # Alpha's model waits for beta's sub-agent to finish, so the calls must overlap.
    orchestrator = build_orchestrator(DBOSDurability, summarize_model(model_calls), tool=noop_step)
    attempts: list[str] = []

    @DBOS.workflow(name='dynamic_workflow_dbos')
    async def run() -> str:
        output = (await orchestrator.run('Summarize alpha and beta')).output
        attempts.append(output)
        if len(attempts) == 1:
            raise _ProcessCrash
        return output

    return run


async def test_concurrent_sub_agents_recover_their_own_steps(
    dbos: DBOS, workflow: Callable[[], Awaitable[str]], model_calls: list[str], tool_calls: list[str]
) -> None:
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await workflow()
    # Alpha, dispatched first, finished last.
    assert sorted(model_calls) == ['alpha 1', 'alpha 3', 'beta 1', 'beta 3']
    assert model_calls[-1] == 'alpha 3'
    # Each call ran in a workflow of its own, the orchestrator's unit workflow as the sub-agent registers none, recorded
    # at a step of the run's reserved in dispatch order
    # (https://github.com/pydantic/pydantic-ai/issues/14500).
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert [step['function_name'] for step in steps] == [
        'DBOS.patch-pydantic_ai:unit_usage',
        'orchestrator__model.request',
        'DBOS.patch-pydantic_ai:concurrent_units',
        'orchestrator__concurrent_unit',
        'orchestrator__concurrent_unit',
        'orchestrator__model.request',
    ]
    units = [w.workflow_id for w in await DBOS.list_workflows_async() if w.workflow_id != workflow_id]
    for unit in units:
        assert [step['function_name'] for step in await dbos.list_workflow_steps_async(unit)] == [
            'summarize__model.request',
            'noop_step',
            'summarize__model.request',
        ]

    # Resuming the pending workflow re-executes it the way recovery does: each call replays its recorded result.
    handle = await DBOS.resume_workflow_async(workflow_id)
    assert await handle.get_result(polling_interval_sec=0.01) == EXPECTED
    assert len(model_calls) == 4
    assert tool_calls == ['noop', 'noop']


CATCHING_SCRIPT = (
    "try:\n    result = await summarize(task='alpha')\nexcept RuntimeError as error:\n    result = str(error)\nresult"
)


@pytest.fixture
def admin_workflow(dbos: DBOS, model_calls: list[str], tool_calls: list[str]) -> Callable[[], Awaitable[str]]:
    # A class-level default is the role DBOS checks only when a step is called from workflow code.
    @DBOS.default_required_roles(['admin'])
    class AdminSteps:
        @staticmethod
        @DBOS.step(name='admin_noop_step')
        def noop_step() -> str:
            tool_calls.append('noop')
            return 'ok'

    orchestrator = build_orchestrator(
        DBOSDurability,
        summarize_model(model_calls, alpha_waits_for_beta=False),
        script=CATCHING_SCRIPT,
        tool=AdminSteps.noop_step,
    )

    @DBOS.workflow(name='dynamic_workflow_dbos_admin')
    async def run() -> str:
        return (await orchestrator.run('Summarize alpha')).output

    return run


async def test_sub_agent_step_tools_keep_their_role_checks(
    admin_workflow: Callable[[], Awaitable[str]], tool_calls: list[str]
) -> None:
    assert await admin_workflow() == "done: sub-agent 'summarize' raised DBOSNotAuthorizedError"
    assert tool_calls == []

    with DBOSContextSetAuth('alice', ['admin']):
        assert await admin_workflow() == 'done: summary of alpha'
    assert tool_calls == ['noop']


@pytest.fixture
def plain_sub_agents_workflow(dbos: DBOS, model_calls: list[str]) -> Callable[[], Awaitable[str]]:
    # Only the orchestrator is durable; alpha's model waits for beta, so the calls must overlap.
    orchestrator = build_orchestrator(DBOSDurability, summarize_model(model_calls), durable_sub_agents=False)

    @DBOS.workflow(name='dynamic_workflow_dbos_plain_sub_agents')
    async def run() -> str:
        return (await orchestrator.run('Summarize alpha and beta')).output

    return run


async def test_sub_agents_without_dbos_durability_run_concurrently_in_a_workflow(
    plain_sub_agents_workflow: Callable[[], Awaitable[str]], model_calls: list[str]
) -> None:
    assert await plain_sub_agents_workflow() == EXPECTED
    # Alpha, dispatched first, finished last.
    assert sorted(model_calls) == ['alpha 1', 'alpha 3', 'beta 1', 'beta 3']
    assert model_calls[-1] == 'alpha 3'


@pytest.fixture
def mixed_catalog_workflow(dbos: DBOS, model_calls: list[str]) -> Callable[[], Awaitable[str]]:
    # Alpha's model waits for beta's sub-agent to finish, so the calls must overlap.
    model = summarize_model(model_calls)
    durable = Agent(model, name='summarize', tools=[noop], capabilities=[DBOSDurability()])
    plain = Agent(model, name='plain', tools=[noop])
    orchestrator = Agent(
        orchestrator_model("import asyncio\nawait asyncio.gather(summarize(task='alpha'), plain(task='beta'))"),
        name='orchestrator',
        capabilities=[DynamicWorkflow(agents=[durable, plain]), DBOSDurability()],
    )

    @DBOS.workflow(name='dynamic_workflow_dbos_mixed_catalog')
    async def run() -> str:
        return (await orchestrator.run('Summarize alpha and beta')).output

    return run


async def test_a_dbos_sub_agent_runs_alongside_the_others(
    dbos: DBOS, mixed_catalog_workflow: Callable[[], Awaitable[str]], model_calls: list[str]
) -> None:
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await mixed_catalog_workflow() == EXPECTED
    # Alpha, dispatched first, finished last.
    assert model_calls[-1] == 'alpha 3'
    # The plain sub-agent runs in a unit of the orchestrator's too, where steps its tools record keep their numbers.
    units = [
        w.workflow_id for w in await DBOS.list_workflows_async() if w.workflow_id.startswith(f'{workflow_id}-unit-')
    ]
    assert len(units) == 2


@pytest.fixture
def two_delegates_workflow(dbos: DBOS, model_calls: list[str]) -> Callable[[], Awaitable[str]]:
    model = summarize_model(model_calls)
    summarize = Agent(model, name='summarize', tools=[noop], capabilities=[DBOSDurability()])
    digest = Agent(model, name='digest', tools=[noop], capabilities=[DBOSDurability()])
    orchestrator = Agent(
        orchestrator_model("import asyncio\nawait asyncio.gather(summarize(task='alpha'), digest(task='beta'))"),
        name='orchestrator',
        capabilities=[DynamicWorkflow(agents=[summarize, digest]), DBOSDurability()],
    )

    @DBOS.workflow(name='dynamic_workflow_dbos_two_delegates')
    async def run() -> str:
        return (await orchestrator.run('Summarize alpha and beta')).output

    return run


async def test_two_dbos_delegates_get_units_of_their_own(
    dbos: DBOS, two_delegates_workflow: Callable[[], Awaitable[str]]
) -> None:
    """The first calls of two different delegates, gathered, each run in a unit of its own."""
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await two_delegates_workflow() == EXPECTED
    units = [w for w in await DBOS.list_workflows_async() if w.workflow_id.startswith(f'{workflow_id}-unit-')]
    assert len(units) == 2


@pytest.fixture
def sequential_workflow(dbos: DBOS, model_calls: list[str]) -> Callable[[], Awaitable[str]]:
    # Alpha's model doesn't wait for beta, so the calls can run one at a time.
    orchestrator = build_orchestrator(
        DBOSDurability, summarize_model(model_calls, alpha_waits_for_beta=False), tool=noop
    )

    @DBOS.workflow(name='dynamic_workflow_dbos_sequential')
    async def run() -> str:
        return (await orchestrator.run('Summarize alpha and beta')).output

    return run


async def test_a_workflow_recorded_before_units_runs_sub_agents_one_at_a_time(
    dbos: DBOS,
    sequential_workflow: Callable[[], Awaitable[str]],
    model_calls: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a workflow whose probe finds no units patch, sub-agent calls run one at a time, as they did then."""

    patch = DBOS.patch_async

    async def without_units(patch_name: str) -> bool:
        return False if patch_name == 'pydantic_ai:concurrent_units' else await patch(patch_name)

    monkeypatch.setattr(DBOS, 'patch_async', without_units)
    assert await sequential_workflow() == EXPECTED
    assert model_calls == ['alpha 1', 'alpha 3', 'beta 1', 'beta 3']


async def test_sub_agents_outside_a_workflow_run_concurrently(dbos: DBOS) -> None:
    calls: list[str] = []
    orchestrator = build_orchestrator(DBOSDurability, summarize_model(calls))
    assert (await orchestrator.run('Summarize alpha and beta')).output == EXPECTED
    # Alpha, dispatched first, finished last.
    assert sorted(calls) == ['alpha 1', 'alpha 3', 'beta 1', 'beta 3']
    assert calls[-1] == 'alpha 3'
