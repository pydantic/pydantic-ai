"""Every durable engine's durability capability is refused by `PlaywrightBrowser`, `CDPBrowser`, `Peers` and `IPythonCodeMode`.

Each of the four holds an in-process resource a durable engine can neither record nor replay.
The first three refuse when they are bound to an agent that has a durability capability, so a
`UserError` surfaces at construction; none of that needs a browser, a peer or an engine server.
`IPythonCodeMode` refuses when its run starts inside a durable context, so each engine is put in
one: a real DBOS workflow, a real Prefect flow, the AWS Lambda and Azure Durable Task handlers
driven in process, and, for the engines whose context needs a database or a hosted service, the
context variable the engine reads, set the way its worker would. Temporal's needs a workflow
running on a dev server, which no in-process test starts, so its refusal is not checked here. An
engine skips when its SDK isn't installed.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from pydantic_ai import Agent, RunContext, RunUsage
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec import BaseDurabilityCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness.cdp_browser import CDPBrowser
from pydantic_ai_harness.ipython_code_mode import IPythonCodeMode
from pydantic_ai_harness.peers import InMemoryPeerNetwork, Peers
from pydantic_ai_harness.playwright import PlaywrightBrowser

# The SDK each engine needs, which the durability capability's module imports.
_SDKS = {
    'dbos': 'dbos',
    'temporal': 'temporalio',
    'prefect': 'prefect',
    'aws_lambda': 'aws_durable_execution_sdk_python',
    'absurd': 'absurd_sdk',
    'pgtask': 'pgtask',
    'azure_durable_task': 'durabletask',
    'render': 'render',
}


def _durability(engine: str) -> BaseDurabilityCapability[None]:
    """The engine's durability capability, skipping the test when its SDK isn't installed."""
    pytest.importorskip(_SDKS[engine])
    if engine == 'dbos':
        from pydantic_ai.durable_exec.dbos import DBOSDurability

        return DBOSDurability()
    if engine == 'temporal':
        from pydantic_ai.durable_exec.temporal import TemporalDurability

        return TemporalDurability()
    if engine == 'prefect':
        from pydantic_ai.durable_exec.prefect import PrefectDurability

        return PrefectDurability()
    if engine == 'aws_lambda':
        from pydantic_ai_harness.aws_lambda import AWSLambdaDurability

        return AWSLambdaDurability()
    if engine == 'absurd':
        from pydantic_ai_harness.absurd import AbsurdDurability

        return AbsurdDurability()
    if engine == 'pgtask':
        from pydantic_ai_harness.pgtask import PGTaskDurability

        return PGTaskDurability()
    if engine == 'azure_durable_task':
        from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability

        return AzureDurableTaskDurability()
    from render.workflows import Workflows

    from pydantic_ai_harness.render import RenderWorkflows

    return RenderWorkflows(Workflows())


ENGINES = list(_SDKS)

# Each bound capability, and the message its `UserError` starts with.
_BINDING_REFUSALS: dict[str, tuple[Callable[[], AbstractCapability[None]], str]] = {
    'PlaywrightBrowser': (PlaywrightBrowser, 'PlaywrightBrowser does not support durable execution'),
    'CDPBrowser': (CDPBrowser, 'CDPBrowser does not support durable execution'),
    'Peers': (lambda: Peers(InMemoryPeerNetwork()), 'Peers does not support durable execution'),
}


@pytest.mark.parametrize('engine', ENGINES)
@pytest.mark.parametrize('capability', _BINDING_REFUSALS)
def test_binding_to_a_durable_agent_is_refused(engine: str, capability: str) -> None:
    durability = _durability(engine)
    build, message = _BINDING_REFUSALS[capability]
    with pytest.raises(UserError, match=message):
        Agent(TestModel(), name=f'{engine}_refusal', capabilities=[build(), durability])


_IPYTHON_REFUSAL = '`IPythonCodeMode` is not supported under durable execution'


def _agent(engine: str) -> Agent[None, str]:
    return Agent(TestModel(), name=f'{engine}_{uuid4().hex}', capabilities=[IPythonCodeMode(), _durability(engine)])


async def _refusal(agent: Agent[None, str]) -> str:
    """The message `IPythonCodeMode` refuses the current context with, as its toolset starts a run."""
    toolset = IPythonCodeMode[None]().get_wrapper_toolset(FunctionToolset[None]())
    assert toolset is not None
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), agent=agent)
    with pytest.raises(UserError) as excinfo:
        await toolset.for_run(ctx)
    return str(excinfo.value)


@contextmanager
def _set(variable: ContextVar[Any], value: object) -> Generator[None]:
    token = variable.set(value)
    try:
        yield
    finally:
        variable.reset(token)


async def test_ipython_code_mode_is_refused_in_a_dbos_workflow(tmp_path: Path) -> None:
    from dbos import DBOS, DBOSConfig

    agent = _agent('dbos')

    @DBOS.workflow(name=f'refusal_{uuid4().hex}')
    async def run() -> str:
        return await _refusal(agent)

    DBOS(config=DBOSConfig(name='harness_refusal', system_database_url=f'sqlite:///{tmp_path / "db.sqlite"}'))
    DBOS.launch()
    try:
        message = await run()
    finally:
        DBOS.destroy()
    assert _IPYTHON_REFUSAL in message


@pytest.mark.xdist_group(name='prefect')
async def test_ipython_code_mode_is_refused_in_a_prefect_flow(prefect_test_server: None) -> None:
    from prefect import flow

    agent = _agent('prefect')

    @flow
    async def run() -> str:
        return await _refusal(agent)

    assert _IPYTHON_REFUSAL in await run()


async def test_ipython_code_mode_is_refused_in_an_absurd_task() -> None:
    # A real task context needs a Postgres database; the engine only asks whether one is active.
    from absurd_sdk import AsyncTaskContext, _current_task_context  # pyright: ignore[reportPrivateUsage]

    agent = _agent('absurd')
    with _set(_current_task_context, AsyncTaskContext.__new__(AsyncTaskContext)):
        assert _IPYTHON_REFUSAL in await _refusal(agent)


async def test_ipython_code_mode_is_refused_in_a_pgtask_task() -> None:
    # A real task needs a Postgres database; the engine only asks whether one is running.
    from pgtask import Task
    from pgtask.client import _current_task  # pyright: ignore[reportPrivateUsage]

    agent = _agent('pgtask')
    with _set(_current_task, Task.__new__(Task)):
        assert _IPYTHON_REFUSAL in await _refusal(agent)


async def test_ipython_code_mode_is_refused_in_a_render_task() -> None:
    from render.workflows import TaskContext

    from pydantic_ai_harness.render import RenderWorkflows

    agent = _agent('render')
    render = RenderWorkflows[None].from_agent(agent)
    assert render is not None
    # A real task context needs the hosted service; the capability only asks whether one is active.
    with render.activate(TaskContext.__new__(TaskContext)):
        assert _IPYTHON_REFUSAL in await _refusal(agent)


def test_ipython_code_mode_is_refused_in_an_aws_lambda_handler() -> None:
    from pydantic_ai_harness.aws_lambda import run_durable

    from .aws_lambda.conftest import FakeDurableContext

    agent = _agent('aws_lambda')
    message = run_durable(lambda: _refusal(agent), context=FakeDurableContext())
    assert _IPYTHON_REFUSAL in message


def test_ipython_code_mode_is_refused_in_an_azure_durable_task_orchestrator() -> None:
    from pydantic_ai_harness.azure_durable_task import run_durable

    from .azure_durable_task.worker import InMemoryWorker, completed

    agent = _agent('azure_durable_task')

    def orchestrator(context: Any, payload: object) -> Generator[Any, Any, str]:
        return (yield from run_durable(context, lambda: _refusal(agent)))

    worker = InMemoryWorker()
    worker.add_orchestrator(orchestrator)
    assert _IPYTHON_REFUSAL in str(completed(worker, worker.schedule(orchestrator)))
