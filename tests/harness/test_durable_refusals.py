"""Every durable engine's durability capability is refused by `PlaywrightBrowser`, `CDPBrowser`, `Peers` and `IPythonCodeMode`.

Each of the four holds an in-process resource a durable engine can neither record nor replay.
The first three refuse when they are bound to an agent that has a durability capability, so a
`UserError` surfaces at construction; none of that needs a browser, a peer or an engine server.
`IPythonCodeMode` refuses when its run starts inside a durable context, so each engine is put in
one: a real DBOS workflow, a real Prefect flow, the AWS Lambda and Azure Durable Task handlers
driven in process, Render's `RecordingTaskContext`, and, for Absurd and pgtask, whose context needs a
database, the context variable the engine reads, set the way its worker would. Temporal's needs a workflow
running on a dev server, which no in-process test starts, so its refusal is not checked here. Each
test is skipped, before its body runs, when its engine's SDK isn't installed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.util import find_spec
from pathlib import Path
from typing import TypeVar
from uuid import uuid4

import pytest

from pydantic_ai import Agent, RunContext, RunUsage
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec import BaseDurabilityCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness.cdp_browser import CDPBrowser
from pydantic_ai_harness.peers import InMemoryPeerNetwork, LocalPeerInbox, PeerConnection, Peers
from tests.conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai_harness.ipython_code_mode import IPythonCodeMode

with try_import() as playwright_installed:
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


def _needs_sdk(engine: str) -> pytest.MarkDecorator:
    """Skip the test before its body runs, so no import of the engine's SDK (or a helper using it) can fail it."""
    sdk = _SDKS[engine]
    return pytest.mark.skipif(find_spec(sdk) is None, reason=f'`{sdk}` not installed')


# `IPythonCodeMode` needs the `ipython` extra, which some lanes install the harness without.
_ipython_tests = pytest.mark.skipif(not imports_successful(), reason='jupyter-client not installed')


def _durability(engine: str) -> BaseDurabilityCapability[None]:
    """The engine's durability capability, imported only once its SDK is known to be installed."""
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


ENGINES = [pytest.param(engine, marks=_needs_sdk(engine)) for engine in _SDKS]

# Each bound capability, and the start of its `UserError` message (the rest names a per-capability reason).
_BINDING_REFUSALS: dict[str, tuple[Callable[[], AbstractCapability[None]], str]] = {
    'PlaywrightBrowser': (
        lambda: PlaywrightBrowser(),
        'PlaywrightBrowser does not support durable execution (e.g. Temporal',
    ),
    'CDPBrowser': (CDPBrowser, 'CDPBrowser does not support durable execution (e.g. Temporal'),
}


# `PlaywrightBrowser` needs the `playwright` extra, which some lanes install the harness without.
_BOUND = [
    pytest.param(
        name,
        marks=pytest.mark.skipif(
            name == 'PlaywrightBrowser' and not playwright_installed(), reason='playwright not installed'
        ),
    )
    for name in _BINDING_REFUSALS
]


@pytest.mark.parametrize('engine', ENGINES)
@pytest.mark.parametrize('capability', _BOUND)
def test_binding_to_a_durable_agent_is_refused(engine: str, capability: str) -> None:
    durability = _durability(engine)
    build, message = _BINDING_REFUSALS[capability]
    with pytest.raises(UserError, match=f'^{re.escape(message)}'):
        Agent(TestModel(), name=f'{engine}_refusal', deps_type=type(None), capabilities=[build(), durability])


class _WatchedNetwork(InMemoryPeerNetwork):
    """An in-memory network that records each handle that joins it."""

    def __init__(self) -> None:
        super().__init__()
        self.joined: list[str] = []

    def join(
        self, *, handle: str, inbox: LocalPeerInbox | None = None, workspace: str = '', title: str = ''
    ) -> PeerConnection:
        self.joined.append(handle)
        return super().join(handle=handle, inbox=inbox, workspace=workspace, title=title)


@pytest.mark.parametrize('engine', ENGINES)
def test_peers_is_refused_before_it_joins_its_network(engine: str) -> None:
    """`Peers` refuses a durable agent before it takes a handle on the network, so no peer sees it."""
    network = _WatchedNetwork()
    with pytest.raises(UserError, match=r'^Peers does not support durable execution: inbox reads'):
        Agent(
            TestModel(),
            name=f'{engine}_refusal',
            deps_type=type(None),
            capabilities=[Peers[None](network), _durability(engine)],
        )
    assert network.joined == []


_IPYTHON_REFUSAL = "`IPythonCodeMode` is not supported under durable execution: a kernel's state cannot be replayed."


def _agent(engine: str) -> tuple[Agent[None, str], BaseDurabilityCapability[None], IPythonCodeMode[None]]:
    durability = _durability(engine)
    code_mode = IPythonCodeMode[None]()
    agent = Agent(
        TestModel(), name=f'{engine}_{uuid4().hex}', deps_type=type(None), capabilities=[code_mode, durability]
    )
    return agent, durability, code_mode


async def _refusal(agent: Agent[None, str], durability: BaseDurabilityCapability[None]) -> str:
    """The message the agent's own `IPythonCodeMode` refuses a run started in the engine's durable context with.

    The refusal fires as the run starts, so the model is never asked for anything.
    """
    assert durability.in_durable_context
    with pytest.raises(UserError) as excinfo:
        await agent.run('go')
    return str(excinfo.value)


async def _refusal_from_started_run(
    agent: Agent[None, str], durability: BaseDurabilityCapability[None], code_mode: IPythonCodeMode[None]
) -> str:
    """Like `_refusal`, but starting the run by hand: the agent's own `IPythonCodeMode` toolset gets a context.

    A real `agent.run` in Absurd's and pgtask's fake contexts fails in the engine's own run bookkeeping
    (they have no real task to read a run ID from), before it reaches the toolset.
    """
    assert durability.in_durable_context
    toolset = code_mode.get_wrapper_toolset(FunctionToolset[None]())
    assert toolset is not None
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), agent=agent)
    with pytest.raises(UserError) as excinfo:
        await toolset.for_run(ctx)
    return str(excinfo.value)


T = TypeVar('T')


@contextmanager
def _set(variable: ContextVar[T], value: T) -> Generator[None]:
    token = variable.set(value)
    try:
        yield
    finally:
        variable.reset(token)


def _assert_refused(message: str) -> None:
    assert re.fullmatch(re.escape(_IPYTHON_REFUSAL), message)


@_ipython_tests
@_needs_sdk('dbos')
@pytest.mark.xdist_group(name='harness-dbos')
async def test_ipython_code_mode_is_refused_in_a_dbos_workflow(tmp_path: Path) -> None:
    from dbos import DBOS, DBOSConfig

    agent, durability, _ = _agent('dbos')

    @DBOS.workflow(name=f'refusal_{uuid4().hex}')
    async def run() -> str:
        return await _refusal(agent, durability)

    DBOS(config=DBOSConfig(name='harness_refusal', system_database_url=f'sqlite:///{tmp_path / "db.sqlite"}'))
    DBOS.launch()
    try:
        message = await run()
    finally:
        DBOS.destroy()
    _assert_refused(message)


@_ipython_tests
@_needs_sdk('prefect')
@pytest.mark.xdist_group(name='prefect')
async def test_ipython_code_mode_is_refused_in_a_prefect_flow(prefect_test_server: None) -> None:
    from prefect import flow

    agent, durability, _ = _agent('prefect')

    @flow
    async def run() -> str:
        return await _refusal(agent, durability)

    _assert_refused(await run())


# Absurd and pgtask need a Postgres database for a real task, so their tests set the context variable
# the engine reads, the way its worker would, and start the run by hand (see `_refusal_from_started_run`).


@_ipython_tests
@_needs_sdk('absurd')
async def test_ipython_code_mode_is_refused_in_an_absurd_task() -> None:
    from absurd_sdk import AsyncTaskContext, _current_task_context  # pyright: ignore[reportPrivateUsage]

    agent, durability, code_mode = _agent('absurd')
    with _set(_current_task_context, AsyncTaskContext.__new__(AsyncTaskContext)):
        _assert_refused(await _refusal_from_started_run(agent, durability, code_mode))


@_ipython_tests
@_needs_sdk('pgtask')
async def test_ipython_code_mode_is_refused_in_a_pgtask_task() -> None:
    from pgtask import Task
    from pgtask.client import _current_task  # pyright: ignore[reportPrivateUsage]

    agent, durability, code_mode = _agent('pgtask')
    with _set(_current_task, Task.__new__(Task)):
        _assert_refused(await _refusal_from_started_run(agent, durability, code_mode))


@_ipython_tests
@_needs_sdk('render')
async def test_ipython_code_mode_is_refused_in_a_render_task() -> None:
    from pydantic_ai_harness.render import RenderWorkflows

    from .render.conftest import RecordingTaskContext

    agent, durability, _ = _agent('render')
    assert isinstance(durability, RenderWorkflows)
    with durability.activate(RecordingTaskContext()):
        _assert_refused(await _refusal(agent, durability))


@_ipython_tests
@_needs_sdk('aws_lambda')
def test_ipython_code_mode_is_refused_in_an_aws_lambda_handler() -> None:
    from pydantic_ai_harness.aws_lambda import run_durable

    from .aws_lambda.conftest import FakeDurableContext

    agent, durability, _ = _agent('aws_lambda')
    _assert_refused(run_durable(lambda: _refusal(agent, durability), context=FakeDurableContext()))


@_ipython_tests
@_needs_sdk('azure_durable_task')
def test_ipython_code_mode_is_refused_in_an_azure_durable_task_orchestrator() -> None:
    from durabletask import task

    from pydantic_ai_harness.azure_durable_task import run_durable

    from .azure_durable_task.worker import InMemoryWorker, completed

    agent, durability, _ = _agent('azure_durable_task')

    def orchestrator(context: task.OrchestrationContext, payload: object) -> Generator[task.Task[object], object, str]:
        return (yield from run_durable(context, lambda: _refusal(agent, durability)))

    worker = InMemoryWorker()
    worker.add_orchestrator(orchestrator)
    _assert_refused(str(completed(worker, worker.schedule(orchestrator))))
