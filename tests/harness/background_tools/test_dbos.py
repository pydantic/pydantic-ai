"""DBOS integration tests for `BackgroundTools`."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Generator
from pathlib import Path

import pytest

try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID, WorkflowHandleAsync

    from pydantic_ai.durable_exec.dbos import DBOSDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('dbos not installed', allow_module_level=True)

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets.function import FunctionToolset
from pydantic_ai_harness import BackgroundTools

# DBOS launches once per process, like the other harness DBOS tests in this group.
pytestmark = pytest.mark.xdist_group(name='harness-dbos')


class _ProcessCrash(BaseException):
    """Stands in for the process dying: DBOS leaves the workflow `PENDING` for recovery."""


class _Gates:
    """Orders the first run's steps, so the background tool's second step starts while the run waits."""

    def __init__(self, *, crash: bool = True) -> None:
        self.crash = crash
        self.may_sleep = asyncio.Event()
        """Set once `search` is under way: its body started (first run), or it returned its recorded result (replay)."""
        self.may_finish_search = asyncio.Event()
        """Set as the foreground tool starts its durable sleep."""
        self.summarized = asyncio.Event()
        if not crash:
            # On recovery each tool's own workflow resumes from its last recorded step, and the other may not run.
            self.may_sleep.set()
            self.summarized.set()


_gates = _Gates()


@DBOS.step()
async def search() -> str:
    _gates.may_sleep.set()
    await _gates.may_finish_search.wait()  # a slow step: it finishes only once the run is waiting
    return 'found'


@DBOS.step()
async def summarize() -> str:
    return 'summary'


async def research() -> str:
    """Research the topic."""
    await search()
    # On replay `search` returns its recorded result without running its body, so this lets the foreground tool sleep,
    # and `summarize` reserves its step number before that tool resumes: the race the replay loses, made deterministic.
    _gates.may_sleep.set()
    summary = await summarize()
    _gates.summarized.set()
    return summary


@DBOS.step()
async def prepare() -> str:
    return 'prepared'


async def pause() -> str:
    """Wait a while in workflow code."""
    await prepare()
    await _gates.may_sleep.wait()
    # `DBOS.sleep_async` reserves its step number before it first yields, so `search` finishes after that.
    _gates.may_finish_search.set()
    await DBOS.sleep_async(0.01)  # real-wait: DBOS has no clock to inject; the sleep is only the wait's step
    await _gates.summarized.wait()
    if _gates.crash:
        raise _ProcessCrash
    return 'paused'


def _model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Calls both tools in one response, then answers."""
    if len(messages) > 1:
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(
        parts=[ToolCallPart('research', {}, tool_call_id='research'), ToolCallPart('pause', {}, tool_call_id='pause')]
    )


# Module scope builds the agent and registers its DBOS workflow, which DBOS requires before launch.
_AGENT = Agent(
    FunctionModel(_model),
    name='background_tools_dbos',
    deps_type=type(None),
    toolsets=[
        FunctionToolset[None](tools=[research], id='background', metadata={'background': True}),
        FunctionToolset[None](tools=[pause], id='pause'),
    ],
    capabilities=[BackgroundTools[None](), DBOSDurability[None]()],
)


@DBOS.workflow(name='background_tools_dbos_workflow')
async def _workflow() -> str:
    return (await _AGENT.run('go')).output


@pytest.fixture
def dbos_config(tmp_path: Path) -> Generator[DBOSConfig, None, None]:
    config: DBOSConfig = {
        'name': 'background_tools_dbos',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
    }
    DBOS(config=config)
    DBOS.launch()
    try:
        yield config
    finally:
        DBOS.destroy()


async def test_recovery_during_a_wait_in_workflow_code(dbos_config: DBOSConfig) -> None:
    """A background tool's step that starts while the run waits in workflow code keeps its recorded result on recovery.

    DBOS numbers steps in the order they start. Run in the run's workflow, `summarize` would start during the durable
    sleep, and on replay, where `search` returns its recorded result at once, before it, taking the sleep's step
    number (https://github.com/pydantic/pydantic-ai/issues/14500). Each tool call runs in a workflow of its own.
    """
    global _gates
    _gates = _Gates()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await _workflow()

    _gates = _Gates(crash=False)
    # The process dies, and relaunching DBOS recovers every pending workflow: the run's and its `pause` tool call's.
    DBOS.destroy(destroy_registry=False)
    DBOS(config=dbos_config)
    DBOS.launch()
    handle: WorkflowHandleAsync[str] = await DBOS.retrieve_workflow_async(workflow_id)
    assert await handle.get_result(polling_interval_sec=0.01) == 'done'

    # Each tool call recorded its steps in a workflow of its own; the run's records only its model requests.
    steps = await DBOS.list_workflow_steps_async(workflow_id)
    assert [step['function_name'] for step in steps] == [
        'DBOS.patch-pydantic_ai:concurrent_units',
        'background_tools_dbos__model.request',
        'background_tools_dbos__model.request',
    ]
    tool_workflows = {w.workflow_id.rsplit('-', 1)[1]: w.workflow_id for w in await DBOS.list_workflows_async()}
    assert [s['function_name'] for s in await DBOS.list_workflow_steps_async(tool_workflows['research'])] == [
        'search',
        'summarize',
    ]
    assert [s['function_name'] for s in await DBOS.list_workflow_steps_async(tool_workflows['pause'])] == [
        'prepare',
        'DBOS.sleep',
    ]
