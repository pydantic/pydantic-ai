"""DBOS integration tests for `BackgroundTools`."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Generator
from pathlib import Path

import pytest

try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID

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
    """Orders the steps so that, run concurrently, the background tool's second step would start while the run waits."""

    def __init__(self, *, crash: bool) -> None:
        self.crash = crash
        self.pause_started = False
        self.may_sleep = asyncio.Event()
        """Set once `search` is under way: its body started (first run), or it returned its recorded result (replay)."""
        self.may_finish_search = asyncio.Event()
        """Set as the foreground tool starts its durable sleep."""
        self.summarized = asyncio.Event()


_gates = _Gates(crash=True)


@DBOS.step()
async def search() -> str:
    _gates.may_sleep.set()
    if _gates.pause_started:  # a slow step: run alongside `pause`, it finishes only once the run is waiting
        await _gates.may_finish_search.wait()
    return 'found'


@DBOS.step()
async def summarize() -> str:
    return 'summary'


async def research() -> str:
    """Research the topic."""
    await search()
    # On replay `search` returns its recorded result without running its body.
    _gates.may_sleep.set()
    summary = await summarize()
    _gates.summarized.set()
    return summary


@DBOS.step()
async def prepare() -> str:
    return 'prepared'


async def pause() -> str:
    """Wait a while in workflow code."""
    _gates.pause_started = True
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
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    config: DBOSConfig = {
        'name': 'background_tools_dbos',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
    }
    instance = DBOS(config=config)
    DBOS.launch()
    try:
        yield instance
    finally:
        DBOS.destroy()


async def test_recovery_during_a_wait_in_workflow_code(dbos: DBOS) -> None:
    """A background tool runs in the foreground, alone, so recovery replays its steps at their recorded numbers.

    DBOS numbers steps in the order they start. Run alongside `pause`, `summarize` would start during its durable
    sleep, and on replay, where `search` returns its recorded result at once, before it, taking the sleep's step
    number (https://github.com/pydantic/pydantic-ai/issues/14500).
    """
    global _gates
    _gates = _Gates(crash=True)
    workflow_id = str(uuid.uuid4())
    with pytest.warns(
        UserWarning, match=r"runs 'research' in the foreground because DBOS identifies each recorded step"
    ):
        with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
            await _workflow()
        steps = await dbos.list_workflow_steps_async(workflow_id)
        assert [(step['function_id'], step['function_name']) for step in steps[1:]] == [
            (2, 'search'),
            (3, 'summarize'),
            (4, 'prepare'),
            (5, 'DBOS.sleep'),
        ]

        _gates = _Gates(crash=False)
        # Resuming the pending workflow re-executes it under the same ID, the way recovery does.
        handle = await DBOS.resume_workflow_async(workflow_id)
        assert await handle.get_result(polling_interval_sec=0.01) == 'done'
