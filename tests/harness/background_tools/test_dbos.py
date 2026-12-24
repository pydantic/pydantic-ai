"""DBOS integration tests for `BackgroundTools`."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import anyio
import pytest

try:
    from dbos import DBOS, DBOSConfig, WorkflowHandleAsync

    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from tests.dbos_utils import launch_dbos
except ImportError:  # pragma: lax no cover
    pytest.skip('dbos not installed', allow_module_level=True)

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets.function import FunctionToolset
from pydantic_ai_harness import BackgroundTools
from tests._timeouts import READINESS_WAIT_TIMEOUT

# DBOS launches once per process, like the other harness DBOS tests in this group.
pytestmark = pytest.mark.xdist_group(name='harness-dbos')

_instructions: list[str | None] = []


async def research() -> str:
    """Research the topic."""
    return 'found'


def _model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _instructions.append(info.instructions)
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart(content='done')])
    return ModelResponse(parts=[ToolCallPart('research', {}, tool_call_id='research')])


# Module scope builds the agent and registers its DBOS workflow, which DBOS requires before launch.
_AGENT = Agent(
    FunctionModel(_model),
    name='background_tools_dbos',
    deps_type=type(None),
    toolsets=[FunctionToolset[None](tools=[research], id='background', metadata={'background': True})],
    capabilities=[BackgroundTools[None](), DBOSDurability[None]()],
)


@DBOS.workflow(name='background_tools_dbos_workflow')
async def _workflow() -> list[str]:
    result = await _AGENT.run('go')
    return [
        result.output,
        *(
            str(part.content)
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ),
    ]


async def _result(handle: WorkflowHandleAsync[list[str]]) -> list[str]:
    """The workflow's result, failing instead of hanging if it never finishes."""
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        return await handle.get_result(polling_interval_sec=0.01)


@pytest.fixture
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    config: DBOSConfig = {
        'name': 'background_tools_dbos',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
    }
    instance = launch_dbos(config)
    try:
        yield instance
    finally:
        DBOS.destroy()


async def test_a_background_tool_runs_in_the_foreground_in_a_workflow(dbos: DBOS) -> None:
    """DBOS identifies each recorded step by the order it starts in, so `ctx.in_flight`, and with it background calls, is unavailable.

    The run keeps the tool in the foreground, warns once, and doesn't tell the model about background calls.
    """
    _instructions.clear()
    with pytest.warns(
        UserWarning,
        match=r"runs 'research' in the foreground, and does not tell the model about background calls, because "
        r'`ctx.in_flight` is unavailable in this run\. `ctx.in_flight` is not supported in DBOS runs yet',
    ) as warned:
        handle = await DBOS.start_workflow_async(_workflow)
        assert await _result(handle) == ['done', 'found']
    assert len(warned) == 1
    assert 'https://github.com/pydantic/pydantic-ai/issues/16537' in str(warned[0].message)
    assert _instructions == [None, None]
    # The tool body runs in the workflow itself, not as a step.
    steps = await dbos.list_workflow_steps_async(handle.workflow_id)
    assert [step['function_name'] for step in steps] == [
        'background_tools_dbos__model.request',
        'background_tools_dbos__model.request',
    ]
