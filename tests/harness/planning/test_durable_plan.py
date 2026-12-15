"""`Planning`'s default plan under DBOS and Prefect: kept by the run, and rebuilt on recovery from recorded results.

DBOS runs a function tool in workflow code and each plan store call in its own step; Prefect runs each tool call in
its own task. Either way the plan one tool call wrote must reach the next, and a recovery that returns recorded
results instead of running the store calls again must reach the same plan. (`test_temporal.py` covers Temporal.)
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import WrapperCapability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.planning import Planning
from tests.conftest import try_import

with try_import() as dbos_imports:
    from dbos import DBOS, DBOSConfig, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSDurability

with try_import() as prefect_imports:
    from prefect import flow
    from prefect.settings import PREFECT_LOCAL_STORAGE_PATH, temporary_settings

    from pydantic_ai.durable_exec.prefect import PrefectDurability


def _plan_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Adds a step, marks it in progress, calls `mark` if offered, reads the plan, then answers with what it returned."""
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if not returns:
        return ModelResponse(parts=[ToolCallPart('add_task', {'content': 'step one'}, tool_call_id='add')])
    if len(returns) == 1:
        match = re.search(r'with id: (\w+)', str(returns[0].content))
        assert match is not None
        args = {'task_id': match[1], 'status': 'in_progress'}
        return ModelResponse(parts=[ToolCallPart('update_task_status', args, tool_call_id='update')])
    if len(returns) == 2 and any(tool.name == 'mark' for tool in info.function_tools):
        return ModelResponse(parts=[ToolCallPart('mark', {}, tool_call_id='mark')])
    if returns[-1].tool_name != 'read_plan':
        return ModelResponse(parts=[ToolCallPart('read_plan', {}, tool_call_id='read')])
    return ModelResponse(parts=[TextPart(str(returns[-1].content))])


def _assert_plan_in_progress(output: str) -> None:
    assert re.fullmatch(
        r'Current plan:\n1\. \[~\] \[\w+\] step one\n\nSummary: 0 completed, 1 in progress, 0 pending', output
    ), output


if dbos_imports():
    # DBOS requires workflows to be registered before launch, so the agent and its workflow are built at import.
    _dbos_agent = Agent(FunctionModel(_plan_model), name='planning_dbos', capabilities=[Planning(), DBOSDurability()])

    @DBOS.workflow()
    async def _dbos_workflow() -> str:
        return (await _dbos_agent.run('plan it')).output

    @dataclass
    class _Guard(WrapperCapability[None]):
        """A user's wrapper around their durability capability, as for instrumentation or a guard."""

    _wrapped_dbos_agent = Agent(
        FunctionModel(_plan_model),
        name='planning_dbos_wrapped',
        deps_type=type(None),
        capabilities=[Planning(), _Guard(DBOSDurability())],
    )

    @DBOS.workflow()
    async def _wrapped_dbos_workflow() -> str:
        return (await _wrapped_dbos_agent.run('plan it')).output


@pytest.fixture
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    config: DBOSConfig = {'name': 'planning_dbos', 'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}'}
    instance = DBOS(config=config)
    DBOS.launch()
    try:
        yield instance
    finally:
        DBOS.destroy()


@pytest.mark.xdist_group(name='harness-dbos')
@pytest.mark.skipif(not dbos_imports(), reason='dbos not installed')
async def test_dbos_plan_survives_tool_calls_and_recovery(dbos: DBOS) -> None:
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        output = await _dbos_workflow()
    _assert_plan_in_progress(output)

    # A fork from the last step reruns the workflow code with every step's recorded result, as recovery does.
    steps = await dbos.list_workflow_steps_async(workflow_id)
    handle = await DBOS.fork_workflow_async(workflow_id, len(steps))
    assert await handle.get_result(polling_interval_sec=0.01) == output


@pytest.mark.xdist_group(name='harness-dbos')
@pytest.mark.skipif(not dbos_imports(), reason='dbos not installed')
async def test_dbos_plan_survives_tool_calls_when_the_durability_capability_is_wrapped(dbos: DBOS) -> None:
    """Core finds a durability capability inside a `WrapperCapability`, so the plan must be kept for it too."""
    seen: list[bool] = []
    original = Planning._keeps_run_plan  # pyright: ignore[reportPrivateUsage]

    def spy(self: Planning[object], ctx: RunContext[object]) -> bool:
        seen.append(original(self, ctx))
        return seen[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Planning, '_keeps_run_plan', spy)
        with SetWorkflowID(str(uuid.uuid4())):
            _assert_plan_in_progress(await _wrapped_dbos_workflow())
    # The first answer is asked before the run has its capability tree; every later one, in the run, must keep the plan.
    assert len(seen) > 1 and all(seen[1:])


@pytest.mark.xdist_group(name='harness-dbos')
@pytest.mark.skipif(not dbos_imports(), reason='dbos not installed')
async def test_dbos_does_not_ask_the_replay_patch_where_plan_tools_already_run_alone(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DBOS runs function tools in workflow code, where plan tools already run alone, so no patch is asked or recorded.

    Not a VCR test: it pins which steps DBOS records; the model is a `FunctionModel`.
    """
    asked: list[str] = []

    async def record(ctx: object, patch_id: str) -> bool:  # pragma: no cover
        asked.append(patch_id)
        return True

    monkeypatch.setattr('pydantic_ai_harness.planning._capability.replay_patched', record)
    with SetWorkflowID(str(uuid.uuid4())):
        _assert_plan_in_progress(await _dbos_workflow())
    assert asked == []


@pytest.mark.xdist_group(name='prefect')
@pytest.mark.skipif(not prefect_imports(), reason='prefect not installed')
async def test_prefect_plan_survives_tool_tasks_and_cached_results(prefect_test_server: None, tmp_path: Path) -> None:
    mark_runs: list[str] = []

    def mark() -> str:
        """Counts the runs of a tool task's body, which a cache hit skips."""
        mark_runs.append('mark')
        return 'marked'

    agent = Agent(
        FunctionModel(_plan_model),
        name='planning_prefect',
        tools=[mark],
        capabilities=[Planning(), PrefectDurability()],
    )
    prompt = f'Plan {uuid.uuid4()}'

    @flow(name='test_planning_prefect')
    async def run() -> list[str]:
        # The default cache policy keys a task by its inputs within one flow run, so the second agent run
        # gets each tool task's result from the cache instead of running it.
        return [(await agent.run(prompt)).output, (await agent.run(prompt)).output]

    with temporary_settings({PREFECT_LOCAL_STORAGE_PATH: tmp_path}):
        first, second = await run()
    _assert_plan_in_progress(first)
    assert second == first
    assert mark_runs == ['mark']
