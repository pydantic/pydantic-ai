"""The replay patch for a call that leaves out `*args`, under `DBOSDurability`, against a real DBOS runtime (sqlite).

Not a VCR test: it pins the steps DBOS records and replays; the models are `FunctionModel`s.
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, ToolOutput
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ..conftest import try_import
from .var_args_scenarios import (
    INVALID_LABEL,
    MAIN_OUTCOMES,
    PATCHED_OUTCOMES,
    SCENARIOS,
    Outcome,
    outcome,
    record,
)


def _record_beside_a_step(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[
            ToolCallPart('lookup', {}, tool_call_id='call-1'),
            ToolCallPart(info.output_tools[0].name, {'label': 'a'}, tool_call_id='call-2'),
        ]
    )


def _record_with_values(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[ToolCallPart(info.output_tools[0].name, {'label': 'a', 'values': [1]}, tool_call_id='call-1')]
    )


def _record_fenced_beside_a_step(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[
            ToolCallPart('lookup', {}, tool_call_id='call-1'),
            ToolCallPart(info.output_tools[0].name, '```json\n{"label": "a"}\n```', tool_call_id='call-2'),
        ]
    )


with try_import() as imports_successful:
    from dbos import DBOS, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from tests.dbos_utils import launch_dbos

    from .main_recorded_var_args_dbos import DUMP, config, var_args_workflow, workflow_id

    sends_agent = Agent(
        FunctionModel(_record_with_values),
        name='dbos_var_args_sent',
        output_type=record,
        capabilities=[DBOSDurability()],
    )

    @DBOS.workflow()
    async def sends_var_args_workflow() -> Outcome:
        return outcome(await sends_agent.run('go'))

    exhaustive_agent = Agent(
        FunctionModel(_record_beside_a_step),
        name='dbos_var_args_exhaustive',
        output_type=ToolOutput(record),
        end_strategy='exhaustive',
        capabilities=[DBOSDurability()],
    )

    @exhaustive_agent.tool_plain
    @DBOS.step()
    async def lookup() -> str:
        return 'found'

    @DBOS.workflow()
    async def exhaustive_workflow() -> Outcome:
        return outcome(await exhaustive_agent.run('go'))

    fenced_agent = Agent(
        FunctionModel(_record_fenced_beside_a_step),
        name='dbos_var_args_fenced',
        output_type=ToolOutput(record),
        end_strategy='exhaustive',
        capabilities=[DBOSDurability()],
    )
    fenced_agent.tool_plain(name='lookup')(lookup)

    @DBOS.workflow()
    async def fenced_workflow() -> Outcome:
        return outcome(await fenced_agent.run('go'))


pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='dbos not installed'),
    pytest.mark.xdist_group(name='dbos'),
]

PATCH_STEP = 'DBOS.patch-pydantic_ai:accept_omitted_var_args'


@pytest.fixture(scope='module')
async def dbos(tmp_path_factory: pytest.TempPathFactory) -> AsyncIterator[None]:
    """DBOS on a system database holding the workflows `main` at e5c3389986 recorded."""
    database = tmp_path_factory.mktemp('dbos') / 'dbos.sqlite'
    connection = sqlite3.connect(database)
    connection.executescript(Path(DUMP).read_text(encoding='utf-8'))
    connection.close()
    launch_dbos(config(database))
    try:
        yield
    finally:
        DBOS.destroy()


async def _steps(recorded_id: str) -> list[str]:
    return [step['function_name'] for step in await DBOS.list_workflow_steps_async(recorded_id)]


@pytest.mark.parametrize('scenario', ['function_tool', 'tool_output', 'prompted_output', INVALID_LABEL])
async def test_a_run_recorded_with_a_retry_for_omitted_var_args_replays(dbos: None, scenario: str) -> None:
    """Not a VCR test: a fork past the last step re-executes the workflow on the results `main` recorded."""
    recorded = await _steps(workflow_id(scenario))

    handle = await DBOS.fork_workflow_async(workflow_id(scenario), len(recorded) + 1)

    assert await handle.get_result() == MAIN_OUTCOMES[scenario]
    assert await _steps(handle.get_workflow_id()) == recorded


async def test_a_new_run_calls_the_function_without_var_args(dbos: None) -> None:
    """Not a VCR test: it pins the steps DBOS records."""
    ended: dict[str, Outcome] = {}
    steps: dict[str, list[str]] = {}
    for scenario in SCENARIOS:
        new_id = str(uuid.uuid4())
        with SetWorkflowID(new_id):
            ended[scenario] = await var_args_workflow(scenario)
        steps[scenario] = await _steps(new_id)

    assert ended == PATCHED_OUTCOMES
    assert steps == snapshot(
        {
            'function_tool': [
                'dbos_var_args_function_tool__model.request',
                'DBOS.patch-pydantic_ai:accept_omitted_var_args',
                'dbos_var_args_function_tool__model.request',
            ],
            'tool_output': [
                'dbos_var_args_tool_output__model.request',
                'DBOS.patch-pydantic_ai:accept_omitted_var_args',
            ],
            'prompted_output': [
                'dbos_var_args_prompted_output__model.request',
                'DBOS.patch-pydantic_ai:accept_omitted_var_args',
            ],
        }
    )


async def test_a_new_exhaustive_run_asks_the_patch_before_its_calls_fan_out(dbos: None) -> None:
    """Not a VCR test: it pins the steps DBOS records.

    The output call is validated beside a function tool's step, which a first ask made there would race.
    """
    new_id = str(uuid.uuid4())
    with SetWorkflowID(new_id):
        assert await exhaustive_workflow() == snapshot(
            Outcome(output='a: ()', returns=['tool-return: found', 'tool-return: Final result processed.'])
        )
    assert await _steps(new_id) == snapshot(
        ['dbos_var_args_exhaustive__model.request', 'DBOS.patch-pydantic_ai:accept_omitted_var_args', 'lookup']
    )


async def test_a_run_that_sends_var_args_records_no_patch(dbos: None) -> None:
    """Not a VCR test: it pins the steps DBOS records."""
    new_id = str(uuid.uuid4())
    with SetWorkflowID(new_id):
        assert await sends_var_args_workflow() == Outcome(
            output='a: (1,)', returns=['tool-return: Final result processed.']
        )
    assert await _steps(new_id) == ['dbos_var_args_sent__model.request']


async def test_a_new_run_with_fenced_output_args_asks_the_patch_before_its_calls_fan_out(dbos: None) -> None:
    """Not a VCR test: it pins the steps DBOS records."""
    new_id = str(uuid.uuid4())
    with SetWorkflowID(new_id):
        assert await fenced_workflow() == Outcome(
            output='a: ()', returns=['tool-return: found', 'tool-return: Final result processed.']
        )
    assert await _steps(new_id) == [
        'dbos_var_args_fenced__model.request',
        'DBOS.patch-pydantic_ai:accept_omitted_var_args',
        'lookup',
    ]
