"""The replay patch for a call that leaves out `*args`, under `TemporalDurability`.

Not a VCR test: it replays workflow histories, which no HTTP recording holds; the models are `FunctionModel`s.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator

import pytest

from tests.conftest import try_import

from ..var_args_scenarios import MAIN_OUTCOMES, PATCHED_OUTCOMES, SCENARIOS, Outcome

with try_import() as imports_successful:
    from temporalio.client import Client, WorkflowHistory
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin
    from tests.temporal_utils import temporal_dev_server_cache_dir

    from .main_recorded_var_args import CutOffWorkflow, VarArgsWorkflow, agents, history_path, outcomes, workflow_id

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='temporalio not installed'),
    pytest.mark.xdist_group(name='temporal-var-args'),
]


def _records_the_patch(history: WorkflowHistory) -> bool:
    return any(
        b'pydantic_ai:accept_omitted_var_args' in payload.data
        for event in history.events
        for details in event.marker_recorded_event_attributes.details.values()
        for payload in details.payloads
    )


@pytest.fixture
def blockbuster_enabled() -> bool:
    return False


@pytest.fixture
async def client() -> AsyncIterator[Client]:
    async with await WorkflowEnvironment.start_time_skipping(
        plugins=[PydanticAIPlugin()], download_dest_dir=temporal_dev_server_cache_dir()
    ) as env:
        yield env.client


def _replayer() -> Replayer:
    return Replayer(
        workflows=[VarArgsWorkflow, CutOffWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    )


@pytest.mark.parametrize('scenario', ['function_tool', 'tool_output', 'prompted_output'])
async def test_a_run_recorded_with_a_retry_for_omitted_var_args_replays(scenario: str) -> None:
    """Not a VCR test: it replays a workflow history recorded on `main` at e5c3389986, with the same retry."""
    history = WorkflowHistory.from_json(workflow_id(scenario), history_path(scenario).read_text())
    outcomes.clear()

    await _replayer().replay_workflow(history)

    assert outcomes[-1] == MAIN_OUTCOMES[scenario]


async def test_a_cut_off_call_beside_an_output_call_without_var_args_still_raises_on_replay() -> None:
    """Not a VCR test: it replays a workflow history recorded on `main` at e5c3389986, which raised before any tool."""
    history = WorkflowHistory.from_json(workflow_id('cut_off'), history_path('cut_off').read_text())

    await _replayer().replay_workflow(history)


async def test_a_new_run_calls_the_function_without_var_args(client: Client) -> None:
    """Not a VCR test: it pins the patch marker Temporal records."""
    ended: dict[str, Outcome] = {}
    recorded: dict[str, bool] = {}
    async with Worker(
        client,
        task_queue='var-args',
        workflows=[VarArgsWorkflow],
        plugins=[AgentPlugin(agent) for agent in agents.values()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        for scenario in SCENARIOS:
            handle = await client.start_workflow(
                VarArgsWorkflow.run, scenario, id=f'{scenario}-{uuid.uuid4()}', task_queue='var-args'
            )
            await handle.result()
            ended[scenario] = outcomes[-1]
            history = await handle.fetch_history()
            recorded[scenario] = _records_the_patch(history)

            await _replayer().replay_workflow(history)
            assert outcomes[-1] == ended[scenario]

    assert ended == PATCHED_OUTCOMES
    assert recorded == {'function_tool': True, 'tool_output': True, 'prompted_output': True}
