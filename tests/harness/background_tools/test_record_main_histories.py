# pyright: reportPrivateUsage=false
"""TEMPORARY: records a Temporal history with `main`'s `BackgroundTools`, to commit as a replay fixture.

Removed in the next commit, which adds the recorded history and replays it on this branch's code.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import timedelta

import pytest

try:
    from temporalio import workflow
    from temporalio.client import Client
    from temporalio.common import RetryPolicy
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Worker
    from temporalio.workflow import ActivityConfig

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin, TemporalDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('temporalio not installed', allow_module_level=True)

from pydantic_ai import Agent
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.toolsets.function import FunctionToolset
from tests.harness._temporal import ignore_source_reads_left_open
from tests.temporal_utils import temporal_dev_server_cache_dir

from . import test_temporal as t
from ._main_background_tools import BackgroundTools as MainBackgroundTools

pytestmark = [pytest.mark.temporal, pytest.mark.xdist_group(name='harness-temporal'), ignore_source_reads_left_open]

PORT = 7281

_main_shared_toolset_agent = Agent(
    FunctionModel(t._shared_toolset_model),
    name='background_tools_temporal_shared_toolset_agent',
    toolsets=[FunctionToolset(tools=[t.gather, t.check], id='shared-tools')],
    capabilities=[
        MainBackgroundTools(tools=['gather']),
        t._YieldBeforeCheck(),
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=30), retry_policy=RetryPolicy(maximum_attempts=1)
            )
        ),
    ],
)


@workflow.defn(name='BackgroundToolsSharedToolsetWorkflow')
class MainBackgroundToolsSharedToolsetWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> dict[str, str]:
        result = await _main_shared_toolset_agent.run(prompt)
        return {
            part.tool_call_id: str(part.content)
            for message in result.all_messages()
            if isinstance(message, t.ModelRequest)
            for part in message.parts
            if isinstance(part, t.BackgroundToolResultPart)
            or (isinstance(part, t.ToolReturnPart) and part.tool_name == 'check')
        }


@pytest.fixture(scope='module')
async def temporal_env() -> AsyncIterator[WorkflowEnvironment]:
    async with await WorkflowEnvironment.start_local(  # pyright: ignore[reportUnknownMemberType]
        port=PORT,
        dev_server_extra_args=['--dynamic-config-value', 'frontend.enableServerVersionCheck=false'],
        download_dest_dir=temporal_dev_server_cache_dir(),
    ) as env:
        yield env


async def test_record_main_histories(temporal_env: WorkflowEnvironment) -> None:
    client = await Client.connect(f'localhost:{PORT}', plugins=[PydanticAIPlugin()])
    workflow_id = 'main_background_and_foreground_in_one_toolset'
    async with Worker(
        client,
        task_queue='record-main',
        workflows=[MainBackgroundToolsSharedToolsetWorkflow],
        plugins=[AgentPlugin(_main_shared_toolset_agent)],
        workflow_runner=t._workflow_runner(),
        debug_mode=True,
    ):
        output = await client.execute_workflow(
            MainBackgroundToolsSharedToolsetWorkflow.run, args=['go'], id=workflow_id, task_queue='record-main'
        )
    history = await client.get_workflow_handle(workflow_id).fetch_history()
    pytest.fail(f'HISTORY {workflow_id} OUTPUT {output!r}\n<<<JSON\n{history.to_json()}\nJSON>>>')
