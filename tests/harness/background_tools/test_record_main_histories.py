# pyright: reportPrivateUsage=false
"""TEMPORARY: records Temporal histories with `main`'s `BackgroundTools`, to commit as replay fixtures.

Removed in the next commit, which adds the recorded histories and replays them on this branch's code.
"""

from __future__ import annotations

import asyncio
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


def _durability() -> TemporalDurability:
    return TemporalDurability(
        activity_config=ActivityConfig(
            start_to_close_timeout=timedelta(seconds=30), retry_policy=RetryPolicy(maximum_attempts=1)
        )
    )


_main_agent = Agent(
    FunctionModel(t._model),
    name='background_tools_temporal_agent',
    toolsets=[FunctionToolset(tools=[t.research], id='background-tools', metadata={'background': True})],
    capabilities=[MainBackgroundTools(), _durability()],
)

_main_sibling_agent = Agent(
    FunctionModel(t._sibling_model),
    name='background_tools_temporal_sibling_agent',
    toolsets=[
        FunctionToolset(tools=[t.research], id='background-tools', metadata={'background': True}),
        FunctionToolset(tools=[t.lookup], id='foreground-tools'),
    ],
    capabilities=[MainBackgroundTools(), _durability()],
)


@workflow.defn(name='BackgroundToolsWorkflow')
class MainBackgroundToolsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await _main_agent.run(prompt)
        return str(result.output)


@workflow.defn(name='BackgroundToolsSiblingWorkflow')
class MainBackgroundToolsSiblingWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[list[str]]:
        result = await _main_sibling_agent.run(prompt)
        return [[type(part).__name__ for part in message.parts] for message in result.all_messages()]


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
    out: list[str] = []
    for workflow_cls, agent, workflow_id in [
        (MainBackgroundToolsWorkflow, _main_agent, 'main_background_only'),
        (MainBackgroundToolsSiblingWorkflow, _main_sibling_agent, 'main_background_with_foreground_sibling'),
    ]:
        t._research_done = asyncio.Event()
        async with Worker(
            client,
            task_queue='record-main',
            workflows=[workflow_cls],
            plugins=[AgentPlugin(agent)],
            workflow_runner=t._workflow_runner(),
            debug_mode=True,
        ):
            output = await client.execute_workflow(
                workflow_cls.run, args=['go'], id=workflow_id, task_queue='record-main'
            )
        history = await client.get_workflow_handle(workflow_id).fetch_history()
        out.append(f'HISTORY {workflow_id} OUTPUT {output!r}\n<<<JSON\n{history.to_json()}\nJSON>>>')
    pytest.fail('\n'.join(out))
