"""`DynamicOutput` under `TemporalDurability`: authoring, placeholder activation, validation, and replay.

Not a VCR test: exercises where workspace checks, schema authoring, active-schema lookup, and
module-source loading execute under a real sandboxed Temporal worker, and verifies that recorded
workflow histories replay deterministically even after the generated files are removed from disk.
"""

from __future__ import annotations

import importlib.util
import shutil
from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path

import anyio.to_thread
import pytest
from pydantic import BaseModel

try:
    from temporalio import workflow
    from temporalio.client import Client
    from temporalio.common import RetryPolicy
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Replayer, Worker
    from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions
    from temporalio.workflow import ActivityConfig

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin, TemporalDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('temporalio not installed', allow_module_level=True)

if (
    importlib.util.find_spec('datamodel_code_generator') is None or importlib.util.find_spec('jsonschema') is None
):  # pragma: lax no cover
    pytest.skip('datamodel-code-generator and jsonschema not installed', allow_module_level=True)

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.dynamic_output import DynamicOutput, OutputModelStore
from tests.harness._temporal import ignore_source_reads_left_open
from tests.temporal_utils import temporal_dev_server_cache_dir

pytestmark = [
    pytest.mark.temporal,
    pytest.mark.xdist_group(name='harness-temporal-dynamic-output'),
    ignore_source_reads_left_open,
]

TEMPORAL_PORT = 7274  # avoid conflict with the other Temporal suites
TASK_QUEUE = 'pydantic-ai-harness-dynamic-output-queue'
BASE_ACTIVITY_CONFIG = ActivityConfig(
    start_to_close_timeout=timedelta(seconds=60),
    retry_policy=RetryPolicy(maximum_attempts=1),
)
# See tests/harness/spend_limits/test_temporal.py for why these modules pass through.
_RESTRICTIONS = SandboxRestrictions.default.with_passthrough_modules('coverage', 'annotated_types')

_GRADING_SCHEMA: dict[str, object] = {
    'title': 'Grading',
    'description': 'Grade for a student submission.',
    'type': 'object',
    'properties': {
        'studentName': {'type': 'string'},
        'grade': {'type': 'integer', 'minimum': 1, 'maximum': 10},
    },
    'required': ['studentName', 'grade'],
}


def _author_and_submit(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    step = sum(isinstance(m, ModelResponse) for m in messages)
    if step == 0:
        assert info.output_tools == []
        return ModelResponse(
            parts=[ToolCallPart('author_output_schema', {'name': 'Grading', 'json_schema': _GRADING_SCHEMA})]
        )
    assert len(info.output_tools) == 1
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'student_name': 'Ada', 'grade': 9})])


def _deactivate_active(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    step = sum(isinstance(m, ModelResponse) for m in messages)
    if step == 0:
        assert len(info.output_tools) == 1
        return ModelResponse(parts=[ToolCallPart('deactivate_output_schema', {'name': 'Grading'})])
    returns = [part.content for msg in messages for part in msg.parts if isinstance(part, ToolReturnPart)]
    assert 'deactivated' in str(returns[-1])
    assert info.output_tools == []
    return ModelResponse(parts=[TextPart('deactivated-ok')])


_STORE_DIR = Path('.dynamic_output_temporal_test')
_DYNAMIC_OUTPUT = DynamicOutput[None](_STORE_DIR)

author_and_output_agent = Agent(
    FunctionModel(_author_and_submit),
    name='dynamic_output_author_and_submit',
    deps_type=type(None),
    output_type=_DYNAMIC_OUTPUT.placeholder_output_type(),
    capabilities=[
        LocalWorkspace[None]('.'),
        _DYNAMIC_OUTPUT,
        TemporalDurability[None](activity_config=BASE_ACTIVITY_CONFIG),
    ],
)

deactivate_agent = Agent(
    FunctionModel(_deactivate_active),
    name='dynamic_output_deactivate',
    deps_type=type(None),
    output_type=[str, _DYNAMIC_OUTPUT.placeholder_output_type()],
    capabilities=[
        LocalWorkspace[None]('.'),
        _DYNAMIC_OUTPUT,
        TemporalDurability[None](activity_config=BASE_ACTIVITY_CONFIG),
    ],
)

lower_authority_agent = Agent(
    TestModel(),
    name='dynamic_output_lower_authority',
    deps_type=type(None),
    capabilities=[
        LocalWorkspace[None]('.', authority={str(_STORE_DIR): 'none'}),
        DynamicOutput[None](_STORE_DIR),
        TemporalDurability[None](activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class DynamicOutputWorkflow:
    @workflow.run
    async def run(self, mode: str) -> str:
        try:
            if mode == 'author_and_submit':
                result = await author_and_output_agent.run('Grade Ada')
                assert isinstance(result.output, BaseModel)
                data = result.output.model_dump()
                return f'{type(result.output).__name__}:{data["student_name"]}:{data["grade"]}'
            if mode == 'deactivate':
                result = await deactivate_agent.run('Deactivate Grading')
                assert isinstance(result.output, str)
                return result.output
            return (await lower_authority_agent.run('go')).output
        except UserError as exc:
            return str(exc)


@pytest.fixture(scope='module')
async def client() -> AsyncIterator[Client]:
    shutil.rmtree(_STORE_DIR, ignore_errors=True)
    try:
        async with await WorkflowEnvironment.start_local(  # pyright: ignore[reportUnknownMemberType]
            port=TEMPORAL_PORT,
            dev_server_extra_args=['--dynamic-config-value', 'frontend.enableServerVersionCheck=false'],
            download_dest_dir=temporal_dev_server_cache_dir(),
        ):
            yield await Client.connect(f'localhost:{TEMPORAL_PORT}', plugins=[PydanticAIPlugin()])
    finally:
        shutil.rmtree(_STORE_DIR, ignore_errors=True)


@pytest.mark.moves_cache_prefix(
    reason='DynamicOutput activates the authored output tool mid-run via prepare_output_tools'
)
async def test_author_placeholder_output_and_replay_in_sandboxed_temporal_worker(client: Client) -> None:
    runner = SandboxedWorkflowRunner(restrictions=_RESTRICTIONS)
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DynamicOutputWorkflow],
        plugins=[
            AgentPlugin(author_and_output_agent),
            AgentPlugin(deactivate_agent),
            AgentPlugin(lower_authority_agent),
        ],
        workflow_runner=runner,
    ):
        handle = await client.start_workflow(
            DynamicOutputWorkflow.run,
            'author_and_submit',
            id='test_dynamic_output_author_and_submit',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == 'Grading:Ada:9'
        history = await handle.fetch_history()

        deactivate_handle = await client.start_workflow(
            DynamicOutputWorkflow.run,
            'deactivate',
            id='test_dynamic_output_deactivate',
            task_queue=TASK_QUEUE,
        )
        assert await deactivate_handle.result() == 'deactivated-ok'
        deactivate_history = await deactivate_handle.fetch_history()
        store = OutputModelStore(_STORE_DIR)
        assert await anyio.to_thread.run_sync(store.active_record) is None
        assert [(r.name, r.status) for r in await anyio.to_thread.run_sync(store.list_all)] == [('grading', 'inactive')]

        refusal = await client.execute_workflow(
            DynamicOutputWorkflow.run,
            'lower_authority',
            id='test_dynamic_output_lower_authority',
            task_queue=TASK_QUEUE,
        )
        assert "has `'none'` authority" in refusal

    # Replay must reconstruct the authored model and deactivation purely from recorded history with disk files gone.
    shutil.rmtree(_STORE_DIR, ignore_errors=True)
    replayer = Replayer(
        workflows=[DynamicOutputWorkflow],
        plugins=[PydanticAIPlugin(), AgentPlugin(author_and_output_agent), AgentPlugin(deactivate_agent)],
        workflow_runner=runner,
    )
    replay = await replayer.replay_workflow(history, raise_on_replay_failure=False)
    assert replay.replay_failure is None
    deactivate_replay = await replayer.replay_workflow(deactivate_history, raise_on_replay_failure=False)
    assert deactivate_replay.replay_failure is None
