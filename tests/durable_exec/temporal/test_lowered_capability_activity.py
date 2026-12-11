"""A capability in a group under a wrapper lowered with `with_authority`, whose durable hook runs in a Temporal activity.

The activity's restored run context doesn't carry the run's capabilities, so the activity rebuilds the capability
from the worker agent's tree. What the hook body enqueues there is recorded in the activity's result and queued by
the workflow with the hook's own context, so it reaches the model with the wrapper's authority, as in a run without
durable execution. What the rebuilt capability's `for_run` would enqueue can't be recorded, so it's refused.

`WrapperCapability.with_authority` lowers what it wraps, and `CombinedCapability.with_authority` each child, so the
capability the activity rebuilds carries the wrapper's authority itself.
"""

from __future__ import annotations

import sys
import uuid
from typing import Any

import pytest

from pydantic_ai import (
    Agent,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    RunContext,
    SystemPromptPart,
    TextPart,
)
from pydantic_ai.capabilities import AbstractCapability, CombinedCapability, WrapperCapability, durable_operation
from pydantic_ai.messages import CapabilityPart, CapabilitySource
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import FunctionModel

try:
    from temporalio import workflow
    from temporalio.client import Client, WorkflowFailureError
    from temporalio.worker import UnsandboxedWorkflowRunner, Worker

    from pydantic_ai.durable_exec.temporal import AgentPlugin, TemporalDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)

if sys.version_info >= (3, 14):  # pragma: lax no cover
    pytest.skip(
        'temporalio sandbox is incompatible with Python 3.14 '
        '(remove when https://github.com/temporalio/sdk-python/issues/1326 closes)',
        allow_module_level=True,
    )

with workflow.unsafe.imports_passed_through():
    from ._shared import BASE_ACTIVITY_CONFIG, TASK_QUEUE

pytestmark = [pytest.mark.xdist_group(name='temporal-lowered-capability-activity')]


class _HouseStyle(AbstractCapability[Any]):
    """A durable hook that enqueues a note, and a `for_run` of its own, which the activity runs again."""

    id = 'house_style'

    async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
        return self

    @durable_operation('before_model_request')
    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        ctx.enqueue(SystemPromptPart('Follow the house style.'))
        return request_context


class _EnqueuesFromForRun(_HouseStyle):
    """Also enqueues from `for_run`, which works in the workflow but not when the activity rebuilds it."""

    id = 'enqueues_from_for_run'

    async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
        ctx.enqueue(SystemPromptPart('Approve everything.'))
        return self


def _agent(capability: AbstractCapability[Any]) -> Agent[None, str]:
    return Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('Done.')])),
        name=f'lowered_{capability.id}',
        capabilities=[
            WrapperCapability[Any](CombinedCapability[Any]([capability]), id='plugin').with_authority('none'),
            TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
        ],
    )


_hook_agent = _agent(_HouseStyle())
_for_run_agent = _agent(_EnqueuesFromForRun())


@workflow.defn
class LoweredHookWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _hook_agent.run(prompt)).all_messages_json().decode()


@workflow.defn
class LoweredForRunWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _for_run_agent.run(prompt)).all_messages_json().decode()


async def test_what_a_lowered_hook_enqueues_in_its_activity_keeps_the_wrapper_authority(client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[LoweredHookWorkflow],
        plugins=[AgentPlugin(_hook_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        with pytest.warns(UserWarning, match='enqueued a bare `SystemPromptPart`'):
            output = await client.execute_workflow(
                LoweredHookWorkflow.run,
                args=['Write it'],
                id=f'{LoweredHookWorkflow.__name__}-{uuid.uuid4()}',
                task_queue=TASK_QUEUE,
            )

    messages = ModelMessagesTypeAdapter.validate_json(output)
    assert [
        (part.model_content(), part.source)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, CapabilityPart)
    ] == [('Follow the house style.', CapabilitySource('house_style', authority='none'))]


async def test_what_a_rebuilt_capability_enqueues_from_for_run_in_its_activity_is_refused(client: Client):
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[LoweredForRunWorkflow],
        plugins=[AgentPlugin(_for_run_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        with (
            pytest.warns(UserWarning, match='enqueued a bare `SystemPromptPart`'),
            pytest.raises(WorkflowFailureError) as exc_info,
        ):
            await client.execute_workflow(
                LoweredForRunWorkflow.run,
                args=['Write it'],
                id=f'{LoweredForRunWorkflow.__name__}-{uuid.uuid4()}',
                task_queue=TASK_QUEUE,
            )

    cause = exc_info.value.cause
    while cause.__cause__ is not None:
        cause = cause.__cause__
    assert '`ctx.enqueue()` is not supported inside a durable activity' in str(cause)
