"""A model error crosses the activity boundary with what its stream produced, whatever that response holds."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import sys
import uuid
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import timedelta
from typing import Any

import pytest

try:
    from temporalio import workflow
    from temporalio.client import Client, WorkflowHistory
    from temporalio.common import RetryPolicy
    from temporalio.contrib.pydantic import pydantic_data_converter
    from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker
    from temporalio.workflow import ActivityConfig

    from pydantic_ai.durable_exec.temporal import TemporalDurability

    from .main_recorded_unreadable_response import (
        MAIN_RECORDED_UNREADABLE_HISTORY,
        MAIN_RECORDED_UNREADABLE_WORKFLOW_ID,
        MainRecordedUnreadableWorkflow,
        run_errors,
    )
except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)

if sys.version_info >= (3, 14):  # pragma: lax no cover
    pytest.skip(
        'temporalio sandbox is incompatible with Python 3.14: '
        'sandbox module state accumulates across validation cycles causing import failures after ~22 workflows '
        '(remove when https://github.com/temporalio/sdk-python/issues/1326 closes)',
        allow_module_level=True,
    )

from pydantic_ai import Agent, AgentStreamEvent, ModelMessage, ModelSettings, RunContext, TextPart
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models import ModelRequestParameters, StreamedResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel

pytestmark = [pytest.mark.xdist_group(name='temporal-streamed-response')]


class _UnusableResponseModel(FunctionModel):
    """A model whose stream reports a value its response can't carry across the boundary."""

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        async with super().request_stream(messages, model_settings, model_request_parameters, run_context) as stream:
            if self.model_name == 'unwritable':
                stream.provider_details = {'a': object()}
            elif self.model_name == 'no_usable_part':
                get = stream.get
                part = TextPart('partial', provider_details={'a': object()})
                stream.get = lambda: replace(get(), parts=[part])
            else:
                stream.usage.input_tokens = 1.5  # pyright: ignore[reportAttributeAccessIssue]
            yield stream


async def _stream_then_fail(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'partial'
    raise ModelHTTPError(503, 'broken')


async def _fallback_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'from the fallback'  # pragma: no cover


async def _read_events(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in events:
        pass


_fallback = FunctionModel(stream_function=_fallback_stream, model_name='fallback')
_agents = {
    name: Agent(
        _UnusableResponseModel(stream_function=_stream_then_fail, model_name=name),
        name=f'temporal_{name}_streamed_response',
        deps_type=type(None),
        capabilities=[
            ModelFallback(_fallback),
            TemporalDurability[None](
                models={'fallback': _fallback},
                event_stream_handler=_read_events,
                model_activity_config=ActivityConfig(
                    start_to_close_timeout=timedelta(seconds=60), retry_policy=RetryPolicy(maximum_attempts=1)
                ),
            ),
        ],
    )
    for name in ('unwritable', 'unreadable', 'no_usable_part')
}


@workflow.defn
class StreamedResponseWorkflow:
    __pydantic_ai_agents__ = list(_agents.values())

    @workflow.run
    async def run(self, name: str) -> str:
        try:
            return (await _agents[name].run('go')).output
        except ModelHTTPError as e:
            return f'{e.status_code}'


@pytest.mark.parametrize('name', ['unwritable', 'unreadable', 'no_usable_part'])
@pytest.mark.filterwarnings('ignore:Pydantic serializer warnings')
async def test_the_workflow_gets_the_model_error_and_does_not_fall_back(client: Client, name: str) -> None:
    task_queue = f'streamed-response-{uuid.uuid4()}'
    async with Worker(
        client, task_queue=task_queue, workflows=[StreamedResponseWorkflow], workflow_runner=UnsandboxedWorkflowRunner()
    ):
        output = await client.execute_workflow(
            StreamedResponseWorkflow.run,
            name,
            id=f'streamed-response-{uuid.uuid4()}',
            task_queue=task_queue,
            execution_timeout=timedelta(seconds=30),
        )

    assert output == '503'


async def test_a_workflow_stuck_on_an_unreadable_streamed_response_gets_the_model_error() -> None:
    run_errors.clear()
    history = WorkflowHistory.from_json(
        MAIN_RECORDED_UNREADABLE_WORKFLOW_ID, MAIN_RECORDED_UNREADABLE_HISTORY.read_text()
    )

    [failed] = [e for e in history.events if e.HasField('activity_task_failed_event_attributes')]
    payloads = failed.activity_task_failed_event_attributes.failure.application_failure_info.details.payloads
    [detail] = pydantic_data_converter.payload_converter.from_payloads(payloads)
    assert detail['pydantic_ai_streamed_before_failing']['usage']['input_tokens'] == 1.5

    await Replayer(
        workflows=[MainRecordedUnreadableWorkflow],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)

    assert [(type(e), str(e)) for e in run_errors] == [
        (ModelHTTPError, 'status_code: 503, model_name: fractional-usage, body: None')
    ]
