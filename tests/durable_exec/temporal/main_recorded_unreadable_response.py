"""A workflow stuck on a streamed response it couldn't read back, whose Temporal history was recorded with older code.

The activity wrote a fractional token count next to the model error, and the workflow task failed validating it.
`test_a_workflow_stuck_on_an_unreadable_streamed_response_gets_the_model_error` replays
`MAIN_RECORDED_UNREADABLE_HISTORY` with the current code. Regenerate the history only from a checkout of the code it
should stand for, with `python -m tests.durable_exec.temporal.main_recorded_unreadable_response`, and say in the
commit which commit it was recorded at.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.workflow import ActivityConfig

from pydantic_ai import Agent, AgentStreamEvent, ModelMessage, ModelSettings, RunContext
from pydantic_ai.durable_exec.temporal import TemporalDurability
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models import ModelRequestParameters, StreamedResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel

MAIN_RECORDED_UNREADABLE_HISTORY = Path(__file__).parent / 'histories' / 'main_recorded_unreadable_response.json'
MAIN_RECORDED_UNREADABLE_WORKFLOW_ID = 'main-recorded-unreadable-response'

run_errors: list[BaseException] = []
"""Each error the workflow's run ended with, which a replay reads to see what the workflow code got."""


# The model and the handler run in the activity, which a replay takes from the history, so they only run while
# recording.
async def _stream_then_fail(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:  # pragma: no cover
    yield 'partial'
    raise ModelHTTPError(503, 'fractional-usage')


class _FractionalUsageModel(FunctionModel):
    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:  # pragma: no cover
        async with super().request_stream(messages, model_settings, model_request_parameters, run_context) as stream:
            stream.usage.input_tokens = 1.5  # pyright: ignore[reportAttributeAccessIssue]
            yield stream


async def _read_events(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:  # pragma: no cover
    async for _ in events:
        pass


main_recorded_unreadable_agent = Agent(
    _FractionalUsageModel(stream_function=_stream_then_fail),
    name='temporal_main_recorded_unreadable_response',
    deps_type=type(None),
    capabilities=[
        TemporalDurability[None](
            event_stream_handler=_read_events,
            model_activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60), retry_policy=RetryPolicy(maximum_attempts=1)
            ),
        )
    ],
)


@workflow.defn
class MainRecordedUnreadableWorkflow:
    __pydantic_ai_agents__ = [main_recorded_unreadable_agent]

    @workflow.run
    async def run(self) -> str:
        try:
            return (await main_recorded_unreadable_agent.run('go')).output
        except Exception as e:
            run_errors.append(e)
            raise


async def _record() -> None:  # pragma: no cover
    from temporalio.api.enums.v1 import EventType
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Worker

    from pydantic_ai.durable_exec.temporal import PydanticAIPlugin

    async with await WorkflowEnvironment.start_local(  # pyright: ignore[reportUnknownMemberType]
        plugins=[PydanticAIPlugin()], identity='recorder'
    ) as env:
        task_queue = f'record-{uuid.uuid4()}'
        async with Worker(env.client, task_queue=task_queue, workflows=[MainRecordedUnreadableWorkflow]):
            handle = await env.client.start_workflow(
                MainRecordedUnreadableWorkflow.run,
                id=MAIN_RECORDED_UNREADABLE_WORKFLOW_ID,
                task_queue=task_queue,
            )
            while True:  # real-wait: polls the server's history, and only while recording
                history = await handle.fetch_history()
                if any(e.event_type == EventType.EVENT_TYPE_WORKFLOW_TASK_FAILED for e in history.events):
                    break
                await asyncio.sleep(0.1)
            await handle.terminate()
    # Stack traces hold the recording machine's paths, which a replay doesn't read.
    for event in history.events:
        for name in ('activity_task_failed_event_attributes', 'workflow_task_failed_event_attributes'):
            if event.HasField(name):
                failure = getattr(event, name).failure
                while failure.ByteSize():
                    failure.stack_trace = ''
                    failure = failure.cause
    MAIN_RECORDED_UNREADABLE_HISTORY.write_text(history.to_json())


if __name__ == '__main__':  # pragma: no cover
    asyncio.run(_record())
