"""A streamed run with a side tool and an output tool, whose Temporal history was recorded with an earlier release's code.

`test_a_streamed_tool_results_history_recorded_on_main_replays` in `test_durability.py` replays
`MAIN_RECORDED_STREAMED_TOOL_RESULTS_HISTORY` with the current code, so a change to what the captured history of a
streamed run holds shows up as a non-determinism error: recorded before the streamed tool results were committed to
the run's history, the continuation re-runs the streamed calls where the commit makes it call the model instead.
Regenerate the history only from a checkout of the code it should stand for, with
`python -m tests.durable_exec.temporal.main_recorded_streamed_tool_results`, and say in the commit which commit it
was recorded at.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path

from pydantic import BaseModel
from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.workflow import ActivityConfig

from pydantic_ai import Agent, capture_run_messages
from pydantic_ai.durable_exec.temporal import TemporalDurability
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

MAIN_RECORDED_STREAMED_TOOL_RESULTS_HISTORY = (
    Path(__file__).parent / 'histories' / 'main_recorded_streamed_tool_results.json'
)
MAIN_RECORDED_STREAMED_TOOL_RESULTS_WORKFLOW_ID = 'main-recorded-streamed-tool-results'

IDENTITY = 'main-recorded-streamed-tool-results'
"""The client and worker identity the history records, in place of the default `<pid>@<host>`."""


class _StreamedOut(BaseModel):
    text: str


# The model and the tool run in activities, which a replay takes from the history, so they only run while recording.
async def _stream_function(
    messages: list[ModelMessage], _: AgentInfo
) -> AsyncIterator[DeltaToolCalls]:  # pragma: no cover
    yield {0: DeltaToolCall(name='side_step', json_args='{}', tool_call_id='call-side')}
    yield {1: DeltaToolCall(name='final_result', json_args='{"text": "done"}', tool_call_id='call-answer')}


def _function(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:  # pragma: no cover
    return ModelResponse(
        parts=[ToolCallPart(tool_name='final_result', args={'text': 'from model'}, tool_call_id='call-answer-2')]
    )


def side_step() -> str:  # pragma: no cover
    return 'side done'


main_recorded_streamed_tool_results_agent = Agent(
    FunctionModel(function=_function, stream_function=_stream_function),
    name='temporal_main_recorded_streamed_tool_results',
    deps_type=type(None),
    output_type=_StreamedOut,
    end_strategy='exhaustive',
    capabilities=[
        TemporalDurability[None](
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60), retry_policy=RetryPolicy(maximum_attempts=1)
            )
        )
    ],
)
main_recorded_streamed_tool_results_agent.tool_plain(side_step)


@workflow.defn
class MainRecordedStreamedToolResultsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        agent = main_recorded_streamed_tool_results_agent
        with capture_run_messages() as captured:
            async with agent.run_stream(prompt) as result:
                await result.get_output()
        return (await agent.run(message_history=list(captured))).output.text


async def _record() -> None:  # pragma: no cover
    """Run the workflow to completion on a time-skipping test server and write its history."""
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import UnsandboxedWorkflowRunner, Worker

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin
    from tests.temporal_utils import temporal_dev_server_cache_dir

    async with await WorkflowEnvironment.start_time_skipping(
        plugins=[PydanticAIPlugin()], download_dest_dir=temporal_dev_server_cache_dir(), identity=IDENTITY
    ) as env:
        task_queue = f'main-recorded-streamed-tool-results-{uuid.uuid4()}'
        async with Worker(
            env.client,
            task_queue=task_queue,
            workflows=[MainRecordedStreamedToolResultsWorkflow],
            plugins=[AgentPlugin(main_recorded_streamed_tool_results_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
            identity=IDENTITY,
        ):
            handle = await env.client.start_workflow(
                MainRecordedStreamedToolResultsWorkflow.run,
                args=['go'],
                id=MAIN_RECORDED_STREAMED_TOOL_RESULTS_WORKFLOW_ID,
                task_queue=task_queue,
            )
            print(await handle.result())
            history = await handle.fetch_history()
    MAIN_RECORDED_STREAMED_TOOL_RESULTS_HISTORY.parent.mkdir(exist_ok=True)
    MAIN_RECORDED_STREAMED_TOOL_RESULTS_HISTORY.write_text(history.to_json())


if __name__ == '__main__':  # pragma: no cover
    asyncio.run(_record())
