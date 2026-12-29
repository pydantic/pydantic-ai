"""A Code Mode snippet that calls a `sequential` tool without `await`, whose Temporal history was recorded on `main`.

While `sequential` tools were rendered as `def`, the snippet `double(n=3)` ran the tool at the call.
`test_history_recorded_before_async_sequential_tools_replays_on_the_old_rendering` in `test_temporal.py` replays
`MAIN_RECORDED_SEQUENTIAL_CALL_HISTORY` with the current code, so a workflow recorded then still replays.
Regenerate the history only from a checkout of the code it should stand for, with
`python -m tests.harness.code_mode.main_recorded_temporal_sequential_call`, and say in the commit which commit it was recorded
at. This one was recorded on `main` at 2b20c9307237886a9174f199ddb8c7bdcd21db65. Its `data` fields were then made
URL-safe base64 (`+` to `-`, `/` to `_`), as `WorkflowHistory.from_json` warns on the standard alphabet.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.workflow import ActivityConfig

from pydantic_ai import Agent, Tool
from pydantic_ai.durable_exec.temporal import TemporalDurability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets.function import FunctionToolset
from pydantic_ai_harness import CodeMode

MAIN_RECORDED_SEQUENTIAL_CALL_HISTORY = Path(__file__).parent / 'histories' / 'main_recorded_sequential_call.json'
MAIN_RECORDED_SEQUENTIAL_CALL_WORKFLOW_ID = 'main-recorded-sequential-call'


# The model and the tool run in activities, which a replay takes from the history, so they only run while recording.
def _double_three(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
    returned = [part.content for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if not returned:
        return ModelResponse(parts=[ToolCallPart('run_code', {'code': 'double(n=3)'}, tool_call_id='call-1')])
    return ModelResponse(parts=[TextPart(str(returned[0]))])


def double(n: int) -> int:  # pragma: no cover
    """Double a number."""
    return n * 2


main_recorded_sequential_call_agent = Agent(
    FunctionModel(_double_three),
    name='code_mode_temporal_main_recorded_sequential_agent',
    toolsets=[FunctionToolset(tools=[Tool(double, sequential=True)], id='math')],
    capabilities=[
        CodeMode(),
        TemporalDurability(
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60), retry_policy=RetryPolicy(maximum_attempts=1)
            )
        ),
    ],
)


@workflow.defn
class MainRecordedSequentialCallWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await main_recorded_sequential_call_agent.run(prompt)).output


async def _record() -> None:  # pragma: no cover
    """Run the workflow to completion on a local dev server and write its history."""
    from temporalio.client import Client
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import UnsandboxedWorkflowRunner, Worker

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin
    from tests._timeouts import READINESS_WAIT_TIMEOUT
    from tests.temporal_utils import temporal_dev_server_cache_dir

    # `tests.harness.record_durable_histories.IDENTITY`, in place of the default `<pid>@<host>`; not imported, as that
    # module builds every capability case.
    identity = 'record-durable-histories'
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(
            env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()], identity=identity
        )
        async with Worker(
            client,
            task_queue=MAIN_RECORDED_SEQUENTIAL_CALL_WORKFLOW_ID,
            workflows=[MainRecordedSequentialCallWorkflow],
            plugins=[AgentPlugin(main_recorded_sequential_call_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
            identity=identity,
        ):
            print(
                await client.execute_workflow(
                    MainRecordedSequentialCallWorkflow.run,
                    'Double 3',
                    id=MAIN_RECORDED_SEQUENTIAL_CALL_WORKFLOW_ID,
                    task_queue=MAIN_RECORDED_SEQUENTIAL_CALL_WORKFLOW_ID,
                    execution_timeout=timedelta(seconds=READINESS_WAIT_TIMEOUT),
                )
            )
            history = await client.get_workflow_handle(MAIN_RECORDED_SEQUENTIAL_CALL_WORKFLOW_ID).fetch_history()
    MAIN_RECORDED_SEQUENTIAL_CALL_HISTORY.parent.mkdir(exist_ok=True)
    MAIN_RECORDED_SEQUENTIAL_CALL_HISTORY.write_text(history.to_json() + '\n')


def main() -> None:  # pragma: no cover
    asyncio.run(_record())


if __name__ == '__main__':  # pragma: no cover
    main()
