"""A token-handler wait beside in-flight work, whose Temporal history was recorded with an earlier release's code.

`test_a_wait_recorded_before_the_handler_chain_became_a_task_replays` replays `MAIN_RECORDED_WAIT_HISTORY` with the
current code, so a change to the order of the commands a waiting run issues shows up as a non-determinism error.
Regenerate the history only from a checkout of the code it should stand for, with
`python -m tests.durable_exec.temporal.main_recorded_wait`, and say in the commit which commit it was recorded at.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.workflow import ActivityConfig

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, HandleDeferredToolCalls
from pydantic_ai.durable_exec.temporal import TemporalDurability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import DeferredToolRequests

MAIN_RECORDED_WAIT_HISTORY = Path(__file__).parent / 'histories' / 'main_recorded_wait.json'
MAIN_RECORDED_WAIT_WORKFLOW_ID = 'main-recorded-wait'

tokens: list[str] = []
"""Each token the handler hands on, for the recorder to resolve as the approver would."""
token_handed_on = asyncio.Event()


# The model, the handler and the tool run in activities, which a replay takes from the history, so they only run
# while recording.
def _delete_then_report(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
    returned = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if not returned:
        return ModelResponse(parts=[ToolCallPart('delete', {'path': 'a.txt'}, tool_call_id='call-1')])
    prompts = [part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart)]
    background = ' and the background result' if 'background result' in prompts else ''
    return ModelResponse(parts=[TextPart(f'{returned[0].outcome}: {returned[0].content}{background}')])


async def _hand_on(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:  # pragma: no cover
    tokens.append(token)
    token_handed_on.set()


def _delete(path: str) -> str:  # pragma: no cover
    return f'deleted {path}'


@dataclass
class _StartsBackgroundWork(AbstractCapability[None]):
    """Starts `'drain'` work in workflow code that queues a result while the run waits for the handler's answer."""

    async def before_run(self, ctx: RunContext[None]) -> None:
        async def report_later() -> None:
            await workflow.sleep(timedelta(hours=1))
            ctx.enqueue('background result')

        ctx.in_flight.start(report_later, kind='test', name='reports later', id='background-work')


main_recorded_wait_agent = Agent(
    FunctionModel(_delete_then_report),
    name='temporal_main_recorded_wait',
    deps_type=type(None),
    capabilities=[
        _StartsBackgroundWork(),
        TemporalDurability[None](
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60), retry_policy=RetryPolicy(maximum_attempts=1)
            )
        ),
        HandleDeferredToolCalls[None](_hand_on, timeout=timedelta(days=30)),
    ],
)
main_recorded_wait_agent.tool_plain(name='delete', requires_approval=True)(_delete)


@workflow.defn
class MainRecordedWaitWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await main_recorded_wait_agent.run(prompt)).output


async def _record() -> None:  # pragma: no cover
    """Run the workflow to completion on a time-skipping test server and write its history."""
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import UnsandboxedWorkflowRunner, Worker

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin, resolve_external_event
    from tests.temporal_utils import temporal_dev_server_cache_dir

    async with await WorkflowEnvironment.start_time_skipping(
        plugins=[PydanticAIPlugin()], download_dest_dir=temporal_dev_server_cache_dir()
    ) as env:
        task_queue = f'main-recorded-wait-{uuid.uuid4()}'
        async with Worker(
            env.client,
            task_queue=task_queue,
            workflows=[MainRecordedWaitWorkflow],
            plugins=[AgentPlugin(main_recorded_wait_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            handle = await env.client.start_workflow(
                MainRecordedWaitWorkflow.run,
                args=['clean up'],
                id=MAIN_RECORDED_WAIT_WORKFLOW_ID,
                task_queue=task_queue,
            )
            await token_handed_on.wait()
            await resolve_external_event(env.client, tokens[0], {'approvals': {'call-1': True}})
            print(await handle.result())
            history = await handle.fetch_history()
    MAIN_RECORDED_WAIT_HISTORY.parent.mkdir(exist_ok=True)
    MAIN_RECORDED_WAIT_HISTORY.write_text(history.to_json())


if __name__ == '__main__':  # pragma: no cover
    asyncio.run(_record())
