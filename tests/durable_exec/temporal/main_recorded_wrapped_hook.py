"""A durable hook behind a `WrapperCapability`, whose Temporal history was recorded with an earlier release's code.

That code ran the hook inline in the workflow, where the current code dispatches it to an activity in workflows
started after the change. `test_a_wrapped_hook_recorded_inline_replays` replays `MAIN_RECORDED_WRAPPED_HOOK_HISTORY`
with the current code, so a run in flight across the upgrade that the change would break shows up as a
non-determinism error. Regenerate the history only from a checkout of the code it should stand for, with
`python -m tests.durable_exec.temporal.main_recorded_wrapped_hook`, and say in the commit which commit it was
recorded at.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import timedelta
from pathlib import Path

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.workflow import ActivityConfig

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapperCapability, durable_operation
from pydantic_ai.durable_exec.temporal import TemporalDurability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel

MAIN_RECORDED_WRAPPED_HOOK_HISTORY = Path(__file__).parent / 'histories' / 'main_recorded_wrapped_hook.json'
MAIN_RECORDED_WRAPPED_HOOK_WORKFLOW_ID = 'main-recorded-wrapped-hook'


class HouseStyleReminder(AbstractCapability[None]):
    """Reminds the model of the house style before each request, as a durable operation."""

    id = 'house_style_reminder'

    @durable_operation('before_model_request')
    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        ctx.enqueue('Remember the house style.')
        return request_context


def _count_prompts(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    prompts = [part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart)]
    return ModelResponse(parts=[TextPart(f'read {len(prompts)} prompts')])


main_recorded_wrapped_hook_agent = Agent(
    FunctionModel(_count_prompts),
    name='temporal_main_recorded_wrapped_hook',
    deps_type=type(None),
    capabilities=[
        WrapperCapability[None](HouseStyleReminder()),
        TemporalDurability[None](
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60), retry_policy=RetryPolicy(maximum_attempts=1)
            )
        ),
    ],
)


@workflow.defn
class MainRecordedWrappedHookWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await main_recorded_wrapped_hook_agent.run(prompt)).output


async def _record() -> None:  # pragma: no cover
    """Run the workflow to completion on a time-skipping test server and write its history."""
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import UnsandboxedWorkflowRunner, Worker

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin
    from tests.temporal_utils import temporal_dev_server_cache_dir

    async with await WorkflowEnvironment.start_time_skipping(
        plugins=[PydanticAIPlugin()], download_dest_dir=temporal_dev_server_cache_dir()
    ) as env:
        task_queue = f'main-recorded-wrapped-hook-{uuid.uuid4()}'
        async with Worker(
            env.client,
            task_queue=task_queue,
            workflows=[MainRecordedWrappedHookWorkflow],
            plugins=[AgentPlugin(main_recorded_wrapped_hook_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            handle = await env.client.start_workflow(
                MainRecordedWrappedHookWorkflow.run,
                args=['Write the release notes'],
                id=MAIN_RECORDED_WRAPPED_HOOK_WORKFLOW_ID,
                task_queue=task_queue,
            )
            print(await handle.result())
            history = await handle.fetch_history()
    MAIN_RECORDED_WRAPPED_HOOK_HISTORY.parent.mkdir(exist_ok=True)
    MAIN_RECORDED_WRAPPED_HOOK_HISTORY.write_text(history.to_json() + '\n')


if __name__ == '__main__':  # pragma: no cover
    asyncio.run(_record())
