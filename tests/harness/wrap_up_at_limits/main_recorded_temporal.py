"""Workflows and agents behind the histories in `histories/`, which `test_temporal.py` replays on the current code.

The histories were recorded on `main`, before `WrapUpAtLimits` counted the calls of a run's largest step in its
`tool_calls_limit` reserve. To record them again, run this module from a checkout of that code:
`python -m tests.harness.wrap_up_at_limits.main_recorded_temporal`.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable, AsyncIterator
from datetime import timedelta
from pathlib import Path

from temporalio import activity, workflow

from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.durable_exec.temporal import TemporalDurability
from pydantic_ai.messages import (
    AgentStreamEvent,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.wrap_up_at_limits import WrapUpAtLimits, wrapped_up_by

HISTORIES = Path(__file__).parent / 'histories'
EVENT_STREAM_HANDLER_ID = 'main_recorded_event_stream_handler'
BRANCH_ON_WRAP_UP_ID = 'main_recorded_branch_on_wrap_up'


def _next_tool(messages: list[ModelMessage]) -> str | None:  # pragma: no cover
    returned = sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
    return ('delegate', 'look_up', None)[returned]


# The model, the tool and the handler run in activities, which a replay takes from the history, so they only run
# while recording.
def _model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
    tool = _next_tool(messages)
    return ModelResponse(parts=[TextPart('done') if tool is None else ToolCallPart(tool, '{}', tool_call_id=tool)])


async def _stream_model(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:  # pragma: no cover
    tool = _next_tool(messages)
    yield 'done' if tool is None else {0: DeltaToolCall(tool, '{}', tool_call_id=tool)}


def look_up() -> str:  # pragma: no cover
    return 'notes'


async def _helper_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1:
        return ModelResponse(parts=[TextPart('notes')])
    return ModelResponse(parts=[ToolCallPart('fetch', {'topic': topic}, tool_call_id=topic) for topic in ('a', 'b')])


def fetch(topic: str) -> str:
    return f'notes on {topic}'


helper = Agent(FunctionModel(_helper_model), tools=[fetch])


async def delegate(ctx: RunContext[object]) -> str:
    return (await helper.run('Research', usage=ctx.usage)).output


async def _handle_events(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:  # pragma: no cover
    async for _ in events:
        pass


# `delegate` runs in workflow code and counts three calls from a batch of one.
event_stream_handler_agent = Agent(
    FunctionModel(_model, stream_function=_stream_model),
    name=EVENT_STREAM_HANDLER_ID,
    tools=[look_up, Tool(delegate, metadata={'temporal': False})],
    capabilities=[WrapUpAtLimits(), TemporalDurability(event_stream_handler=_handle_events)],
)
branch_on_wrap_up_agent = Agent(
    FunctionModel(_model),
    name=BRANCH_ON_WRAP_UP_ID,
    tools=[look_up, Tool(delegate, metadata={'temporal': False})],
    capabilities=[WrapUpAtLimits(), TemporalDurability()],
)


@activity.defn
async def note_wrap_up() -> None:  # pragma: no cover
    """Never runs on `main`, whose run isn't wrapped up."""


@workflow.defn
class EventStreamHandlerWorkflow:
    @workflow.run
    async def run(self) -> str:
        result = await event_stream_handler_agent.run('Research', usage_limits=UsageLimits(tool_calls_limit=5))
        return result.output


@workflow.defn
class BranchOnWrapUpWorkflow:
    @workflow.run
    async def run(self) -> str:
        result = await branch_on_wrap_up_agent.run('Research', usage_limits=UsageLimits(tool_calls_limit=5))
        if wrapped_up_by(result.new_messages()) is not None:  # pragma: no branch
            await workflow.execute_activity(
                note_wrap_up, start_to_close_timeout=timedelta(seconds=30)
            )  # pragma: no cover
        return result.output


async def _record() -> None:  # pragma: no cover
    """Run each workflow to completion on a local dev server and write its history."""
    from temporalio.client import Client
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import UnsandboxedWorkflowRunner, Worker

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin
    from tests._timeouts import READINESS_WAIT_TIMEOUT
    from tests.temporal_utils import temporal_dev_server_cache_dir

    # In place of the default `<pid>@<host>`.
    identity = 'record-durable-histories'
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(
            env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()], identity=identity
        )
        async with Worker(
            client,
            task_queue='wrap-up-main-recorded',
            workflows=[EventStreamHandlerWorkflow, BranchOnWrapUpWorkflow],
            activities=[note_wrap_up],
            plugins=[AgentPlugin(event_stream_handler_agent), AgentPlugin(branch_on_wrap_up_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
            identity=identity,
        ):
            for workflow_id, workflow_cls in (
                (EVENT_STREAM_HANDLER_ID, EventStreamHandlerWorkflow),
                (BRANCH_ON_WRAP_UP_ID, BranchOnWrapUpWorkflow),
            ):
                handle = await client.start_workflow(
                    workflow_cls.run,
                    id=workflow_id,
                    task_queue='wrap-up-main-recorded',
                    execution_timeout=timedelta(seconds=READINESS_WAIT_TIMEOUT),
                )
                print(await handle.result())
                HISTORIES.mkdir(exist_ok=True)
                (HISTORIES / f'{workflow_id}.json').write_text((await handle.fetch_history()).to_json() + '\n')


if __name__ == '__main__':  # pragma: no cover
    asyncio.run(_record())
