"""`AbstractAgent.run_ephemeral()` under `TemporalDurability`: activity context propagation and workflow replay.

In a module of its own: a Temporal workflow imports its module again in the sandbox for every run.
"""

from __future__ import annotations

import sys
from datetime import timedelta

import pytest

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

try:
    from temporalio import activity, workflow
    from temporalio.client import Client
    from temporalio.worker import Replayer, Worker

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin, TemporalDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)

if sys.version_info >= (3, 14):  # pragma: lax no cover
    pytest.skip(
        'temporalio sandbox is incompatible with Python 3.14: '
        'sandbox module state accumulates across validation cycles causing import failures after ~22 workflows '
        '(remove when https://github.com/temporalio/sdk-python/issues/1326 closes)',
        allow_module_level=True,
    )

from ._shared import BASE_ACTIVITY_CONFIG, TASK_QUEUE

pytestmark = [pytest.mark.xdist_group(name='temporal-ephemeral')]


def _model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    last = messages[-1]
    if isinstance(last, ModelRequest):
        for part in last.parts:
            if isinstance(part, ToolReturnPart):
                prefix = 'durable' if part.tool_call_id == 'c-durable' else 'side'
                return ModelResponse(parts=[TextPart(f'{prefix}:{part.content}')])
        if isinstance(last.parts[0], UserPromptPart):
            if last.parts[0].content == 'Durable turn':
                return ModelResponse(parts=[ToolCallPart('read_item', {}, tool_call_id='c-durable')])
            if last.parts[0].content == 'Side check':
                assert [t.name for t in info.function_tools] == ['read_item']
                return ModelResponse(parts=[ToolCallPart('read_item', {}, tool_call_id='c-side')])
            if last.parts[0].content == 'Standalone check':
                assert (info.model_settings or {}).get('tool_choice') == 'none'
                return ModelResponse(parts=[TextPart('standalone-ok')])
    return ModelResponse(parts=[TextPart('unexpected')])  # pragma: no cover


_agent: Agent[None, str] = Agent(
    FunctionModel(_model_fn, model_name='m'),
    name='temporal_ephemeral',
    deps_type=type(None),
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@_agent.tool
async def read_item(ctx: RunContext[None]) -> str:
    assert activity.in_activity()
    turn = ctx.ephemeral_turn
    return f'{turn is not None}:{turn.grounding_conversation_id if turn else None}'


@_agent.tool_plain
def write_item() -> str:
    return 'wrote'  # pragma: no cover


@workflow.defn
class EphemeralWorkflow:
    @workflow.run
    async def run(self) -> tuple[str, str, str, str, str, str, str]:
        turn1 = await _agent.run('Durable turn')
        side_grounded = await _agent.run_ephemeral(
            'Side check',
            conversation=turn1.conversation,
            tools=['read_item'],
            record_summary=True,
        )
        assert len(side_grounded.new_messages()) == 1
        assert side_grounded.conversation.conversation_id == turn1.conversation.conversation_id

        side_standalone = await _agent.run_ephemeral('Standalone check', record_summary=lambda _: 'Host note')
        assert len(side_standalone.new_messages()) == 1
        note = side_standalone.new_messages()[0]
        assert note.timestamp is not None

        return (
            turn1.output,
            side_grounded.output,
            turn1.conversation.conversation_id,
            side_standalone.run_id,
            side_standalone.side_conversation_id,
            side_standalone.conversation.conversation_id,
            note.timestamp.isoformat(),
        )


@pytest.mark.moves_cache_prefix(reason="tests `tools=['read_item']` narrowing tools on a grounded ephemeral turn")
async def test_temporal_durability_run_ephemeral_propagates_context_and_replays(client: Client) -> None:
    """`run_ephemeral()` under `TemporalDurability` carries `ctx.ephemeral_turn` across activities and replays cleanly."""
    async with Worker(client, task_queue=TASK_QUEUE, workflows=[EphemeralWorkflow], plugins=[AgentPlugin(_agent)]):
        handle = await client.start_workflow(
            EphemeralWorkflow.run,
            id=EphemeralWorkflow.__name__,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=30),
        )
        durable_out, side_out, turn1_cid, run_id, side_cid, durable_cid, note_ts = await handle.result()
        history = await handle.fetch_history()

    assert durable_out == 'durable:False:None'
    assert side_out == f'side:True:{turn1_cid}'
    assert side_cid != durable_cid
    assert run_id and note_ts

    await Replayer(workflows=[EphemeralWorkflow], plugins=[PydanticAIPlugin()]).replay_workflow(history)
