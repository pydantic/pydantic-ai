"""`AbstractAgent.run_ephemeral()` under `PrefectDurability`: context propagation and deterministic flow retry.

Not VCR tests: the behavior under test is `RunContext.ephemeral_turn`
propagation across Prefect tasks and deterministic replay of ephemeral IDs and note timestamps on flow retry.
"""

from __future__ import annotations

import pytest

from pydantic_ai import Agent, ModelMessage, ModelResponse, RunContext, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ..conftest import try_import

with try_import() as imports_successful:
    from prefect import flow

    from pydantic_ai.durable_exec.prefect import PrefectDurability

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='prefect not installed'),
    pytest.mark.usefixtures('prefect_test_server'),
    pytest.mark.xdist_group(name='prefect'),
]


@pytest.fixture(autouse=True)
def blockbuster_excluded_modules() -> tuple[str, ...]:
    """Prefect inspects flow source synchronously while constructing its tasks."""
    return ('pydantic_ai.durable_exec.prefect',)


@pytest.mark.moves_cache_prefix(reason="tests `tools=['read_item']` narrowing tools on a grounded ephemeral turn")
async def test_prefect_durability_run_ephemeral_survives_flow_retry_and_propagates_context() -> None:
    """`run_ephemeral()` under `PrefectDurability` propagates `ctx.ephemeral_turn` and replays IDs/timestamps deterministically."""
    observed_in_tool: list[tuple[bool, str | None]] = []
    seen_ephemeral_tools: list[list[str]] = []
    write_calls: list[str] = []
    attempts: list[tuple[str, str, str, str, str]] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_names = [t.name for t in info.function_tools]
        if (info.model_settings or {}).get('tool_choice') == 'none':
            return ModelResponse(parts=[TextPart('standalone-ok')])
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('read_item', {}, tool_call_id='tc-main')])
        if len(messages) == 5:
            seen_ephemeral_tools.append(tool_names)
            return ModelResponse(parts=[ToolCallPart('read_item', {}, tool_call_id='tc-side')])
        return ModelResponse(parts=[TextPart('prefect-ok')])

    agent = Agent(
        FunctionModel(model_fn),
        name='prefect_ephemeral',
        capabilities=[PrefectDurability()],
    )

    @agent.tool
    async def read_item(ctx: RunContext[object]) -> str:
        observed_in_tool.append(
            ((turn := ctx.ephemeral_turn) is not None, turn.grounding_conversation_id if turn else None)
        )
        return 'read-ok'

    @agent.tool_plain
    def write_item() -> str:
        write_calls.append('wrote')  # pragma: no cover
        return 'wrote'  # pragma: no cover

    @flow(retries=1)
    async def run_flow() -> None:
        turn1 = await agent.run('Durable turn')
        side_grounded = await agent.run_ephemeral(
            'Side check',
            conversation=turn1.conversation,
            tools=['read_item'],
            record_summary=True,
        )
        assert side_grounded.output == 'prefect-ok'
        assert len(side_grounded.new_messages()) == 1
        assert side_grounded.conversation.conversation_id == turn1.conversation.conversation_id

        side_standalone = await agent.run_ephemeral('Standalone check', record_summary=lambda _: 'Host note')
        assert side_standalone.output == 'standalone-ok'
        assert len(side_standalone.new_messages()) == 1
        standalone_note = side_standalone.new_messages()[0]
        assert standalone_note.timestamp is not None
        attempts.append(
            (
                turn1.conversation.conversation_id,
                side_standalone.run_id,
                side_standalone.side_conversation_id,
                side_standalone.conversation.conversation_id,
                standalone_note.timestamp.isoformat(),
            )
        )
        if len(attempts) == 1:
            raise RuntimeError('trigger replay')

    await run_flow()
    assert len(attempts) == 2
    assert attempts[1] == attempts[0]
    assert seen_ephemeral_tools == [['read_item']]
    assert observed_in_tool == [(False, None), (True, attempts[0][0])]
    assert write_calls == []
