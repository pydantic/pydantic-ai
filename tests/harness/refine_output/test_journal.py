"""`RefineOutput` under a journaling engine: a recovery counts the rounds over the journaled responses again."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.refine_output import DEFAULT_REFINE_OUTPUT_INSTRUCTIONS, RefineOutput
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability

from ._drafting_agent import reviews


async def test_recovery_after_a_tool_unit_counts_the_same_rounds() -> None:
    journal: dict[tuple[str, int], object] = {}
    model_calls: list[int] = []
    tool_runs: list[str] = []
    crash = True
    # One instance for both attempts, as a worker's agent would hold: the recovery must not see the first attempt's round.
    refine = RefineOutput[None]()

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered = sum(isinstance(message, ModelResponse) for message in messages)
        model_calls.append(answered)
        if answered == 0:
            return ModelResponse(parts=[ToolCallPart('look', {}, tool_call_id='look-1')])
        if answered == 1:
            return ModelResponse(parts=[TextPart('draft')])
        if crash:
            raise RuntimeError('worker crashed')
        return ModelResponse(parts=[TextPart('revised')])

    def build() -> Agent[None, str]:
        agent = Agent(
            FunctionModel(model),
            name='refine_output_journal',
            deps_type=type(None),
            capabilities=[refine, JournalDurability(journal)],
        )

        @agent.tool_plain
        def look() -> str:
            tool_runs.append('look')
            return 'seen'

        return agent

    # The worker crashes on the request the review round sent back, after the round was counted.
    with pytest.raises(RuntimeError, match='worker crashed'):
        await build().run('Explain the change')
    assert model_calls == [0, 1, 2]

    crash = False
    result = await build().run('Explain the change')

    assert result.output == 'revised'
    assert reviews(result.all_messages()) == [(DEFAULT_REFINE_OUTPUT_INSTRUCTIONS, 1)]
    # The recovery took the tool call and the first two responses from the journal, and counted the round again
    # over them: only the request that crashed was sent again, and no second round was started.
    assert tool_runs == ['look']
    assert model_calls == [0, 1, 2, 2]
