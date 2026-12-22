"""`DetectLoops` under a journaling engine: a recovery records the journaled responses and tool results again."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.detect_loops import DetectLoops
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability

from ._stuck_agent import NUDGE, nudges


async def test_recovery_after_tool_units_detects_the_same_loop() -> None:
    journal: dict[tuple[str, int], object] = {}
    model_calls: list[int] = []
    tool_runs: list[str] = []
    crash = True
    # One instance for both attempts, as a worker's agent would hold: the recovery must not see the calls the first
    # attempt recorded, which would complete the loop a request early.
    detect_loops = DetectLoops[None]()

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered = sum(isinstance(message, ModelResponse) for message in messages)
        model_calls.append(answered)
        if answered == 2 and crash:
            raise RuntimeError('worker crashed')
        if 'Change your approach' in str(messages[-1]):
            return ModelResponse(parts=[TextPart('missing.txt does not exist.')])
        return ModelResponse(parts=[ToolCallPart('read_file', {'path': 'missing.txt'})])

    def build() -> Agent[None, str]:
        agent = Agent(
            FunctionModel(model),
            name='detect_loops_journal',
            deps_type=type(None),
            capabilities=[detect_loops, JournalDurability(journal)],
        )

        @agent.tool_plain
        def read_file(path: str) -> str:
            tool_runs.append(path)
            return 'Error: file not found'

        return agent

    # The worker crashes on the third request, once two calls and their identical results were recorded: one short
    # of the `repeated_result` loop.
    with pytest.raises(RuntimeError, match='worker crashed'):
        await build().run('Read missing.txt')
    assert tool_runs == ['missing.txt', 'missing.txt']

    crash = False
    result = await build().run('Read missing.txt')

    assert result.output == 'missing.txt does not exist.'
    assert nudges(result.all_messages()) == [NUDGE]
    # The recovery took the first two responses and tool calls from the journal and recorded them again: only the
    # request that crashed was sent again, and the loop was reported on the third identical result, not earlier.
    assert tool_runs == ['missing.txt', 'missing.txt', 'missing.txt']
    assert model_calls == [0, 1, 2, 2, 3]
