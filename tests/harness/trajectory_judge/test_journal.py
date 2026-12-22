"""`TrajectoryJudge` under a journaling engine: a recovery counts the requests over the journaled responses again."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.trajectory_judge import Steer, TrajectoryJudge, TrajectoryVerdict
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability

from ._durable_agent import steering


async def test_recovery_after_tool_units_evaluates_at_the_same_request() -> None:
    journal: dict[tuple[str, int], object] = {}
    model_calls: list[int] = []
    judge_calls: list[int] = []
    tool_runs: list[int] = []
    verdicts: list[TrajectoryVerdict] = []
    crash = True

    def judge_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        judge_calls.append(len(judge_calls))
        return ModelResponse(parts=[ToolCallPart('final_result_Steer', {'message': 'Cite the file you read.'})])

    # One instance for both attempts, as a worker's agent would hold: the recovery must not see the first attempt's
    # requests or record.
    judge = TrajectoryJudge[None](model=FunctionModel(judge_model), id='judge', every=3, on_verdict=verdicts.append)

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered = sum(isinstance(message, ModelResponse) for message in messages)
        model_calls.append(answered)
        if answered < 4:
            return ModelResponse(parts=[ToolCallPart('look', {'x': answered}, tool_call_id=f'look-{answered}')])
        if crash:
            raise RuntimeError('worker crashed')
        return ModelResponse(parts=[TextPart('done')])

    def build() -> Agent[None, str]:
        agent = Agent(
            FunctionModel(model),
            name='trajectory_judge_journal',
            deps_type=type(None),
            capabilities=[judge, JournalDurability(journal)],
        )

        @agent.tool_plain
        def look(x: int) -> str:
            tool_runs.append(x)
            return f'saw {x}'

        return agent

    # The third request launched an evaluation, which steered; the worker crashes on the fifth request.
    with pytest.raises(RuntimeError, match='worker crashed'):
        await build().run('Summarize notes.txt')
    assert model_calls == [0, 1, 2, 3, 4]
    assert judge_calls == [0]

    crash = False
    result = await build().run('Summarize notes.txt')

    assert result.output == 'done'
    assert len(steering(result.all_messages())) == 1
    # The recovery took the four tool calls, the first four responses and the evaluation from the journal, and its hook
    # counted the requests again from the start over them: the evaluation fell on the same request, and the request
    # that crashed, the fifth, launched none. Only that request was sent again.
    assert tool_runs == [0, 1, 2, 3]
    assert model_calls == [0, 1, 2, 3, 4, 4]
    assert judge_calls == [0]
    # `on_verdict` fires on every replay, with the recorded verdict.
    assert verdicts == [Steer('Cite the file you read.')] * 2
