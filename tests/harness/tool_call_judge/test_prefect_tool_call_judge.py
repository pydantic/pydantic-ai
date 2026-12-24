"""`ToolCallJudge` under Prefect: a passed `timeout` is the judge task's returned result, not a failed task."""

from __future__ import annotations

import anyio
import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.tool_call_judge import ToolCallJudge, ToolCallVerdict
from tests.conftest import try_import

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


async def test_a_timed_out_judgement_is_a_completed_task(caplog: pytest.LogCaptureFixture) -> None:
    """The judge task returns the timeout, so Prefect records it as completed; a raised one would fail the task."""
    verdicts: list[ToolCallVerdict] = []
    refunds: list[int] = []

    async def hung_judge(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
        """Never answers. A `timeout=0` deadline ends the judgement before the model runs, so it is never reached."""
        await anyio.sleep_forever()
        raise AssertionError('unreachable')

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returned = any(
            isinstance(part, ToolReturnPart)
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
        )
        if returned:
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('issue_refund', {'amount': 10}, tool_call_id='call-1')])

    agent: Agent[None, str] = Agent(
        FunctionModel(respond),
        name='prefect_hung_judge',
        deps_type=type(None),
        capabilities=[
            ToolCallJudge(
                FunctionModel(hung_judge),
                id='refund-judge',
                tools=['issue_refund'],
                question='Would this refund more than the original charge?',
                timeout=0,
                on_verdict=verdicts.append,
            ),
            PrefectDurability[None](),
        ],
    )

    @agent.tool_plain
    def issue_refund(amount: int) -> str:  # pragma: no cover
        refunds.append(amount)
        return f'refunded {amount}'

    @flow
    async def run() -> str:
        return (await agent.run('refund the customer')).output

    caplog.set_level('INFO', logger='prefect.task_runs')
    output = await run()

    assert output == 'done'
    assert refunds == [], 'the timed-out judgement blocked the call'
    assert [v.verdict for v in verdicts] == ['block']
    outcomes = [record.getMessage() for record in caplog.records if record.name == 'prefect.task_runs']
    assert outcomes
    assert all(outcome == 'Finished in state Completed()' for outcome in outcomes), outcomes
