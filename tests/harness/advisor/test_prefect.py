"""`Advisor` with `max_uses` under `PrefectDurability`: a flow retry counts consultations as the original run did."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from pydantic_ai import Agent, RunContext, ToolDefinition
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs
from pydantic_ai.exceptions import SkipToolExecution
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.advisor import Advisor
from tests.conftest import try_import

with try_import() as imports_successful:
    from prefect import flow

    from pydantic_ai.durable_exec.prefect import PrefectDurability

pytestmark = [
    pytest.mark.xdist_group(name='prefect'),
    pytest.mark.skipif(not imports_successful(), reason='prefect not installed'),
]


@dataclass
class SkipFlagged(AbstractCapability[None]):
    """Skip the call with ID `skipped` before its task runs, so it consults no one."""

    async def before_tool_execute(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        if call.tool_call_id == 'skipped':
            raise SkipToolExecution('skipped')
        return args


async def test_a_flow_retry_counts_max_uses_as_the_original_run_did(prefect_test_server: None) -> None:
    """The retry returns the consultations' cached results, and counts them, and the skipped call, the same way."""
    consultations: list[None] = []

    def advisor(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        consultations.append(None)
        return ModelResponse(parts=[TextPart('advice')])

    def executor(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if returns:
            return ModelResponse(parts=[TextPart(' | '.join(part.model_response_str() for part in returns))])
        return ModelResponse(
            parts=[ToolCallPart('advisor', {'prompt': 'Skipped'}, tool_call_id='skipped')]
            + [ToolCallPart('advisor', {'prompt': f'Question {i}'}, tool_call_id=f'question-{i}') for i in (1, 2)]
        )

    agent = Agent(
        FunctionModel(executor),
        name='advisor_prefect_max_uses_retry',
        deps_type=type(None),
        capabilities=[
            Advisor[None](FunctionModel(advisor), native=False, max_uses=1),
            SkipFlagged(),
            PrefectDurability[None](),
        ],
    )
    outputs: list[str] = []

    @flow(retries=1)
    async def run() -> None:
        outputs.append((await agent.run('Go.')).output)
        if len(outputs) == 1:
            raise RuntimeError('retry after the run')

    await run()
    limit = 'Advisor consultation limit reached for this model request. Continue without further advice.'
    assert outputs == [f'skipped | advice | {limit}'] * 2
    # The retry reused the consultation's cached result.
    assert len(consultations) == 1


async def test_a_local_consultations_usage_reaches_the_runs_usage(prefect_test_server: None) -> None:
    """A local consultation's advisor tokens count toward the outer run's usage under Prefect.

    The consultation runs in a task on its own copy of the run's `RunUsage`; its recorded usage is carried
    back in the operation result and merged into the flow-side run, so the totals are the executor's two
    requests (10/5 each) plus the advisor's (70/30).
    """

    def advisor(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('advice')], usage=RequestUsage(input_tokens=70, output_tokens=30))

    def executor(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if returns:
            return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(input_tokens=10, output_tokens=5))
        return ModelResponse(
            parts=[ToolCallPart('advisor', {'prompt': 'Question'}, tool_call_id='question-1')],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
        )

    agent = Agent(
        FunctionModel(executor),
        name='advisor_prefect_usage',
        deps_type=type(None),
        capabilities=[
            Advisor[None](FunctionModel(advisor), native=False),
            PrefectDurability[None](),
        ],
    )

    @flow
    async def run() -> dict[str, int]:
        usage = (await agent.run('Go.')).usage
        return {'input_tokens': usage.input_tokens, 'output_tokens': usage.output_tokens, 'requests': usage.requests}

    assert await run() == {'input_tokens': 90, 'output_tokens': 40, 'requests': 3}
