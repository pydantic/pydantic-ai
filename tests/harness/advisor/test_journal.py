"""`Advisor` under a journaling engine: a recovery counts `max_uses` again over the journaled consultations."""

from __future__ import annotations

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.advisor import Advisor
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability

_LIMIT_REACHED = 'Advisor consultation limit reached for this model request. Continue without further advice.'


async def test_max_uses_survives_a_consultation_unit_and_a_recovery() -> None:
    """The count kept around a consultation's durable unit refuses the next call, and a recovery rebuilds it.

    The executor asks twice in one request, with `max_uses=1`: the first call consults in a durable unit, and the count
    the run kept around that unit refuses the second, which runs no unit. The run is then cut off right after the
    consultation. The recovery takes the consultation from the journal without consulting again, counts it again,
    and refuses the second call the same way.
    """
    journal: dict[tuple[str, int], object] = {}
    advisor_prompts: list[str] = []
    tool_returns: list[list[object]] = []

    def advisor_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        [prompt] = [part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart)]
        assert isinstance(prompt, str)
        advisor_prompts.append(prompt)
        return ModelResponse(parts=[TextPart(f'advice on {prompt}')])

    def executor(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(message, ModelResponse) for message in messages):
            return ModelResponse(
                parts=[
                    ToolCallPart('advisor', {'prompt': 'first'}, tool_call_id='advisor-1'),
                    ToolCallPart('advisor', {'prompt': 'second'}, tool_call_id='advisor-2'),
                ]
            )
        tool_returns.append(
            [part.content for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        )
        return ModelResponse(parts=[TextPart('done')])

    async def run() -> str:
        agent = Agent(
            FunctionModel(executor),
            name='advisor_journal',
            deps_type=type(None),
            capabilities=[Advisor[None](FunctionModel(advisor_model), max_uses=1), JournalDurability(journal)],
        )
        return (await agent.run('Ask twice.')).output

    assert await run() == 'done'
    assert advisor_prompts == ['first']
    assert tool_returns == [['advice on first', _LIMIT_REACHED]]

    # Lose everything journaled after the consultation, as a worker that crashed right after it would.
    keys = list(journal)
    [consultation] = [key for key in keys if key[0].endswith('call_tool:advisor')]
    for key in keys[keys.index(consultation) + 1 :]:
        del journal[key]

    assert await run() == 'done'
    # The consultation came from the journal, and the count rebuilt over it refused the second call again: the advisor
    # was not consulted a second time.
    assert advisor_prompts == ['first']
    assert tool_returns == [['advice on first', _LIMIT_REACHED], ['advice on first', _LIMIT_REACHED]]
