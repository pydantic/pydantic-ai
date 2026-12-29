from typing import Literal

import pytest

from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults
from pydantic_ai.messages import ModelMessage, ModelResponse, SystemPromptPart, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


@pytest.mark.parametrize('mode', ['rewrite', 'append'])
@pytest.mark.parametrize('new_price', [25, 40])
def test_dynamic_prompt_after_approval(mode: Literal['rewrite', 'append'], new_price: int) -> None:
    """A resumed request should use the latest quote without changing the caller's history."""
    seen: list[list[str]] = []

    def quotes(messages: list[ModelMessage]) -> list[str]:
        return [
            line
            for message in messages
            for part in message.parts
            if isinstance(part, (SystemPromptPart, UserPromptPart)) and isinstance(part.content, str)
            for line in part.content.splitlines()
            if line.startswith('QUOTE=')
        ]

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(quotes(messages))
        if len(seen) == 1:
            return ModelResponse(parts=[ToolCallPart('order', {}, tool_call_id='order-1')])
        return ModelResponse(parts=[TextPart('DONE')])

    agent = Agent(FunctionModel(model), output_type=[str, DeferredToolRequests])
    price = 40

    @agent.system_prompt(dynamic=True, on_change=mode)
    def current_quote() -> str:
        return f'QUOTE={price}'

    @agent.tool_plain(requires_approval=True)
    def order() -> str:
        return 'ok'

    history = agent.run_sync('Order two items').all_messages()
    price = new_price
    result = agent.run_sync(
        message_history=history, deferred_tool_results=DeferredToolResults(approvals={'order-1': True})
    )
    assert result.output == 'DONE'
    assert quotes(history) == ['QUOTE=40']
    expected = ['QUOTE=40', 'QUOTE=25'] if mode == 'append' and new_price == 25 else [f'QUOTE={new_price}']
    assert seen == [['QUOTE=40'], expected]
