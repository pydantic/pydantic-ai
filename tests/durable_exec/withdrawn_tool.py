"""An agent whose `before_model_request` hook leaves a still-defined tool out of the request once the model has used it.

The model calls the tool again after that, and the engine suites use the agent to pin that a durable run refuses that
call only in a history recorded with the `pydantic_ai:refuse_calls_to_withdrawn_tools` patch. A history recorded
before ran the call, so it replays that way.
"""

from __future__ import annotations

from dataclasses import replace

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel


def _spent_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'spent'
    ]


def call_spent_twice(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    step = sum(isinstance(message, ModelResponse) for message in messages)
    if step < 2:
        return ModelResponse(parts=[ToolCallPart('spent', {}, tool_call_id=f'c{step}')])
    return ModelResponse(parts=[TextPart('done')])


def spent() -> str:
    return 'used up'


class HideSpentOnceUsed(AbstractCapability[None]):
    """Leaves `spent` out of the request once history shows it ran, though it's still defined."""

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if _spent_returns(ctx.messages):
            params = request_context.model_request_parameters
            request_context.model_request_parameters = replace(
                params, function_tools=[tool for tool in params.function_tools if tool.name != 'spent']
            )
        return request_context


def withdrawn_tool_agent(name: str, durability: AbstractCapability[None]) -> Agent[None, str]:
    return Agent(
        FunctionModel(call_spent_twice),
        name=name,
        deps_type=type(None),
        tools=[spent],
        capabilities=[HideSpentOnceUsed(), durability],
    )


async def spent_returns(agent: Agent[None, str]) -> list[str]:
    """What each call to `spent` got back: `'used up'` where it ran, the refusal where it was refused."""
    result = await agent.run('go')
    assert result.output == 'done'
    return [str(part.content) for part in _spent_returns(result.all_messages())]
