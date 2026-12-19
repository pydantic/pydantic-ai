"""No tool is recorded as withdrawn under a capability that moves the agent's tools behind its own."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness import CodeMode

_HISTORY: list[ModelMessage] = [
    ModelRequest(parts=[UserPromptPart('hi')]),
    ModelResponse(parts=[ToolCallPart('spent', {}, tool_call_id='c1')]),
    ModelRequest(parts=[ToolReturnPart('spent', 'used up', tool_call_id='c1')]),
    ModelResponse(parts=[TextPart('ok')]),
]
"""A history in which the model called `spent`, which none of the agents below define."""


def _answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('done')])


def _removals(messages: list[ModelMessage]) -> list[list[str]]:
    return [
        part.tools_removed
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolAvailabilityDeltaPart) and part.tools_removed
    ]


@pytest.mark.parametrize(
    'capabilities',
    [
        pytest.param(lambda: list[AbstractCapability[None]](), id='no-code-mode'),
        pytest.param(lambda: [CodeMode()], id='code-mode'),
        pytest.param(lambda: [CodeMode(id='code', defer_loading=True)], id='deferred-code-mode'),
    ],
)
async def test_a_tool_that_left_under_code_mode_is_not_recorded_as_withdrawn(
    capabilities: Callable[[], list[AbstractCapability[None]]],
) -> None:
    """Code mode moves tools behind `run_code`, so a tool leaving the list isn't a withdrawal, loaded or not.

    Without it, the run records `spent`, which the history shows the model calling, as withdrawn.
    """
    caps = capabilities()
    agent = Agent(FunctionModel(_answer), deps_type=type(None), capabilities=caps)

    result = await agent.run('again', message_history=_HISTORY)

    assert _removals(result.new_messages()) == ([] if caps else [['spent']])
