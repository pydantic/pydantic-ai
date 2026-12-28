"""Withdrawals under a capability that moves the agent's tools behind its own: none recorded, none enforced."""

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
from pydantic_ai_harness import CodeMode, ToolBridge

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
        pytest.param(lambda: [ToolBridge()], id='tool-bridge'),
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


async def test_a_tool_withdrawn_before_code_mode_runs_through_run_code() -> None:
    """An earlier run's withdrawal of a tool doesn't block it once code mode moved it behind `run_code`.

    No reveal lifts the withdrawal, since the tool isn't in the list the model is sent, so code mode's call to it,
    still defined, runs.
    """
    history: list[ModelMessage] = [
        *_HISTORY[:2],
        ModelRequest(
            parts=[
                ToolReturnPart('spent', 'used up', tool_call_id='c1'),
                ToolAvailabilityDeltaPart(tools_removed=['spent']),
            ]
        ),
        _HISTORY[3],
    ]

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(message, ModelResponse) for message in messages[len(history) :]):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('run_code', {'code': 'print(await spent())'})])

    agent = Agent(FunctionModel(model), deps_type=type(None), capabilities=[CodeMode()])
    agent.tool_plain(name='spent')(lambda: 'ran again')

    result = await agent.run('again', message_history=history)

    [run_code] = [
        part
        for message in result.new_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'run_code'
    ]
    assert run_code.outcome == 'success'
    assert 'ran again' in run_code.model_response_str()
