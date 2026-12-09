"""An agent whose model calls a tool that queues content for it in the same response as its output tool call.

The engine suites use it to pin that a durable run refuses that output only in a history recorded with the
`pydantic_ai:refuse_output_while_pending` patch. A history recorded before accepted it, and the end-of-run drain sent
the queued content in another model request, so it replays that way.
"""

from __future__ import annotations

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    ToolCallPart,
    ToolOutput,
    ToolReturnPart,
)
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models.function import AgentInfo, FunctionModel


def _output_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'final_result'
    ]


def note_then_answer(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    if _output_returns(messages):
        return ModelResponse(parts=[ToolCallPart('final_result', {'response': 'second'}, tool_call_id='c3')])
    return ModelResponse(
        parts=[
            ToolCallPart('note', {}, tool_call_id='c1'),
            ToolCallPart('final_result', {'response': 'first'}, tool_call_id='c2'),
        ]
    )


async def note(ctx: RunContext[None]) -> str:
    ctx.enqueue('please also check x')
    return 'noted'


def queued_output_agent(name: str, durability: AbstractCapability[None]) -> Agent[None, str]:
    return Agent(
        FunctionModel(note_then_answer),
        name=name,
        deps_type=type(None),
        output_type=ToolOutput(str),
        tools=[note],
        capabilities=[durability],
    )


async def output_outcomes(agent: Agent[None, str]) -> list[str]:
    """The outcome of each output tool call the run answered: `'retried'` for the refused one, then `'success'`."""
    result = await agent.run('go')
    assert result.output == 'second'
    return [part.outcome for part in _output_returns(result.all_messages())]


def note_then_submit(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    if any(part.tool_name == 'finish' for part in _tool_returns(messages)):
        return ModelResponse(parts=[ToolCallPart('finish', {'response': 'second'}, tool_call_id='c3')])
    return ModelResponse(
        parts=[
            ToolCallPart('note', {}, tool_call_id='c1'),
            ToolCallPart('finish', {'response': 'first'}, tool_call_id='c2'),
        ]
    )


def _tool_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


SUBMITTED: list[str] = []
"""Each submission `finish` made, in order, so a test can tell what ran inside the tool from what ran after it."""


async def finish(ctx: RunContext[None], response: str) -> str:
    await ctx.submit_output('final_result', {'response': response})
    SUBMITTED.append(response)
    return 'submitted'


def queued_submission_agent(name: str, durability: AbstractCapability[None]) -> Agent[None, str]:
    """Like `queued_output_agent`, but a function tool submits the output with `RunContext.submit_output`."""
    return Agent(
        FunctionModel(note_then_submit),
        name=name,
        deps_type=type(None),
        output_type=ToolOutput(str),
        tools=[note, finish],
        capabilities=[durability],
    )


async def submission_outcomes(agent: Agent[None, str]) -> list[str]:
    """What each `finish` call returned: the refusal for the first submission, then `'submitted'`."""
    result = await agent.run('go')
    assert result.output == 'second'
    return [
        'refused' if str(part.content).startswith('Output not used') else str(part.content)
        for part in _tool_returns(result.all_messages())
        if part.tool_name == 'finish'
    ]
