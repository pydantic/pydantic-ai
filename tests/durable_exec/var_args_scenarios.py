"""Runs whose model leaves out `*args`, shared by the replay patch tests and the recorders of their `main` histories.

The recorders run this with an earlier release's code, so it may only use API that release has.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic_ai import Agent, AgentRunResult, PromptedOutput
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionDef, FunctionModel

SCENARIOS = ('function_tool', 'tool_output', 'prompted_output')
INVALID_LABEL = 'function_tool_invalid_label'
"""A call that also has an invalid argument, so it is retried with and without the patch."""


def record(label: str, *values: int) -> str:
    return f'{label}: {values}'


def _calls_record(label: str | int) -> FunctionDef:
    def _function_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('record', {'label': label}, tool_call_id='call-1')])
        return ModelResponse(parts=[TextPart('done')])

    return _function_tool


def _tool_output(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # Once retried, the model sends `*args`, so the run recorded with a retry ends too.
    args: dict[str, object] = {'label': 'a'} if len(messages) == 1 else {'label': 'a', 'values': [1]}
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args, tool_call_id=f'call-{len(messages)}')])


def _prompted_output(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('{"label": "a"}' if len(messages) == 1 else '{"label": "a", "values": [1]}')])


def scenario_agent(scenario: str, name: str, durability: AbstractCapability[None]) -> Agent[None, str]:
    if scenario in ('function_tool', INVALID_LABEL):
        model = FunctionModel(_calls_record(1 if scenario == INVALID_LABEL else 'a'))
        agent = Agent(model, name=name, deps_type=type(None), capabilities=[durability])
        agent.tool_plain(record)
        return agent
    if scenario == 'tool_output':
        return Agent(
            FunctionModel(_tool_output),
            name=name,
            deps_type=type(None),
            output_type=record,
            capabilities=[durability],
        )
    return Agent(
        FunctionModel(_prompted_output),
        name=name,
        deps_type=type(None),
        output_type=PromptedOutput(record),
        capabilities=[durability],
    )


@dataclass
class Outcome:
    output: str
    returns: list[str]
    """What each request after the prompt told the model, such as a retry or a tool's result."""


def outcome(result: AgentRunResult[str]) -> Outcome:
    return Outcome(
        output=result.output,
        returns=[
            f'{part.part_kind}: {part.content}'
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart | RetryFeedbackPart)
        ],
    )


_MISSING = "[{'type': 'missing', 'loc': ['values'], 'msg': 'Field required', 'input': {'label': 'a'}}]"

MAIN_OUTCOMES = {
    'function_tool': Outcome(output='done', returns=[f'tool-return: {_MISSING}']),
    'tool_output': Outcome(
        output='a: (1,)', returns=[f'tool-return: {_MISSING}', 'tool-return: Final result processed.']
    ),
    'prompted_output': Outcome(
        output='a: (1,)',
        returns=[
            "retry-feedback: [{'type': 'missing', 'loc': ('values',), 'msg': 'Field required', 'input': {'label': 'a'}}]"
        ],
    ),
    INVALID_LABEL: Outcome(
        output='done',
        returns=[
            "tool-return: [{'type': 'string_type', 'loc': ['label'], 'msg': 'Input should be a valid string', 'input': 1}, "
            "{'type': 'missing', 'loc': ['values'], 'msg': 'Field required', 'input': {'label': 1}}]"
        ],
    ),
}
"""What each run ended with on `main` at e5c3389986, which retried the call."""

PATCHED_OUTCOMES = {
    'function_tool': Outcome(output='done', returns=['tool-return: a: ()']),
    'tool_output': Outcome(output='a: ()', returns=['tool-return: Final result processed.']),
    'prompted_output': Outcome(output='a: ()', returns=[]),
}
"""What each run ends with when it calls the function without `*args`."""
