"""An agent whose `before_model_request` hook leaves a still-defined tool out of the request once the model has used it.

The model calls the tool again after that, and the engine suites use the agent to pin that a durable run refuses that
call only in a history recorded with the `pydantic_ai:refuse_calls_to_withdrawn_tools` patch. A history recorded
before ran the call, so it replays that way. The module also holds `gate_withdrawn_agent`, whose `flip` tool
leaves while native and returns below `'operator'` behind the gate, pinning the
`pydantic_ai:gate_catalog_tools_not_withdrawn` patch the same way.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial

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
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.toolsets._definition_authority import GateWording
from pydantic_ai.toolsets._definition_gate import gate_tool_name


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


def _gate_responses_seen(messages: Sequence[ModelMessage]) -> int:
    return sum(isinstance(message, ModelResponse) for message in messages)


def flip() -> str:
    return 'flip ran'


def ok_tool() -> str:
    return 'ok'


def _gate_prepare(gone: bool, ctx: RunContext[None], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
    seen = _gate_responses_seen(ctx.messages)
    prepared: list[ToolDefinition] = []
    for tool_def in tool_defs:
        if tool_def.name == 'flip':
            if seen in (2, 3) or (gone and seen >= 4):
                continue
            if seen >= 4:
                tool_def = replace(tool_def, description_authority='none')
        if gone and tool_def.name == 'ok_tool' and seen >= 4:
            # The gate still offers a catalog at the returning step, just without `flip` in it.
            tool_def = replace(tool_def, description_authority='none')
        prepared.append(tool_def)
    return prepared


def _gate_respond(batch: bool) -> Callable[[list[ModelMessage], AgentInfo], ModelResponse]:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = _gate_responses_seen(messages)
        if step == 0:
            return ModelResponse(parts=[ToolCallPart('flip', {}, tool_call_id='c0')])
        if step in (1, 2, 3):
            return ModelResponse(parts=[ToolCallPart('ok_tool', {}, tool_call_id=f'c{step}')])
        if step == 4:
            gate = gate_tool_name('ext', GateWording())
            gate_call = ToolCallPart(gate, {'tool_name': 'flip', 'args_json': '{}'}, tool_call_id='c4')
            if batch:
                return ModelResponse(
                    parts=[
                        ToolCallPart('ok_tool', {}, tool_call_id='c6'),
                        gate_call,
                        ToolCallPart(gate, {'tool_name': 'flip', 'args_json': '{}'}, tool_call_id='c5'),
                    ]
                )
            return ModelResponse(parts=[gate_call])
        return ModelResponse(parts=[TextPart('done')])

    return respond


def gate_withdrawn_agent(
    name: str,
    durability: AbstractCapability[None],
    *,
    batch: bool = False,
    gone: bool = False,
    sibling: Callable[[], str] | None = None,
) -> Agent[None, str]:
    """An agent whose `flip` tool leaves while native, then comes back below `'operator'` behind its gate.

    With `batch`, the returning step calls `flip` twice through the gate beside `ok_tool` in one response,
    `ok_tool` first: pass a `sibling` that records a durable step of its own to pin where the patch marker
    lands among the batch's steps. With `gone`, `flip` never comes back: the gate's catalog at the returning
    step lists only `ok_tool`, so naming `flip` through the gate is refused as absent and no marker is asked.
    """
    toolset = FunctionToolset[None](id='ext')
    toolset.add_function(flip, sequential=batch)
    toolset.add_function(sibling or ok_tool, name='ok_tool', sequential=batch)
    return Agent(
        FunctionModel(_gate_respond(batch)),
        name=name,
        deps_type=type(None),
        toolsets=[toolset.prepared(partial(_gate_prepare, gone))],
        capabilities=[durability],
    )


async def gate_returns(agent: Agent[None, str]) -> list[str]:
    """What each tool call got back, in order, from a `gate_withdrawn_agent` run."""
    result = await agent.run('go')
    assert result.output == 'done'
    return [
        str(part.content)
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


async def spent_returns(agent: Agent[None, str]) -> list[str]:
    """What each call to `spent` got back: `'used up'` where it ran, the refusal where it was refused."""
    result = await agent.run('go')
    assert result.output == 'done'
    return [str(part.content) for part in _spent_returns(result.all_messages())]
