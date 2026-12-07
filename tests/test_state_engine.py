"""The private keyed-state engine that loaded and lowered instructions are folded with.

The fold's key order decides the order statements are appended in once several keys change together, so it is pinned
here: directly, and through an `Agent` run whose two capabilities change their instructions in one step. Recording a
statement or skipping an unchanged one is covered through `Agent` runs in `test_lowered_instructions.py` and
`test_instruction_updates.py`.
"""

from __future__ import annotations as _annotations

from dataclasses import dataclass

from pydantic_ai import Agent, RunContext, _state
from pydantic_ai.capabilities import Capability
from pydantic_ai.messages import (
    CapabilityInstructionSource,
    InstructionDeltaPart,
    InstructionId,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel


@dataclass
class Count:
    value: int = 1


async def test_statements_of_keys_changing_together_are_appended_in_fold_order():
    """Two capabilities whose instructions change in one step state the change in the order the fold keeps them."""
    first = Capability[Count](id='first').with_authority('none')
    second = Capability[Count](id='second').with_authority('none')

    @first.instructions
    def first_count(ctx: RunContext[Count]) -> str:
        return f'First count is {ctx.deps.value}.'

    @second.instructions
    def second_count(ctx: RunContext[Count]) -> str:
        return f'Second count is {ctx.deps.value}.'

    bump = Capability[Count](id='bump')

    @bump.tool
    def bump_count(ctx: RunContext[Count]) -> str:
        ctx.deps.value += 1
        return 'Bumped.'

    responses = [ModelResponse(parts=[ToolCallPart('bump_count', {}, tool_call_id='bump')])]

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return responses.pop(0) if responses else ModelResponse(parts=[TextPart('Done.')])

    agent = Agent(FunctionModel(model_fn), deps_type=Count, capabilities=[first, second, bump])
    result = await agent.run('Hi', deps=Count())

    stated = [
        (part.id, part.content)
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, InstructionDeltaPart)
    ]
    first_id = InstructionId(CapabilityInstructionSource('first'))
    second_id = InstructionId(CapabilityInstructionSource('second'))
    assert [(id_, (content or '').rsplit('\n', 1)[-1]) for id_, content in stated] == [
        (first_id, 'First count is 1.'),
        (second_id, 'Second count is 1.'),
        (first_id, 'First count is 2.'),
        (second_id, 'Second count is 2.'),
    ]


def test_fold_applies_in_order_and_returns_the_replaced_statement():
    fold = _state.KeyedValues[str]()
    assert fold.apply('a', 'one', 'operator') is None
    fold.apply('b', 'two', 'user')
    assert fold.apply('a', 'three', 'none') == _state.Statement('one', 'operator')
    # A restated key keeps its place.
    assert list(fold.statements) == ['a', 'b']
    assert fold.text('a') == 'three'
    assert fold.text('missing') is None


def test_fold_withdrawal_is_kept_and_forget_moves_a_key_to_the_end():
    fold = _state.KeyedValues[str]()
    fold.apply('a', 'one', 'operator')
    fold.apply('b', 'two', 'operator')
    fold.apply('a', None, 'operator')
    assert fold.text('a') is None
    assert list(fold.statements) == ['a', 'b']

    assert fold.forget('a') == _state.Statement(None, 'operator')
    assert fold.forget('a') is None
    fold.apply('a', 'again', 'operator')
    assert list(fold.statements) == ['b', 'a']
