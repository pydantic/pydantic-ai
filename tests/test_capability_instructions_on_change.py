"""`AbstractCapability.instructions_on_change`: a capability's instruction blocks append their changes.

The history semantics of an appended block are covered in `test_instruction_updates.py`; these pin which blocks the
field turns into append-mode blocks, and that it reaches them through containers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext
from pydantic_ai._instructions import SourcedInstruction
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    CombinedCapability,
    WrapperCapability,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    CapabilityInstructionSource,
    InstructionDeltaPart,
    InstructionId,
    InstructionPart,
    ModelMessage,
    ModelRequest,
)
from pydantic_ai.models.test import TestModel

pytestmark = pytest.mark.anyio


def collected(capability: AbstractCapability[None]) -> list[tuple[str | None, str, str]]:
    """Each instruction block the agent would collect from `capability`: its id, policy and kind."""
    sourced: list[SourcedInstruction[None]] = capability._collect_instructions()  # pyright: ignore[reportPrivateUsage]
    return [
        (
            str(block.id) if block.id is not None else None,
            block.on_change,
            'literal' if isinstance(block.instruction, (str, InstructionPart)) else 'function',
        )
        for block in sourced
    ]


def literal_text(_ctx: RunContext[None]) -> str:
    return 'from a function'


def make(**kwargs: object) -> Capability[None]:
    return Capability[None](
        id='plugin',
        instructions=[
            'a literal',
            InstructionPart('a part', name='part'),
            InstructionPart('already appending', name='mine', on_change='append'),
            literal_text,
        ],
        **kwargs,  # pyright: ignore[reportArgumentType]
    )


def test_default_keeps_each_instruction_policy():
    assert collected(make()) == snapshot(
        [
            ('capability:plugin', 'rewrite', 'literal'),
            ('capability:plugin:part', 'rewrite', 'literal'),
            ('capability:plugin:mine', 'rewrite', 'literal'),
            ('capability:plugin', 'rewrite', 'function'),
        ]
    )


def test_append_covers_literals_parts_and_functions():
    assert collected(make(instructions_on_change='append')) == snapshot(
        [
            ('capability:plugin', 'append', 'literal'),
            ('capability:plugin:part', 'append', 'literal'),
            ('capability:plugin:mine', 'append', 'literal'),
            ('capability:plugin', 'append', 'function'),
        ]
    )


def test_explicit_append_is_left_alone():
    [block] = [
        b
        for b in make(instructions_on_change='append')._collect_instructions()  # pyright: ignore[reportPrivateUsage]
        if b.name == 'mine'
    ]
    assert block.instruction == InstructionPart('already appending', name='mine', on_change='append')
    assert block.id == InstructionId(CapabilityInstructionSource('plugin'), name='mine')


def test_requires_an_id():
    with pytest.raises(UserError, match=r"`instructions_on_change='append'`.*needs a stable explicit one"):
        Agent(TestModel(), capabilities=[Capability[None](instructions='x', instructions_on_change='append')])


def test_wrapper_without_an_id_of_its_own_adopts_the_wrapped_id():
    wrapper = WrapperCapability(Capability[None](id='inner', instructions='x'), instructions_on_change='append')
    assert collected(wrapper) == snapshot([('capability:inner', 'append', 'literal')])


def test_wrapper_applies_its_own_to_a_capability_it_does_not_own():
    wrapper = WrapperCapability(
        Capability[None](id='inner', instructions=['x', literal_text]),
        id='plugin:x',
        instructions_on_change='append',
    )
    assert collected(wrapper) == snapshot(
        [('capability:inner', 'append', 'literal'), ('capability:inner', 'append', 'function')]
    )


def test_wrapper_gives_unaddressed_blocks_its_own_key():
    @dataclass
    class Plain(AbstractCapability[None]):
        def get_instructions(self):
            return ['x']

    wrapper = WrapperCapability(Plain(), id='plugin:x', instructions_on_change='append')
    assert collected(wrapper) == snapshot([('capability:plugin:x', 'append', 'literal')])
    assert collected(WrapperCapability(Plain(), id='plugin:x')) == snapshot([(None, 'rewrite', 'literal')])


def test_combined_applies_its_own_to_every_child():
    combined = CombinedCapability(
        [Capability[None](id='a', instructions='x'), Capability[None](id='b', instructions=[literal_text])],
        id='group',
        instructions_on_change='append',
    )
    assert collected(combined) == snapshot(
        [('capability:a', 'append', 'literal'), ('capability:b', 'append', 'function')]
    )


def test_combined_leaves_children_alone_by_default():
    combined = CombinedCapability(
        [
            Capability[None](id='a', instructions='x'),
            Capability[None](id='b', instructions='y', instructions_on_change='append'),
        ],
        id='group',
    )
    assert collected(combined) == snapshot(
        [('capability:a', 'rewrite', 'literal'), ('capability:b', 'append', 'literal')]
    )


def test_capability_declaring_the_field_loads_it_from_a_spec():
    @dataclass
    class Plugin(AbstractCapability[None]):
        text: str = ''
        instructions_on_change: Literal['append'] | None = None

        def get_instructions(self):
            return self.text

    agent = Agent.from_spec(
        {
            'model': 'test',
            'capabilities': [{'Plugin': {'id': 'plugin', 'text': 'x', 'instructions_on_change': 'append'}}],
        },
        custom_capability_types=[Plugin],
    )
    [plugin] = [c for c in agent._root_capability.capabilities if isinstance(c, Plugin)]  # pyright: ignore[reportPrivateUsage]
    assert collected(plugin) == snapshot([('capability:plugin', 'append', 'literal')])
    schema = AgentSpec.model_json_schema_with_capabilities([Plugin])
    assert schema['$defs']['spec_params_Plugin']['properties']['instructions_on_change'] == snapshot(
        {'anyOf': [{'const': 'append', 'type': 'string'}, {'type': 'null'}], 'title': 'Instructions On Change'}
    )


def test_class_attribute_sets_it_for_a_subclass():
    @dataclass
    class Plugin(AbstractCapability[None]):
        instructions_on_change = 'append'

        def get_instructions(self):
            return 'x'

    assert collected(Plugin(id='plugin')) == snapshot([('capability:plugin', 'append', 'literal')])
    with pytest.raises(UserError, match=r'needs a stable explicit one'):
        Agent(TestModel(), capabilities=[Plugin()])


def test_combined_requires_an_id():
    with pytest.raises(UserError, match=r'needs a stable explicit one'):
        CombinedCapability([Capability[None](id='a', instructions='x')], instructions_on_change='append')


def test_combined_inside_another_combined_keeps_its_own_setting():
    inner = CombinedCapability(
        [Capability[None](id='a', instructions='x')], id='group', instructions_on_change='append'
    )
    outer = CombinedCapability([inner, Capability[None](id='b', instructions='y')])
    assert collected(outer) == snapshot([('capability:a', 'append', 'literal'), ('capability:b', 'rewrite', 'literal')])


def instruction_deltas(messages: list[ModelMessage]) -> list[tuple[str, str | None]]:
    return [
        (str(part.id), part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, InstructionDeltaPart)
    ]


async def test_literal_text_changed_between_runs_appends_instead_of_rewriting_the_prefix():
    """A reloaded plugin with new literal text extends the history on a continued conversation.

    No `moves_cache_prefix` marker: the conftest check renders every request offline and would fail the test if the
    change rewrote the instructions.
    """
    history: list[ModelMessage] = []
    sent: list[list[str | None]] = []
    for text in ['Use tabs.', 'Use tabs.', 'Use spaces.']:
        agent = Agent(
            TestModel(custom_output_text='ok'),
            capabilities=[Capability[None](id='plugin', instructions=text, instructions_on_change='append')],
        )
        result = await agent.run('Go.', message_history=history)
        sent.append([m.instructions for m in result.new_messages() if isinstance(m, ModelRequest)])
        history = result.all_messages()

    assert instruction_deltas(history) == snapshot([('capability:plugin', 'Use spaces.')])
    # The system prompt the first request sent is what every later request still starts with.
    assert sent[0] == sent[1] == sent[2] and sent[0][0] is not None and 'Use tabs.' in sent[0][0]
