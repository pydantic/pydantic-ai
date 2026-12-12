"""The private keyed-state engine that loaded and lowered instructions are folded with.

The fold's key order and restate/withdraw/forget behaviour are pinned directly. Its effect on the order statements are
appended in is pinned through an `Agent` run in `test_loaded_capability_instructions.py`; recording a statement or
skipping an unchanged one is covered through `Agent` runs there, in `test_lowered_instructions.py` and in
`test_instruction_updates.py`.

These are unit tests, not VCR tests: what `apply` returns, where `forget` moves a key, and that a withdrawal is kept
are the fold's own contract, which callers rely on, while a recorded request only shows the text they render to.
"""

from __future__ import annotations as _annotations

from pydantic_ai import _state
from pydantic_ai._instructions import LoadedInstructionValues, LoweredInstructions
from pydantic_ai.messages import (
    CapabilityInstructionSource,
    CapabilitySource,
    InstructionDeltaPart,
    InstructionId,
    LoadCapabilityCallPart,
    LoadCapabilityReturnPart,
    ModelRequest,
    ModelResponse,
)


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


def test_folded_instructions_show_their_statements_in_repr():
    lowered = LoweredInstructions()
    lowered.apply(
        InstructionDeltaPart(
            id=InstructionId(CapabilityInstructionSource('a')),
            content='lowered text',
            source=CapabilitySource(capability_id='a', authority='user'),
        )
    )
    assert "Statement(text='lowered text', authority='user')" in repr(lowered)

    loaded = LoadedInstructionValues.of(
        [
            ModelResponse(parts=[LoadCapabilityCallPart(args={'id': 'b'}, tool_call_id='load_b')]),
            ModelRequest(
                parts=[LoadCapabilityReturnPart(tool_call_id='load_b', content={'instructions': 'loaded text'})]
            ),
        ]
    )
    assert "Statement(text='loaded text', authority='operator')" in repr(loaded)
