"""A literal `InstructionPart` with `on_change='append'` resolves as an appending block.

The history semantics of an appended block are covered in `test_instruction_updates.py`; this pins that the
literal form, which a capability can return or be built with, appends its changes between runs.
"""

from __future__ import annotations

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent
from pydantic_ai.capabilities import Capability
from pydantic_ai.messages import InstructionDeltaPart, InstructionPart, ModelMessage, ModelRequest
from pydantic_ai.models.test import TestModel

pytestmark = pytest.mark.anyio


def instruction_deltas(messages: list[ModelMessage]) -> list[tuple[str, str | None]]:
    return [
        (str(part.id), part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, InstructionDeltaPart)
    ]


async def test_literal_part_changed_between_runs_appends_instead_of_rewriting_the_prefix():
    """A reloaded plugin with new literal text extends the history on a continued conversation.

    No `moves_cache_prefix` marker: the conftest check renders every request offline and would fail the test if the
    change rewrote the instructions.
    """
    history: list[ModelMessage] = []
    sent: list[list[str | None]] = []
    for text in ['Use tabs.', 'Use tabs.', 'Use spaces.']:
        agent = Agent(
            TestModel(custom_output_text='ok'),
            capabilities=[
                Capability[None](id='plugin', instructions=InstructionPart(text, name='style', on_change='append'))
            ],
        )
        result = await agent.run('Go.', message_history=history)
        sent.append([m.instructions for m in result.new_messages() if isinstance(m, ModelRequest)])
        history = result.all_messages()

    assert instruction_deltas(history) == snapshot([('capability:plugin:style', 'Use spaces.')])
    # The system prompt the first request sent is what every later request still starts with.
    assert sent[0] == sent[1] == sent[2] and sent[0][0] is not None and 'Use tabs.' in sent[0][0]
