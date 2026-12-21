"""Pax's note, saved with a cancelled turn, that the user stopped it."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from pydantic_ai.messages import InstructionCapabilityPart, ModelMessage, ModelRequest, OperatorSource, OperatorText

INTERRUPT_NOTE = (
    'The user interrupted the turn above before it finished. Do not continue that work unless they ask you to. Tool '
    'calls that were running may have partly run: check their effects before retrying any of them.'
)
"""Pax's own note, which the `run.interrupt_note` setting replaces."""


@dataclass(kw_only=True)
class InterruptNotePart(InstructionCapabilityPart, namespace='pax', name='interrupt_note'):
    """Pax's note that the user stopped the turn before it."""


def with_interrupt_note(messages: Sequence[ModelMessage], note: str) -> list[ModelMessage]:
    """`messages` ending with `note`, or Pax's own when empty, in the application's voice.

    It joins a trailing request, else a new one marked interrupted, so core still closes the stopped turn's calls.
    """
    part = InterruptNotePart(
        content=OperatorText(note or INTERRUPT_NOTE), source=OperatorSource(), timestamp=datetime.now(UTC)
    )
    if messages and isinstance(last := messages[-1], ModelRequest):
        return [*messages[:-1], replace(last, parts=[*last.parts, part])]
    return [*messages, ModelRequest(parts=[part], state='interrupted')]
