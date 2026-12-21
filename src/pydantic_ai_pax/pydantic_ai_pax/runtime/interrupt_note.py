"""Pax's note, before the prompt after a cancelled turn, that the user stopped it."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from pydantic_ai.messages import InstructionCapabilityPart, ModelMessage, ModelRequest, OperatorSource, OperatorText

INTERRUPT_NOTE = (
    'The user interrupted your previous turn. Do not continue that work unless they ask you to. Tool calls that were '
    'running may have partly run: check their effects before retrying any of them.'
)
"""Pax's own note, which the `run.interrupt_note` setting replaces."""


@dataclass(kw_only=True)
class InterruptNotePart(InstructionCapabilityPart, namespace='pax', name='interrupt_note'):
    """Pax's note that the user stopped the turn before it."""


def needs_interrupt_note(messages: Sequence[ModelMessage]) -> bool:
    """Whether `messages` were cut off, not paused for an approval, and don't end with the note yet: once per interrupt."""
    last = messages[-1] if messages else None
    if last is None or last.state != 'interrupted':
        return False
    return not (isinstance(last, ModelRequest) and last.parts and isinstance(last.parts[-1], InterruptNotePart))


def with_interrupt_note(messages: Sequence[ModelMessage], note: str) -> list[ModelMessage]:
    """`messages` ending with `note`, or Pax's own when empty, in the application's voice, before the next prompt.

    It joins a trailing request, else a new one marked interrupted, so core still closes the stopped turn's calls.
    """
    part = InterruptNotePart(
        content=OperatorText(note or INTERRUPT_NOTE), source=OperatorSource(), timestamp=datetime.now(UTC)
    )
    if messages and isinstance(last := messages[-1], ModelRequest):
        return [*messages[:-1], replace(last, parts=[*last.parts, part])]
    return [*messages, ModelRequest(parts=[part], state='interrupted')]
