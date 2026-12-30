"""Pax's note, saved with a cancelled turn, that the user stopped it."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from pydantic_ai.messages import (
    InstructionCapabilityPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    OperatorSource,
    OperatorText,
    repair_messages,
)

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

    It joins a trailing request. A history cut off mid-response first gets core's neutral result for each call the
    response left unanswered, as a resumed run would, so those calls, which never started, are not read as
    having run.
    """
    part = InterruptNotePart(
        content=OperatorText(note or INTERRUPT_NOTE), source=OperatorSource(), timestamp=datetime.now(UTC)
    )
    if messages and isinstance(last := messages[-1], ModelResponse) and last.tool_calls:
        # Only the cut-off response: repairing the whole history would merge the requests Pax keeps apart.
        messages = [*messages[:-1], *repair_messages([last])]
    if messages and isinstance(last := messages[-1], ModelRequest):
        return [*messages[:-1], replace(last, parts=[*last.parts, part])]
    return [*messages, ModelRequest(parts=[part], state='interrupted')]
