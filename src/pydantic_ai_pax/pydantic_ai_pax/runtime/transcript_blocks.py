"""Find the conversation message part a transcript block shows."""

from collections.abc import Sequence

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai_pax.plugins import TranscriptBlock


def transcript_block(part: TextPart, messages: Sequence[ModelMessage]) -> TranscriptBlock | None:
    """The latest block of `messages` holding `part`, or `None` when none does."""
    parts = [
        (response, index, other)
        for response in reversed(messages)
        if isinstance(response, ModelResponse)
        for index, other in enumerate(response.parts)
    ]
    # The very part first: two responses can hold equal text.
    found = [(response, index) for response, index, other in parts if other is part]
    found = found or [(response, index) for response, index, other in parts if other == part]
    return TranscriptBlock(response=found[0][0], part_index=found[0][1]) if found else None
