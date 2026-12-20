"""Minimal Freehand coding-agent capability: one `shell` tool, self-managed `transcript.json`, and a status meter."""

from pydantic_ai_harness.freehand._capability import DEFAULT_MAX_OUTPUT_CHARS, Freehand
from pydantic_ai_harness.freehand._instructions import FREEHAND_INSTRUCTIONS
from pydantic_ai_harness.freehand._meter import FreehandMeterPart
from pydantic_ai_harness.freehand._transcript import FreehandTranscriptNotePart

__all__ = (
    'DEFAULT_MAX_OUTPUT_CHARS',
    'FREEHAND_INSTRUCTIONS',
    'Freehand',
    'FreehandMeterPart',
    'FreehandTranscriptNotePart',
)
