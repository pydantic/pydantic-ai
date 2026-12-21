"""Minimal runtime instructions and transcript path resolution for `Freehand`."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._workspace import METADATA_DIR

if TYPE_CHECKING:
    from pydantic_ai._instructions import AgentInstructions

__all__ = (
    'DEFAULT_TRANSCRIPT_SUBDIR',
    'TRANSCRIPT_FILENAME',
    '_FreehandGuidance',
    'freehand_instructions',
    'resolve_transcript_path',
    'safe_segment',
    'validate_transcript_path',
)

DEFAULT_TRANSCRIPT_SUBDIR = 'freehand'
"""Subdirectory under `.pydantic-ai-harness` where `Freehand` stores editable transcripts."""

TRANSCRIPT_FILENAME = 'transcript.json'
"""Filename of the editable conversation transcript inside a conversation's freehand directory."""

_UNSAFE_SEGMENT = re.compile(r'[^A-Za-z0-9._-]+')

_FREEHAND_INSTRUCTIONS = """\
You are a coding agent. You run inside a minimal framework: one loop sends this conversation to you, executes the \
tool you call, and appends its results. Nothing else is decided for you. How you approach the task, what commands \
you run, and how you manage your context are all yours to decide. Your goal is to complete the task accurately and \
efficiently.

Tool: `shell`. It runs commands in the workspace and lets you choose the timeout or run commands in the background.

Your editable context is stored in `{transcript_path}` as a JSON array of Pydantic AI messages. The framework \
writes it before each turn and when a turn finishes. You may edit it to remove, shorten, or reorganize earlier \
entries; when the file changes, your version is what gets sent next (with any current-turn messages appended after \
it). If an edit is invalid or rejected by the model API, the framework keeps or restores the previous transcript \
and tells you why.{meter_sentence}

When the task is done, reply without calling a tool: that reply ends the task, so state what was produced and where."""
"""Purely descriptive runtime prompt for `Freehand`, modeled on Microsoft FreeHand."""

_METER_SENTENCE = (
    ' Each turn also carries a one-line status meter with the turn number, estimated context size, '
    'token totals, cost when known, and elapsed time.'
)


def safe_segment(segment: str) -> str:
    """Make one path segment filesystem-safe without collapsing distinct IDs."""
    cleaned = _UNSAFE_SEGMENT.sub('_', segment)
    if cleaned == segment and cleaned not in ('', '.', '..'):
        return cleaned
    digest = hashlib.sha256(segment.encode('utf-8')).hexdigest()[:12]
    prefix = '' if cleaned in ('', '.', '..') else f'{cleaned.strip("_")[:32]}_'
    return f'{prefix}{digest}'


def validate_transcript_path(path: str | None) -> str | None:
    """Validate an explicit `transcript_path` option."""
    if path is None:
        return None
    stripped = path.strip()
    if not stripped:
        raise UserError('`Freehand.transcript_path` must not be empty.')
    if stripped.startswith('~'):
        raise UserError(
            f'`Freehand.transcript_path` does not expand `~`: {path!r}. '
            'Use a path relative to the workspace working directory or an absolute workspace path.'
        )
    return stripped


def resolve_transcript_path(transcript_path: str | None, conversation_id: str | None) -> str:
    """Return the workspace-relative (or explicit) path of the editable `transcript.json`."""
    if transcript_path is not None:
        if '{conversation_id}' in transcript_path:
            if not conversation_id:  # pragma: no cover
                raise UserError('`Freehand.transcript_path` with `{conversation_id}` requires a conversation ID.')
            return transcript_path.replace('{conversation_id}', safe_segment(conversation_id))
        return transcript_path
    if conversation_id:
        return f'{METADATA_DIR}/{DEFAULT_TRANSCRIPT_SUBDIR}/{safe_segment(conversation_id)}/{TRANSCRIPT_FILENAME}'
    return f'{METADATA_DIR}/{DEFAULT_TRANSCRIPT_SUBDIR}/{TRANSCRIPT_FILENAME}'  # pragma: no cover


def freehand_instructions(*, transcript_path: str, meter: bool = True, extra: str | None = None) -> str:
    """Format the minimal `Freehand` runtime prompt with the resolved transcript path and optional extra text."""
    text = _FREEHAND_INSTRUCTIONS.format(
        transcript_path=transcript_path,
        meter_sentence=_METER_SENTENCE if meter else '',
    )
    if extra:
        return f'{text}\n\n{extra}'
    return text


@dataclass
class _FreehandGuidance(AbstractCapability[AgentDepsT]):
    """Descriptive runtime instructions for `Freehand`, with the conversation's transcript path resolved per run.

    `id` is set per instance so two `Freehand` copies raise rather than merging silently, matching `_CoderGuidance`.
    """

    extra_instructions: str | None = None
    transcript_path: str | None = None
    meter: bool = True
    resolved_path: str = f'{METADATA_DIR}/{DEFAULT_TRANSCRIPT_SUBDIR}/{TRANSCRIPT_FILENAME}'

    def __post_init__(self) -> None:
        self.id = 'freehand_instructions'

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        return freehand_instructions(
            transcript_path=self.resolved_path,
            meter=self.meter,
            extra=self.extra_instructions,
        )

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        resolved = resolve_transcript_path(self.transcript_path, ctx.conversation_id)
        if resolved == self.resolved_path:
            return self
        return replace(self, resolved_path=resolved)
