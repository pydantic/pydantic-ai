"""The history part holding a span the user selected from one of the agent's earlier messages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic_ai.framing import register_tag
from pydantic_ai.messages import DataCapabilityPart

# Registered so a frame that escapes its body, such as `wrap`'s, neutralizes a copy of the quote tag.
register_tag('quote')


@dataclass(frozen=True, kw_only=True)
class QuoteTarget:
    """Where a quoted span was selected, so a UI can find it again. Never sent to the model."""

    run_id: str | None
    """The run that produced the response."""

    response_index: int
    """The response's position among that run's responses."""

    part_index: int
    """The text part's position in the response."""

    start: int
    """Where the span starts in the part's content, as a string offset."""

    end: int
    """Where the span ends, exclusive."""


@dataclass(kw_only=True)
class QuotePart(
    DataCapabilityPart[str],
    namespace='annotations',
    tag='quote',
    attributes=('id', 'reaction', 'sent'),
    note=(
        'The user selected the text in the accompanying {frame} from one of your earlier messages. '
        'A `reaction` attribute is how they reacted to it; without one, their reply follows it. '
        'A `sent="mid_turn"` attribute means they sent it while you were working.'
    ),
):
    """A span of an earlier assistant message that the user reacted or replied to.

    The model gets the span as data in a `<quote>` tag, with a note saying what the user did. A reply is the
    `UserPromptPart` that follows this part. Build these with
    [`build_annotation_parts`][pydantic_ai_harness.annotations.build_annotation_parts], which checks each span
    against the history.
    """

    id: str
    """A short id for the annotation, which the host mints."""

    reaction: str | None = None
    """The name of the user's reaction, such as `thumbs_up`, or `None` for a reply."""

    sent: Literal['mid_turn'] | None = None
    """`'mid_turn'` when the user sent it while the agent was working."""

    target: QuoteTarget | None = None
    """Where the span was selected. Never sent to the model."""
