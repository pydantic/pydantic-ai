"""Turn a host's annotation records into the parts of one request."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequestPart,
    ModelResponse,
    ModelSource,
    TextPart,
    UserPromptPart,
)
from pydantic_ai_harness.annotations._part import QuotePart, QuoteTarget

# A note names a frame's attributes only when they are plain words, so an emoji would hide the annotation's id.
_REACTION_NAME = re.compile(r'[a-z0-9_]+')
_ID = re.compile(r'[A-Za-z0-9_./:-]{1,256}')


@dataclass(frozen=True, kw_only=True)
class Annotation:
    """A user's reaction or reply to a span of an assistant message, before the model has seen it."""

    id: str
    """A short id, unique in the conversation, such as `q1`: 1 to 256 letters, digits or `_./:-`."""

    quote: str
    """The selected span, verbatim from the assistant's text."""

    reaction: str | None = None
    """The reaction's name in lowercase snake_case, such as `thumbs_up`. Set this or `reply`."""

    reply: str | None = None
    """The user's reply in their own words. Set this or `reaction`."""

    target: QuoteTarget | None = None
    """Where the span was selected, for the host's UI."""


def build_annotation_parts(
    annotations: Sequence[Annotation], *, history: Sequence[ModelMessage], mid_turn: bool = False
) -> list[ModelRequestPart]:
    """Build the request parts that tell the model about `annotations`: reactions first, then replies.

    While a run is working, build them with `mid_turn=True` and pass them to
    [`ctx.enqueue`][pydantic_ai.tools.RunContext.enqueue]. Otherwise put them in the next turn's first
    `ModelRequest`, after the user's prompt, which is where `Annotations` puts them.

    Args:
        annotations: The annotations to deliver.
        history: The conversation, which must still hold each quoted span in an assistant `TextPart`.
        mid_turn: Whether these are delivered while the agent is working, which the model is told.

    Raises:
        UserError: If a quote isn't verbatim assistant text from `history`, or an annotation doesn't hold
            exactly one of a valid reaction and a non-empty reply.
    """
    texts = [
        part.content
        for message in history
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, TextPart)
    ]
    reactions: list[ModelRequestPart] = []
    replies: list[ModelRequestPart] = []
    for annotation in annotations:
        part = _quote_part(annotation, texts, mid_turn=mid_turn)
        if annotation.reply is None:
            reactions.append(part)
        else:
            replies += [part, UserPromptPart(annotation.reply)]
    return reactions + replies


def _quote_part(annotation: Annotation, texts: list[str], *, mid_turn: bool) -> QuotePart:
    """The part quoting `annotation`'s span, once the annotation is complete and the span is in `texts`."""
    reaction, reply = annotation.reaction, annotation.reply
    if not _ID.fullmatch(annotation.id):
        raise UserError(f'Annotation id {annotation.id!r} must be 1 to 256 letters, digits or `_./:-`.')
    if (reaction is None) == (reply is None):
        raise UserError(f'Annotation {annotation.id!r} needs exactly one of `reaction` and `reply`.')
    if reaction is not None and not _REACTION_NAME.fullmatch(reaction):
        raise UserError(f'Annotation {annotation.id!r}: `reaction` is a lowercase snake_case name, not {reaction!r}.')
    if reply is not None and not reply.strip():
        raise UserError(f'Annotation {annotation.id!r} has an empty reply.')
    # The note tells the model it wrote this text, so a quote it never wrote would put words in its mouth.
    if not annotation.quote.strip() or not any(annotation.quote in text for text in texts):
        raise UserError(f'Annotation {annotation.id!r} quotes text that is not in an assistant message.')
    return QuotePart(
        content=annotation.quote,
        source=ModelSource('assistant'),
        id=annotation.id,
        reaction=reaction,
        target=annotation.target,
        sent='mid_turn' if mid_turn else None,
    )
