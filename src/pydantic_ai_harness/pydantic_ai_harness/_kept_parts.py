"""Keep data parts in a conversation: each once, again when it changed, and again after a compaction dropped it."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from pydantic_ai._enqueue import PendingMessagePlacement
from pydantic_ai.messages import DataCapabilityPart, ModelRequest, post_compaction_window
from pydantic_ai.tools import RunContext

PartT = TypeVar('PartT', bound=DataCapabilityPart[str])


@dataclass
class KeptParts(Generic[PartT]):
    """Data parts of one kind a run keeps in the conversation, each found again in history by `key`.

    Checked on every request, as `RepoContext` checks its repository data: a part goes in unless the history the model
    sees already holds one with the same `key` and content. So a conversation records a part once, again when its
    content changed, and again after a compaction or a history processor dropped it. One instance per run.

    `before_model_request` runs once per request step, and what it enqueues lands in that step's request, so the
    history the next step sees holds every part enqueued before it unless something dropped it since.
    """

    parts: Sequence[PartT]
    key: Callable[[PartT], str]

    def enqueue_missing(self, ctx: RunContext[object], *, placement: PendingMessagePlacement = 'append') -> None:
        """Enqueue each part the history the model sees doesn't hold with the same content."""
        if not self.parts:
            return
        kinds = tuple({type(part) for part in self.parts})
        held = {
            self.key(part): part.model_content()
            for message in post_compaction_window(ctx.messages)
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, kinds)
        }
        for part in self.parts:
            if held.get(self.key(part)) != part.model_content():
                ctx.enqueue(part, placement=placement)
