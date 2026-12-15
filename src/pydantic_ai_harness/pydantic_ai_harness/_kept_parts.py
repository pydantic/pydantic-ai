"""Keep data parts in a conversation: each once, again when it changed, and again after a compaction dropped it."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic_ai._enqueue import PendingMessagePlacement
from pydantic_ai.messages import (
    CompactionPart,
    DataCapabilityPart,
    ModelMessage,
    ModelRequest,
    post_compaction_window,
)
from pydantic_ai.tools import RunContext

PartT = TypeVar('PartT', bound=DataCapabilityPart[Any])


@dataclass
class KeptParts(Generic[PartT]):
    """Data parts of one kind a run keeps in the conversation, each found again in history by `key`.

    Checked on every request, as `RepoContext` checks its repository data: a part goes in unless the history the model
    sees already holds one with the same `key` and content. So a conversation records a part once, again when its
    content changed, and again after a compaction dropped it. One instance per run.
    """

    parts: Sequence[PartT]
    key: Callable[[PartT], str]
    _pending: set[str] = field(default_factory=set[str], init=False)
    """The keys enqueued for the request being sent, so a hook that runs again for it doesn't enqueue them twice."""
    _step: int | None = field(default=None, init=False)
    _compaction: CompactionPart | None = field(default=None, init=False)
    """The latest compaction checked against, after which an enqueued part may be gone."""

    def enqueue_missing(self, ctx: RunContext[Any], *, placement: PendingMessagePlacement = 'append') -> None:
        """Enqueue each part the history the model sees doesn't hold with the same content."""
        if not self.parts:
            return
        compaction = _latest_compaction(ctx.messages)
        if self._step != ctx.run_step or compaction is not self._compaction:
            self._step = ctx.run_step
            self._pending.clear()
            self._compaction = compaction
        kinds = tuple({type(part) for part in self.parts})
        held = {
            self.key(part): part.model_content()
            for message in post_compaction_window(ctx.messages)
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, kinds)
        }
        for part in self.parts:
            key = self.key(part)
            if held.get(key) == part.model_content():
                self._pending.discard(key)
            # Enqueued parts land in the request being sent, so one is only still pending when this hook runs again
            # for that same request, as after an earlier hook's retry.
            elif key not in self._pending:  # pragma: no branch
                self._pending.add(key)
                ctx.enqueue(part, placement=placement)


def _latest_compaction(messages: Sequence[ModelMessage]) -> CompactionPart | None:
    for message in reversed(messages):
        for part in reversed(message.parts):
            if isinstance(part, CompactionPart):
                return part
    return None
