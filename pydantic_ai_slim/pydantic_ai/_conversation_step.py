"""How many model requests a conversation has made, which `RunContext.conversation_step` reports.

It's derived from the message history alone, so a run continued or restarted from any prefix of a conversation's
history counts what the original run counted at that point. Each `ModelResponse` is one model request: a request
retried within a step leaves one response, and consecutive requests merged in the history leave the responses alone.
A response that holds only a compaction, like the one a provider's compaction call returns, stands in for the history
it replaced rather than answering a request, so it isn't counted. A compaction records on the message holding its part
how many requests the conversation had made up to that message, so the count carries on past it. The record is the
count itself, not how many requests the compaction removed, so a history that keeps the replaced messages before the
compacted ones, as a `ConversationStore` does, counts the same.
"""

from __future__ import annotations

from collections.abc import Sequence

from . import _utils
from .messages import (
    _PYDANTIC_AI_METADATA_KEY,  # pyright: ignore[reportPrivateUsage]
    CompactionPart,
    ModelMessage,
    ModelResponse,
)

__all__ = ('conversation_requests', 'record_requests')

# Internal, not public API: on the message holding a compaction's part, how many model requests the conversation had
# made up to and including that message.
_REQUESTS_KEY = 'compaction_conversation_requests'


def conversation_requests(messages: Sequence[ModelMessage]) -> int:
    """The number of model requests `messages` shows: the latest compaction's record, plus the responses after it."""
    count = 0
    for message in messages:
        recorded = _recorded_requests(message)
        count = count + _is_answer(message) if recorded is None else recorded
    return count


def record_requests(replaced: Sequence[ModelMessage], compacted: Sequence[ModelMessage], holder_index: int) -> None:
    """Record on the message holding a compaction's part the model requests made up to it.

    That's the requests `replaced` shows, less the responses `compacted` keeps after the holder. A history that made
    no requests yet needs no record: counting its responses already gives 0.
    """
    if not (requests := conversation_requests(replaced)):
        return
    kept_after = sum(_is_answer(message) for message in compacted[holder_index + 1 :])
    holder = compacted[holder_index]
    metadata = holder.metadata or {}
    metadata.setdefault(_PYDANTIC_AI_METADATA_KEY, {})[_REQUESTS_KEY] = requests - kept_after
    holder.metadata = metadata


def _is_answer(message: ModelMessage) -> bool:
    if not isinstance(message, ModelResponse):
        return False
    # An empty response still answered a request.
    return not message.parts or not all(isinstance(part, CompactionPart) for part in message.parts)


def _recorded_requests(message: ModelMessage) -> int | None:
    namespace = (message.metadata or {}).get(_PYDANTIC_AI_METADATA_KEY)
    if _utils.is_str_dict(namespace) and isinstance(recorded := namespace.get(_REQUESTS_KEY), int):
        return recorded
    return None
