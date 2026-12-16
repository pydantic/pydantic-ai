"""How many model requests a conversation has made, which `RunContext.conversation_step` reports.

It's derived from the message history alone, so a run continued or restarted from any prefix of a conversation's
history counts what the original run counted at that point. Each `ModelResponse` is one model request: a request
retried within a step leaves one response, and consecutive requests merged in the history leave the responses alone.
A response that holds only a compaction, like the one a provider's compaction call returns, stands in for the history
it replaced rather than answering a request, so it isn't counted. A compaction records how many requests it replaced
on the message holding its part, so the count carries on past it.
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

__all__ = ('conversation_requests', 'record_replaced_requests')

# Internal, not public API: on the message holding a compaction's part, how many more model requests the history the
# compaction replaced showed than the compacted history does.
_REPLACED_REQUESTS_KEY = 'compaction_replaced_requests'


def conversation_requests(messages: Sequence[ModelMessage]) -> int:
    """The number of model requests `messages` shows: its responses, plus the requests its compactions replaced."""
    return sum(_is_answer(message) + _replaced_requests(message) for message in messages)


def record_replaced_requests(
    holder: ModelMessage, replaced: Sequence[ModelMessage], compacted: Sequence[ModelMessage]
) -> None:
    """Record on the message holding a compaction's part the model requests `compacted` no longer shows of `replaced`."""
    if missing := conversation_requests(replaced) - conversation_requests(compacted):
        metadata = holder.metadata or {}
        metadata.setdefault(_PYDANTIC_AI_METADATA_KEY, {})[_REPLACED_REQUESTS_KEY] = (
            _replaced_requests(holder) + missing
        )
        holder.metadata = metadata


def _is_answer(message: ModelMessage) -> bool:
    if not isinstance(message, ModelResponse):
        return False
    # An empty response still answered a request.
    return not message.parts or not all(isinstance(part, CompactionPart) for part in message.parts)


def _replaced_requests(message: ModelMessage) -> int:
    namespace = (message.metadata or {}).get(_PYDANTIC_AI_METADATA_KEY)
    if _utils.is_str_dict(namespace) and isinstance(replaced := namespace.get(_REPLACED_REQUESTS_KEY), int):
        return replaced
    return 0
