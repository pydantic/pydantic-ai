"""Entry text extraction and tokenization for `ConversationStore` search indexes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from pydantic_ai.conversation_store import ConversationEntry
from pydantic_ai.messages import ModelMessage
from pydantic_ai_harness._conversation_search_index import (
    rendered_index_tokens,
    strip_self_tool_parts,
)
from pydantic_ai_harness.conversation_search._source import without_compaction_artifacts
from pydantic_ai_harness.conversation_search._toolset import format_message


@dataclass(frozen=True, kw_only=True)
class IndexedEntryRow:
    """Pre-tokenized search-index payload for one `ConversationEntry`."""

    entry_id: str
    created_at: datetime | None
    run_id: str | None
    doc_len: int
    tokens: str
    unique_tokens: list[str]


def _message_timestamp(message: ModelMessage) -> datetime | None:
    if message.timestamp is not None:
        return message.timestamp
    for part in message.parts:
        timestamp = getattr(part, 'timestamp', None)
        if isinstance(timestamp, datetime):
            return timestamp
    return None


def message_index_tokens(message: ModelMessage) -> tuple[str, ...]:
    """Extract and tokenize searchable text for one message.

    Excludes compaction artifacts and `search_conversation_history` tool calls/returns, replaces NUL bytes with spaces,
    caps rendered text at a word boundary to `MAX_INDEXED_CHARS`, and drops tokens over `MAX_TOKEN_BYTES`.
    """
    cleaned = without_compaction_artifacts([message])
    if not cleaned:
        return ()
    candidate = strip_self_tool_parts(cleaned[0])
    if candidate is None:
        return ()
    return rendered_index_tokens(format_message(candidate))


def index_entry(entry: ConversationEntry) -> IndexedEntryRow:
    """Build the search-index row for one `ConversationEntry`."""
    tokens = message_index_tokens(entry.message)
    return IndexedEntryRow(
        entry_id=entry.id,
        created_at=_message_timestamp(entry.message),
        run_id=entry.message.run_id,
        doc_len=len(tokens),
        tokens=' '.join(tokens),
        unique_tokens=list(dict.fromkeys(tokens)),
    )


def index_entries(entries: Sequence[ConversationEntry]) -> list[IndexedEntryRow]:
    """Build search-index rows for a batch of `ConversationEntry` objects."""
    return [index_entry(entry) for entry in entries]
