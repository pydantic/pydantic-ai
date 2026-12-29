"""Entry text extraction and tokenization for `ConversationStore` search indexes."""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Literal

from pydantic_ai._state_parts import statement_record
from pydantic_ai.conversation_store import ConversationEntry
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    StatePart,
    ToolReturnPart,
    UserSource,
)
from pydantic_ai_harness._conversation_search_index import SEARCH_INDEX_SCHEMA_VERSION, rendered_index_tokens
from pydantic_ai_harness.conversation_search._fts import index_probe_messages
from pydantic_ai_harness.conversation_search._source import without_compaction_artifacts
from pydantic_ai_harness.conversation_search._toolset import format_message


@dataclass(frozen=True, kw_only=True)
class IndexedStateRow:
    """Pre-tokenized search-index payload for one `StatePart` statement on a `ConversationEntry`."""

    entry_id: str
    ordinal: int
    record_id: str
    state_kind: str
    state_key: str
    on_change: Literal['append', 'rewrite']
    withdrawn: bool
    doc_len: int
    tokens: str
    unique_tokens: list[str]


@dataclass(frozen=True, kw_only=True)
class IndexedEntryRow:
    """Pre-tokenized search-index payload for one `ConversationEntry`."""

    entry_id: str
    created_at: datetime | None
    run_id: str | None
    doc_len: int
    tokens: str
    unique_tokens: list[str]
    statements: tuple[IndexedStateRow, ...] = ()


def _message_timestamp(message: ModelMessage) -> datetime | None:
    if message.timestamp is not None:
        return message.timestamp
    for part in message.parts:
        timestamp = getattr(part, 'timestamp', None)
        if isinstance(timestamp, datetime):
            return timestamp
    return None


def index_entry(entry: ConversationEntry) -> IndexedEntryRow:
    """Build the search-index row (and any `StatePart` statement rows) for one `ConversationEntry`.

    Excludes compaction artifacts. `StatePart` statements are extracted separately so `on_change='rewrite'`
    visibility can be resolved per conversation at search time without mutating shared entry rows.
    """
    cleaned = without_compaction_artifacts([entry.message])
    if not cleaned:
        return IndexedEntryRow(
            entry_id=entry.id,
            created_at=_message_timestamp(entry.message),
            run_id=entry.message.run_id,
            doc_len=0,
            tokens='',
            unique_tokens=[],
        )
    message = cleaned[0]
    statements: list[IndexedStateRow] = []
    if isinstance(message, ModelRequest):
        non_state: list[ModelRequestPart] = []
        for part in message.parts:
            record = statement_record(part)
            if record is None:
                non_state.append(part)
            else:
                stmt_tokens = (
                    () if record.withdrawn else rendered_index_tokens(format_message(ModelRequest(parts=[part])))
                )
                statements.append(
                    IndexedStateRow(
                        entry_id=entry.id,
                        ordinal=len(statements),
                        record_id=record.record_id,
                        state_kind=record.key[0],
                        state_key=record.key[1],
                        on_change=record.on_change,
                        withdrawn=record.withdrawn,
                        doc_len=len(stmt_tokens),
                        tokens=' '.join(stmt_tokens),
                        unique_tokens=list(dict.fromkeys(stmt_tokens)),
                    )
                )
        base_tokens = rendered_index_tokens(format_message(replace(message, parts=non_state))) if non_state else ()
    else:
        base_tokens = rendered_index_tokens(format_message(message))
    return IndexedEntryRow(
        entry_id=entry.id,
        created_at=_message_timestamp(entry.message),
        run_id=entry.message.run_id,
        doc_len=len(base_tokens),
        tokens=' '.join(base_tokens),
        unique_tokens=list(dict.fromkeys(base_tokens)),
        statements=tuple(statements),
    )


def index_entries(entries: Sequence[ConversationEntry]) -> list[IndexedEntryRow]:
    """Build search-index rows for a batch of `ConversationEntry` objects."""
    return [index_entry(entry) for entry in entries]


@functools.cache
def search_index_version() -> str:
    """Self-fingerprinting index version combining `SEARCH_INDEX_SCHEMA_VERSION` with shared probe output.

    Hashes `index_entry` across `index_probe_messages()` (shared with `SqliteIndexedHistorySource`) plus
    store-specific `StatePart` rewrite/withdrawal and file-content `ToolReturnPart` probes, so any release
    that changes rendering, tokenization, compaction filtering, or statement splitting automatically
    invalidates older rows and prompts `reindex_search()`.
    """
    probe_messages = [
        *index_probe_messages(),
        ModelRequest(
            parts=[
                StatePart(key='probe_rw', content='probe rewrite', source=UserSource(), on_change='rewrite'),
                StatePart(key='probe_rw', content='', source=UserSource(), on_change='rewrite', withdrawn=True),
                ToolReturnPart(
                    tool_name='probe_file',
                    content=BinaryContent(data=b'probe', media_type='image/png'),
                    tool_call_id='probe_file',
                ),
            ]
        ),
    ]
    probes = [
        ConversationEntry(id=f'p{idx}', parent_id=None if idx == 0 else f'p{idx - 1}', message=msg)
        for idx, msg in enumerate(probe_messages)
    ]
    payload = [
        {
            'tokens': row.tokens,
            'statements': [(s.state_kind, s.state_key, s.on_change, s.withdrawn, s.tokens) for s in row.statements],
        }
        for row in index_entries(probes)
    ]
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return f'{SEARCH_INDEX_SCHEMA_VERSION}-{digest}'
