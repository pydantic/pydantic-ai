"""Conversation search capability: recall over persisted conversation history."""

from pydantic_ai_harness.conversation_search._capability import ConversationSearch
from pydantic_ai_harness.conversation_search._fts import SqliteIndexedHistorySource
from pydantic_ai_harness.conversation_search._source import (
    HistoryMatch,
    HistoryMatches,
    HistorySource,
    HistorySourceResolver,
    SearchableHistorySource,
    SnapshotHistorySource,
    SnapshotStore,
)
from pydantic_ai_harness.conversation_search._store_source import ConversationStoreHistorySource
from pydantic_ai_harness.conversation_search._toolset import ConversationSearchToolset, SearchScope, SearchWhen

__all__ = [
    'ConversationSearch',
    'ConversationSearchToolset',
    'ConversationStoreHistorySource',
    'HistoryMatch',
    'HistoryMatches',
    'HistorySource',
    'HistorySourceResolver',
    'SearchScope',
    'SearchWhen',
    'SearchableHistorySource',
    'SnapshotHistorySource',
    'SnapshotStore',
    'SqliteIndexedHistorySource',
]
