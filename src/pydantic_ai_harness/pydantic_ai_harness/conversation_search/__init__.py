"""Conversation search capability: recall over persisted conversation history."""

from pydantic_ai_harness.conversation_search._capability import ConversationSearch
from pydantic_ai_harness.conversation_search._fts import SqliteIndexedHistorySource
from pydantic_ai_harness.conversation_search._logfire import LogfireHistorySource
from pydantic_ai_harness.conversation_search._source import (
    HistoryMatch,
    HistoryMatches,
    HistorySource,
    RunScope,
    RunScopedHistorySource,
    SearchableHistorySource,
    SnapshotHistorySource,
    SnapshotStore,
)
from pydantic_ai_harness.conversation_search._store_source import (
    ConversationScopeFunc,
    ConversationStoreHistorySource,
)
from pydantic_ai_harness.conversation_search._toolset import ConversationSearchToolset, SearchScope, SearchWhen

__all__ = [
    'ConversationScopeFunc',
    'ConversationSearch',
    'ConversationSearchToolset',
    'ConversationStoreHistorySource',
    'HistoryMatch',
    'HistoryMatches',
    'HistorySource',
    'LogfireHistorySource',
    'RunScope',
    'RunScopedHistorySource',
    'SearchScope',
    'SearchWhen',
    'SearchableHistorySource',
    'SnapshotHistorySource',
    'SnapshotStore',
    'SqliteIndexedHistorySource',
]
