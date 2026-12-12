"""Conversation search capability: recall over persisted conversation history."""

from pydantic_ai_harness.conversation_search._capability import ConversationSearch
from pydantic_ai_harness.conversation_search._fts import SqliteIndexedHistorySource
from pydantic_ai_harness.conversation_search._logfire import LogfireHistorySource
from pydantic_ai_harness.conversation_search._source import (
    HistoryMatch,
    HistorySource,
    RunScope,
    RunScopedHistorySource,
    SearchableHistorySource,
    SnapshotHistorySource,
    SnapshotStore,
)
from pydantic_ai_harness.conversation_search._toolset import ConversationSearchToolset, SearchScope

__all__ = [
    'ConversationSearch',
    'ConversationSearchToolset',
    'HistoryMatch',
    'HistorySource',
    'LogfireHistorySource',
    'RunScope',
    'RunScopedHistorySource',
    'SearchScope',
    'SearchableHistorySource',
    'SnapshotHistorySource',
    'SnapshotStore',
    'SqliteIndexedHistorySource',
]
