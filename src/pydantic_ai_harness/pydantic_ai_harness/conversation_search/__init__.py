"""Conversation search capability: recall over persisted conversation history."""

from pydantic_ai_harness._conversation_search_kinds import (
    CONVERSATION_BROWSE_KIND,
    CONVERSATION_READ_KIND,
    CONVERSATION_SEARCH_KIND,
)
from pydantic_ai_harness.conversation_search._capability import ConversationSearch
from pydantic_ai_harness.conversation_search._fts import SqliteIndexedHistorySource
from pydantic_ai_harness.conversation_search._logfire import LogfireHistorySource
from pydantic_ai_harness.conversation_search._scope import HistoryAccess, HistoryAccessScope, ScopeHook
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
from pydantic_ai_harness.conversation_search._store_source import ConversationStoreHistorySource
from pydantic_ai_harness.conversation_search._toolset import (
    ConversationSearchToolset,
    SearchScope,
    SearchWhen,
    TimezoneResolver,
)

__all__ = [
    'CONVERSATION_BROWSE_KIND',
    'CONVERSATION_READ_KIND',
    'CONVERSATION_SEARCH_KIND',
    'ConversationSearch',
    'ConversationSearchToolset',
    'ConversationStoreHistorySource',
    'HistoryAccess',
    'HistoryAccessScope',
    'HistoryMatch',
    'HistoryMatches',
    'HistorySource',
    'LogfireHistorySource',
    'RunScope',
    'RunScopedHistorySource',
    'ScopeHook',
    'SearchScope',
    'SearchWhen',
    'SearchableHistorySource',
    'SnapshotHistorySource',
    'SnapshotStore',
    'SqliteIndexedHistorySource',
    'TimezoneResolver',
]
