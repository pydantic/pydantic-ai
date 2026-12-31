"""Tool kinds of `ConversationSearch`'s tools, so search indexing and rendering can recognize them whatever they are named.

A leaf module: `_conversation_search_index` includes these kinds in its index probes, and `conversation_search`
registers and filters them, so neither can import the kinds from the other without a cycle.
Each kind id is stored in every message history that records a call, so it cannot change later.
"""

from __future__ import annotations

from pydantic_ai import ToolKind

CONVERSATION_SEARCH_KIND = ToolKind('conversation_search', 'search_conversation_history')
"""The kind of `ConversationSearch`'s `search_conversation_history` tool, whatever it is named.

Its calls and returns are excluded from search indexing and recalled excerpts so past searches do not echo back."""

CONVERSATION_READ_KIND = ToolKind('conversation_search', 'read_conversation_history')
"""The kind of `ConversationSearch`'s `read_conversation_history` tool, whatever it is named.

Its calls and returns are excluded from search indexing and recalled excerpts, and its bounded pages are exempt from
`ToolOutputLimits`."""

CONVERSATION_BROWSE_KIND = ToolKind('conversation_search', 'browse_conversation_history')
"""The kind of `ConversationSearch`'s `browse_conversation_history` tool, whatever it is named.

Its calls and returns are excluded from search indexing and recalled excerpts, and its bounded pages are exempt from
`ToolOutputLimits`."""
