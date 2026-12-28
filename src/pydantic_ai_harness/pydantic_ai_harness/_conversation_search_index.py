"""Shared search-index contract and in-scope BM25 ranking for `ConversationStore` backends.

Kept below both `conversation_store` and `conversation_search` so `ConversationStoreHistorySource`
can delegate to an indexed store without introducing an import cycle.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

from pydantic_ai.messages import ModelMessage, ModelRequest, ToolCallPart, ToolReturnPart
from pydantic_ai_harness._history_bm25 import TOKENIZE_RE, Bm25Params, bm25_score, bm25_scores, compute_idf, tokenize

SEARCH_INDEX_VERSION = 1
"""Index row format version. Bump when extraction, truncation, or tokenization changes."""

MAX_INDEXED_CHARS = 32_768
"""Maximum rendered characters indexed per entry. Bounds index size and stays well under PostgreSQL's tsvector limit."""

MAX_TOKEN_BYTES = 256
"""Maximum UTF-8 byte length of one indexed or queried token (stays well under PostgreSQL's 2 KiB lexeme limit)."""

MAX_INDEX_CANDIDATES = 2_000
"""Maximum Stage-1 matching rows fetched into Python for BM25 reranking per search."""

SELF_TOOL_NAME = 'search_conversation_history'
"""Tool calls and returns for conversation search itself are excluded so past searches do not self-pollute future ones."""

_TRAILING_WORD_RE = re.compile(r'\w+\Z')


@dataclass(frozen=True, kw_only=True)
class IndexedEntryCandidate:
    """One live, in-scope indexed entry that matched at least one query term."""

    entry_id: str
    tokens: str


@dataclass(frozen=True, kw_only=True)
class IndexedSearchResult:
    """Stage-1 index output: matching candidates plus in-scope corpus statistics."""

    candidates: list[IndexedEntryCandidate]
    indexed_live: int
    total_live: int | None
    searchable_live: int
    sum_doc_len: int
    term_dfs: Mapping[str, int] | None = None
    candidates_truncated: bool = False


@runtime_checkable
class IndexedConversationStore(Protocol):
    """Internal seam implemented by `ConversationStore` backends with an opt-in search index."""

    @property
    def has_search_index(self) -> bool:
        """Whether this store maintains and queries a database search index."""
        ...  # pragma: no cover

    async def _query_search_index(
        self,
        query_terms: Sequence[str],
        *,
        scope: str | None,
        conversation_id: str | None,
        run_id: str | None,
    ) -> IndexedSearchResult:
        """Return up to `MAX_INDEX_CANDIDATES` live in-scope entries matching any of `query_terms`, plus stats."""
        ...  # pragma: no cover

    async def _owning_conversations(
        self,
        entry_ids: Sequence[str],
        *,
        scope: str | None,
    ) -> dict[str, list[str]]:
        """Map each `entry_id` to its live in-scope owning conversation ids, newest updated first."""
        ...  # pragma: no cover


def filter_index_tokens(tokens: Sequence[str]) -> list[str]:
    """Drop tokens longer than `MAX_TOKEN_BYTES` UTF-8 bytes so both SQLite and PostgreSQL index them identically."""
    return [token for token in tokens if len(token.encode('utf-8')) <= MAX_TOKEN_BYTES]


def rendered_index_tokens(text: str) -> tuple[str, ...]:
    """Replace NUL bytes with spaces, cap rendered text at a word boundary, and tokenize with `MAX_TOKEN_BYTES` cap."""
    cleaned = text.replace('\x00', ' ')
    if len(cleaned) > MAX_INDEXED_CHARS:
        cut = cleaned[:MAX_INDEXED_CHARS]
        if TOKENIZE_RE.fullmatch(cleaned[MAX_INDEXED_CHARS]):
            cut = _TRAILING_WORD_RE.sub('', cut)
        cleaned = cut
    return tuple(filter_index_tokens(tokenize(cleaned)))


def _is_self_tool_part(part: object) -> bool:
    return isinstance(part, (ToolCallPart, ToolReturnPart)) and part.tool_name == SELF_TOOL_NAME


def strip_self_tool_parts(message: ModelMessage) -> ModelMessage | None:
    """Drop `search_conversation_history` tool calls and returns from `message`, returning `None` if nothing remains."""
    if not any(_is_self_tool_part(part) for part in message.parts):
        return message
    if isinstance(message, ModelRequest):
        kept_req = [part for part in message.parts if not _is_self_tool_part(part)]
        return replace(message, parts=kept_req) if kept_req else None
    kept_res = [part for part in message.parts if not _is_self_tool_part(part)]
    return replace(message, parts=kept_res) if kept_res else None


def query_tokens(query: str) -> list[str]:
    """Deduplicated query terms, NUL-cleaned, tokenized, and length-capped identically to indexed entries."""
    return list(dict.fromkeys(filter_index_tokens(tokenize(query.replace('\x00', ' ')))))


def fts5_or_query(query_terms: Sequence[str]) -> str:
    """Build a SQLite FTS5 `OR` query quoting every term as a string literal."""
    return ' OR '.join('"' + term.replace('"', '""') + '"' for term in query_terms)


def postgres_or_tsquery(query_terms: Sequence[str]) -> str:
    """Build a PostgreSQL `tsquery` string joining single-quoted lexemes with `|`."""
    return ' | '.join("'" + term.replace('\\', '\\\\').replace("'", "''") + "'" for term in query_terms)


def idf_weights(keys: Sequence[str], term_dfs: Sequence[int], searchable_live: int) -> list[tuple[str, float]]:
    """Compute in-scope BM25 IDF weights for each query key with positive document frequency."""
    weighted: list[tuple[str, float]] = []
    for key, df in zip(keys, term_dfs, strict=True):
        if df > 0:
            n = max(searchable_live, df)
            weighted.append((key, math.log((n - df + 0.5) / (df + 0.5) + 1.0)))
    return weighted


def rank_indexed_candidates(
    query_terms: list[str],
    result: IndexedSearchResult,
    params: Bm25Params,
) -> list[str]:
    """Rank Stage-1 candidates by in-scope BM25, descending; ties preserve candidate order."""
    if not query_terms or not result.candidates or result.searchable_live <= 0 or result.sum_doc_len <= 0:
        return []  # pragma: no cover
    term_counts = [Counter(candidate.tokens.split()) for candidate in result.candidates]
    n = max(result.searchable_live, len(result.candidates))
    total_len = max(result.sum_doc_len, sum(counts.total() for counts in term_counts))
    avgdl = total_len / n
    if result.term_dfs is None:
        ranked = bm25_scores(query_terms, term_counts, n, avgdl, params)
    else:
        idf_scores = {term: compute_idf(min(max(result.term_dfs.get(term, 0), 0), n), n) for term in query_terms}
        scored = [
            (index, bm25_score(query_terms, counts, counts.total(), idf_scores, avgdl, params))
            for index, counts in enumerate(term_counts)
        ]
        ranked = sorted(
            ((index, score) for index, score in scored if score > 0), key=lambda item: item[1], reverse=True
        )
    return [result.candidates[index].entry_id for index, _ in ranked]
