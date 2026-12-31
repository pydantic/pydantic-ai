"""Shared search-index contract and in-scope BM25 ranking for `ConversationStore` backends.

Kept below both `conversation_store` and `conversation_search` so `ConversationStoreHistorySource`
can delegate to an indexed store without introducing an import cycle.
"""

from __future__ import annotations

import math
import sqlite3
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Literal, Protocol

from pydantic_ai._state_parts import StatementRecord, rewritten_record_ids, statement_record
from pydantic_ai.messages import (
    AgentInstructionSource,
    AudioUrl,
    BinaryContent,
    CachePoint,
    CapabilityLoadDeltaPart,
    CompactionPart,
    DocumentUrl,
    FilePart,
    ImageUrl,
    InstructionBaselinePart,
    InstructionDeltaPart,
    InstructionId,
    LoadCapabilityCallPart,
    LoadCapabilityReturnPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelSettingsDeltaPart,
    NativeToolCallPart,
    NativeToolReturnPart,
    NativeToolSearchCallPart,
    NativeToolSearchReturnPart,
    OperatorSource,
    OperatorText,
    RetryFeedbackPart,
    RetryInfo,
    SpeechPart,
    StatePart,
    StructuredContent,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    ToolSearchCallPart,
    ToolSearchReturnPart,
    UnknownCapabilityPart,
    UploadedFile,
    UserPromptPart,
    VideoUrl,
)
from pydantic_ai_harness._conversation_search_kinds import CONVERSATION_SEARCH_KIND
from pydantic_ai_harness._history_bm25 import TOKENIZE_RE, Bm25Params, bm25_score, bm25_scores, compute_idf, tokenize
from pydantic_ai_harness.compaction._receipts import CompactionReceiptPart
from pydantic_ai_harness.compaction._reset_compaction import CurrentStatePart, ResetNoticePart
from pydantic_ai_harness.compaction._summary import SUMMARY_METADATA_KEY, SUMMARY_PREFIX

SEARCH_INDEX_SCHEMA_VERSION = 1
"""Manual index row/schema version. Bump when the index table columns or row layout change;
rendering and tokenization changes are detected automatically by `search_index_version()`.
"""

with closing(sqlite3.connect(':memory:')) as _conn:
    FTS5_AVAILABLE = bool(_conn.execute("SELECT sqlite_compileoption_used('ENABLE_FTS5')").fetchone()[0])
"""Whether Python's SQLite was compiled with FTS5 enabled.

Read once at import so constructing an indexed store or source inside a running event loop does no synchronous
SQLite work (which would trigger blocking-I/O checks such as blockbuster).
"""

MAX_INDEXED_CHARS = 32_768
"""Maximum rendered characters indexed per entry. Bounds index size and stays well under PostgreSQL's tsvector limit."""

MAX_TOKEN_BYTES = 256
"""Maximum UTF-8 byte length of one indexed or queried token (stays well under PostgreSQL's 2 KiB lexeme limit)."""

MAX_INDEX_CANDIDATES = 2_000
"""Maximum Stage-1 matching rows fetched into Python for BM25 reranking per search."""


@dataclass(frozen=True, kw_only=True)
class IndexedEntryCandidate:
    """One live, in-scope indexed entry that matched at least one query term."""

    entry_id: str
    tokens: str


@dataclass(frozen=True, kw_only=True)
class MatchingStateRow:
    """One in-scope `StatePart` statement whose tokens matched at least one query term."""

    entry_id: str
    ordinal: int
    record_id: str
    state_kind: str
    state_key: str
    doc_len: int
    tokens: str
    base_doc_len: int
    base_tokens: str


@dataclass(frozen=True, kw_only=True)
class StateMetadataRow:
    """Statement metadata (without tokens) for one live `StatePart` statement of a matching key."""

    entry_id: str
    ordinal: int
    record_id: str
    state_kind: str
    state_key: str
    on_change: Literal['append', 'rewrite']
    withdrawn: bool


@dataclass(frozen=True, kw_only=True)
class IndexedSearchResult:
    """Stage-1 index output: matching candidates plus in-scope corpus statistics."""

    candidates: list[IndexedEntryCandidate]
    indexed_live: int
    total_live: int | None
    searchable_live: int
    sum_doc_len: int
    term_dfs: Mapping[str, int] | None = None


class IndexedSearchBackend(Protocol):
    """Internal search-index backend implemented by `ConversationStore` stores with `search_index=True`."""

    async def query(
        self,
        query_terms: Sequence[str],
        *,
        scope: str | None,
        conversation_id: str | None,
        run_id: str | None,
        since: float | None = None,
        until: float | None = None,
    ) -> IndexedSearchResult:
        """Return up to `MAX_INDEX_CANDIDATES` live in-scope entries matching any of `query_terms`, plus stats."""
        ...  # pragma: no cover

    async def browse_conversations(
        self,
        *,
        scope: str | None,
        conversation_id: str | None,
        since: float | None,
        until: float | None,
        before: float | None = None,
        before_conversation_id: str | None = None,
        limit: int,
    ) -> tuple[list[str], bool] | None:
        """Return up to `limit` live in-scope conversation ids active in `[since, until)`, newest first, plus `has_more`.

        Returns `None` when any in-scope live entry is not indexed at the current version so callers fall back to scanning.
        """
        ...  # pragma: no cover

    async def owning_conversations(
        self,
        entry_ids: Sequence[str],
        *,
        scope: str | None,
    ) -> dict[str, str]:
        """Map each `entry_id` to its newest live in-scope owning conversation id."""
        ...  # pragma: no cover


class IndexedConversationStore(ABC):
    """Internal base for `ConversationStore` implementations with an opt-in search index."""

    @abstractmethod
    def _indexed_search_backend(self) -> IndexedSearchBackend | None:
        """Return the active `IndexedSearchBackend`, or `None` when search indexing is disabled."""
        raise NotImplementedError  # pragma: no cover

    @staticmethod
    def search_backend_of(store: object) -> IndexedSearchBackend | None:
        """Return `store`'s active `IndexedSearchBackend`, if it supports and enabled search indexing."""
        if isinstance(store, IndexedConversationStore):
            return store._indexed_search_backend()
        return None


search_backend = IndexedConversationStore.search_backend_of


def filter_index_tokens(tokens: Sequence[str]) -> list[str]:
    """Drop tokens longer than `MAX_TOKEN_BYTES` UTF-8 bytes so both SQLite and PostgreSQL index them identically."""
    return [token for token in tokens if len(token.encode('utf-8')) <= MAX_TOKEN_BYTES]


def rendered_index_tokens(text: str) -> tuple[str, ...]:
    """Replace NUL bytes with spaces, cap rendered text at a word boundary, and tokenize with `MAX_TOKEN_BYTES` cap."""
    cleaned = text.replace('\x00', ' ')
    if len(cleaned) > MAX_INDEXED_CHARS:
        tokens = tokenize(cleaned[:MAX_INDEXED_CHARS])
        if (
            tokens
            and TOKENIZE_RE.fullmatch(cleaned[MAX_INDEXED_CHARS - 1])
            and TOKENIZE_RE.fullmatch(cleaned[MAX_INDEXED_CHARS])
        ):
            tokens.pop()
    else:
        tokens = tokenize(cleaned)
    return tuple(filter_index_tokens(tokens))


def query_tokens(query: str) -> list[str]:
    """Deduplicated query terms, NUL-cleaned, tokenized, and length-capped identically to indexed entries."""
    return list(dict.fromkeys(filter_index_tokens(tokenize(query.replace('\x00', ' ')))))


def index_texts(
    message: ModelMessage,
    render: Callable[[ModelMessage], str],
) -> tuple[str, list[tuple[StatementRecord, str]]]:
    """Split `message` into base rendered text and `(record, rendered_text)` per `StatePart` statement.

    Withdrawn statements render as empty so Stage 1 indexing and Stage 2 verification stay aligned.
    """
    if not isinstance(message, ModelRequest):
        return render(message), []
    non_state: list[ModelRequestPart] = []
    statements: list[tuple[StatementRecord, str]] = []
    for part in message.parts:
        record = statement_record(part)
        if record is None:
            non_state.append(part)
        else:
            statements.append((record, '' if record.withdrawn else render(ModelRequest(parts=[part]))))
    base_text = render(replace(message, parts=non_state)) if non_state else ''
    return base_text, statements


def index_probe_messages() -> list[ModelMessage]:
    """Fixed probe messages covering every current request and response part kind for search-index fingerprinting."""
    at = datetime(2000, 1, 1, tzinfo=UTC)
    data = BinaryContent(data=b'probe', media_type='image/png')
    return [
        ModelRequest(
            parts=[
                SystemPromptPart(content='probe', timestamp=at),
                SystemPromptPart(content='probe', timestamp=at, scope='request'),
                UserPromptPart(
                    content=[
                        'probe',
                        data,
                        TextContent(content='probe'),
                        StructuredContent(value=1),
                        ImageUrl(url='https://example.com/probe.png'),
                        DocumentUrl(url='https://example.com/probe.pdf'),
                        AudioUrl(url='https://example.com/probe.wav'),
                        VideoUrl(url='https://example.com/probe.mp4'),
                        UploadedFile(file_id='probe.pdf', provider_name='openai'),
                        CachePoint(),
                    ],
                    timestamp=at,
                ),
                SpeechPart(speaker='user', transcript='probe'),
                ToolSearchReturnPart(content={'discovered_tools': []}, tool_call_id='probe', timestamp=at),
                LoadCapabilityReturnPart(content={'message': 'probe'}, tool_call_id='probe', timestamp=at),
                ToolAvailabilityDeltaPart(tools_added=['probe']),
                CapabilityLoadDeltaPart(loaded=['probe']),
                ModelSettingsDeltaPart(settings={}),
                InstructionBaselinePart(instructions=[]),
                CompactionPart(content='probe'),
                # With a payload, so a release that dumps an unknown kind's fields in another order rebuilds the index.
                UnknownCapabilityPart(
                    kind='probe.event',
                    source=OperatorSource(),
                    content='probe',
                    timestamp=at,
                    record_id='probe',
                    data={'probe': 1},
                ),
                # Its words are kept apart from its message's, so a release that tells statements apart differently
                # rebuilds the index.
                StatePart(key='probe', content='probe', source=OperatorSource(), timestamp=at, record_id='probe'),
                ToolReturnPart(tool_name='probe', content={'probe': 1}, tool_call_id='probe', timestamp=at),
                RetryFeedbackPart(content='probe', retry=RetryInfo('model_retry'), timestamp=at),
                InstructionDeltaPart(id=InstructionId(AgentInstructionSource(), name='probe'), content='probe'),
            ]
        ),
        ModelResponse(
            parts=[
                TextPart(content='probe'),
                SpeechPart(speaker='assistant', transcript='probe'),
                CompactionPart(content='probe'),
                ToolSearchCallPart(args={'queries': ['probe']}, tool_call_id='probe'),
                LoadCapabilityCallPart(args={'id': 'probe'}, tool_call_id='probe'),
                NativeToolSearchCallPart(args={'queries': ['probe']}, tool_call_id='probe', provider_name='probe'),
                NativeToolSearchReturnPart(
                    content={'discovered_tools': []}, tool_call_id='probe', provider_name='probe', timestamp=at
                ),
                ThinkingPart(content='probe', signature='probe'),
                ToolCallPart(tool_name='probe', args={'probe': 1}, tool_call_id='probe'),
                NativeToolCallPart(tool_name='probe', args={'probe': 1}, tool_call_id='probe', provider_name='probe'),
                NativeToolReturnPart(
                    tool_name='probe', content={'probe': 1}, tool_call_id='probe', provider_name='probe', timestamp=at
                ),
                FilePart(content=data),
            ],
            model_name='probe',
            timestamp=at,
        ),
        # What compaction writes, each alone, so a release that tells its parts apart differently rebuilds the index.
        *(
            ModelRequest(parts=[part])
            for part in [
                CompactionPart(content='probe', metadata={SUMMARY_METADATA_KEY: True}),
                CompactionPart(content='probe', kind='truncation'),
                SystemPromptPart(content=f'{SUMMARY_PREFIX}probe', timestamp=at),
                CompactionReceiptPart(
                    content=OperatorText('probe'), source=OperatorSource(), timestamp=at, record_id='probe'
                ),
                ResetNoticePart(
                    content=OperatorText('probe'),
                    source=OperatorSource(),
                    number=1,
                    work_log=None,
                    kept_responses=0,
                    timestamp=at,
                    record_id='probe',
                ),
                CurrentStatePart(content='probe', source=OperatorSource(), timestamp=at, record_id='probe'),
            ]
        ),
        # Search tool calls and returns are excluded from indexing; probe both so a release that changes
        # echo filtering invalidates existing indexes.
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='probe',
                    args={'probe': 1},
                    tool_call_id='probe',
                    tool_kind=CONVERSATION_SEARCH_KIND.id,
                )
            ],
            model_name='probe',
            timestamp=at,
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name='probe',
                    content='probe',
                    tool_call_id='probe',
                    tool_kind=CONVERSATION_SEARCH_KIND.id,
                    timestamp=at,
                )
            ]
        ),
    ]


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


def _replaced_records_by_conversation(
    conv_entries: Mapping[str, list[tuple[int, str]]],
    meta_by_entry: Mapping[str, list[StateMetadataRow]],
) -> dict[str, set[str]]:
    replaced_by_conv: dict[str, set[str]] = {}
    for conv_id, positioned in conv_entries.items():
        # Larger `depth` means closer to the root (older in history); sort oldest first, then by part ordinal.
        records = [
            StatementRecord(
                key=(row.state_kind, row.state_key),
                on_change=row.on_change,
                withdrawn=row.withdrawn,
                record_id=row.record_id,
            )
            for _, eid in sorted(positioned, key=lambda item: -item[0])
            for row in sorted(meta_by_entry.get(eid, ()), key=lambda r: r.ordinal)
        ]
        replaced_by_conv[conv_id] = rewritten_record_ids(records)
    return replaced_by_conv


def resolve_matching_state_rows(
    matching_rows: Sequence[MatchingStateRow],
    metadata_rows: Sequence[StateMetadataRow],
    entry_owners: Sequence[tuple[str, str, int]],
) -> tuple[dict[str, tuple[int, str, int, str]], int, int]:
    """Resolve which query-matching `StatePart` rows survive `on_change='rewrite'` in each entry's canonical owner.

    `metadata_rows` carries metadata only (no tokens) for the `(state_kind, state_key)` keys present in
    `matching_rows`. `entry_owners` lists `(entry_id, conversation_id, depth_from_head)` ordered newest
    conversation first. Returns `(surviving_by_entry, extra_searchable_live, extra_sum_doc_len)` where
    `surviving_by_entry` maps each surviving `entry_id` to `(base_doc_len, base_tokens, state_doc_len, state_tokens)`.
    """
    canonical_owner: dict[str, str] = {}
    conv_entries: dict[str, list[tuple[int, str]]] = {}
    for entry_id, conv_id, depth in entry_owners:
        canonical_owner.setdefault(entry_id, conv_id)
        conv_entries.setdefault(conv_id, []).append((depth, entry_id))
    meta_by_entry: dict[str, list[StateMetadataRow]] = {}
    for meta in metadata_rows:
        meta_by_entry.setdefault(meta.entry_id, []).append(meta)
    replaced_by_conv = _replaced_records_by_conversation(conv_entries, meta_by_entry)
    matched_by_entry: dict[str, list[MatchingStateRow]] = {}
    for row in matching_rows:
        matched_by_entry.setdefault(row.entry_id, []).append(row)
    surviving: dict[str, tuple[int, str, int, str]] = {}
    extra_searchable = 0
    extra_doc_len = 0
    for entry_id, rows in matched_by_entry.items():
        owner = canonical_owner.get(entry_id)
        if owner is None:
            continue
        replaced = replaced_by_conv[owner]
        kept = [row for row in sorted(rows, key=lambda r: r.ordinal) if row.record_id not in replaced]
        if not kept:
            continue
        kept_len = sum(row.doc_len for row in kept)
        base_doc_len = rows[0].base_doc_len
        extra_searchable += int(base_doc_len == 0)
        extra_doc_len += kept_len
        surviving[entry_id] = (base_doc_len, rows[0].base_tokens, kept_len, ' '.join(row.tokens for row in kept))
    return surviving, extra_searchable, extra_doc_len


def _merge_state_term_dfs(
    base_term_dfs: Mapping[str, int] | None,
    surviving_state: Mapping[str, tuple[int, str, int, str]],
    term_set: set[str],
) -> dict[str, int] | None:
    if base_term_dfs is None:
        return None
    merged = dict(base_term_dfs)
    for _, base_tokens, _, state_tokens in surviving_state.values():
        base_set: set[str] = set(base_tokens.split())
        for term in (set(state_tokens.split()) & term_set) - base_set:
            merged[term] = merged.get(term, 0) + 1
    return merged


def _cap_merged_candidates(
    merged_candidates: list[IndexedEntryCandidate],
    *,
    query_terms: Sequence[str],
    merged_dfs: Mapping[str, int] | None,
    searchable_live: int,
    max_candidates: int,
) -> list[IndexedEntryCandidate]:
    if len(merged_candidates) <= max_candidates:
        return merged_candidates
    if merged_dfs is not None:
        idf_map = dict(idf_weights(query_terms, [merged_dfs.get(term, 0) for term in query_terms], searchable_live))
        merged_candidates.sort(
            key=lambda cand: sum(idf_map[t] for t in set(cand.tokens.split()) if t in idf_map),
            reverse=True,
        )
    return merged_candidates[:max_candidates]


def merge_state_into_search_result(
    candidates: list[IndexedEntryCandidate],
    *,
    query_terms: Sequence[str],
    surviving_state: Mapping[str, tuple[int, str, int, str]],
    base_term_dfs: Mapping[str, int] | None,
    searchable_live: int,
    max_candidates: int = MAX_INDEX_CANDIDATES,
) -> tuple[list[IndexedEntryCandidate], dict[str, int] | None]:
    """Merge surviving `StatePart` tokens into Stage-1 candidates and full-corpus `term_dfs`, enforcing `max_candidates`."""
    if not surviving_state:
        return candidates, dict(base_term_dfs) if base_term_dfs is not None else None
    term_set = set(query_terms)
    merged_dfs = _merge_state_term_dfs(base_term_dfs, surviving_state, term_set)
    seen_ids = {cand.entry_id for cand in candidates}
    merged_candidates = [
        IndexedEntryCandidate(
            entry_id=cand.entry_id,
            tokens=f'{cand.tokens} {extra[3]}'.strip()
            if (extra := surviving_state.get(cand.entry_id))
            else cand.tokens,
        )
        for cand in candidates
    ]
    for entry_id, (_, base_tokens, _, state_tokens) in surviving_state.items():
        if entry_id not in seen_ids:
            merged_candidates.append(
                IndexedEntryCandidate(entry_id=entry_id, tokens=f'{base_tokens} {state_tokens}'.strip())
            )
    capped = _cap_merged_candidates(
        merged_candidates,
        query_terms=query_terms,
        merged_dfs=merged_dfs,
        searchable_live=searchable_live,
        max_candidates=max_candidates,
    )
    return capped, merged_dfs


def rank_indexed_candidates(
    query_terms: list[str],
    result: IndexedSearchResult,
    params: Bm25Params,
) -> list[str]:
    """Rank Stage-1 candidates by in-scope BM25, descending; ties preserve candidate order."""
    assert query_terms and result.candidates and result.searchable_live > 0 and result.sum_doc_len > 0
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
