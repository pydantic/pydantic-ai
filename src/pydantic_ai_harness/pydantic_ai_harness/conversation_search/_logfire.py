"""`LogfireHistorySource`: search an agent's past runs in the traces it already sends to Logfire.

An instrumented agent run span carries the run's whole message history so far in `pydantic_ai.all_messages`, the
index where the run's own messages start in `pydantic_ai.new_message_index`, and the conversation in
`gen_ai.conversation.id`. This source queries those spans through the Logfire query API, so nothing is copied or
indexed locally: Logfire narrows the runs, and the matching messages are ranked here.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol, cast

import anyio.to_thread

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    NativeToolCallPart,
    NativeToolReturnPart,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai_harness._history_bm25 import Bm25Params, bm25_scores, tokenize
from pydantic_ai_harness.conversation_search._source import HistoryMatch
from pydantic_ai_harness.conversation_search._toolset import DEFAULT_BM25_B, DEFAULT_BM25_K1, format_message
from pydantic_ai_harness.step_persistence import RunRecord

__all__ = ['LogfireHistorySource']

DEFAULT_LOOKBACK = timedelta(days=30)
DEFAULT_MAX_RUNS = 20
MIN_SELECTING_TERM_LENGTH = 3
MAX_LISTED_RUNS = 10_000
# A run id is the run span's id, 16 lowercase hex characters.
_SPAN_ID = re.compile(r'[0-9a-f]{16}')


class _AsyncQueryClient(Protocol):
    """The part of `logfire.query_client.AsyncLogfireQueryClient` this source uses (not the synchronous client)."""

    async def query_json_rows(
        self,
        sql: str,
        *,
        min_timestamp: datetime,
        max_timestamp: datetime | None = None,
        limit: int | None = None,
    ) -> Mapping[str, object]: ...  # pragma: no cover


def _valid_run_id(run_id: str | None) -> bool:
    """Whether `run_id` can be a span id.

    The Logfire query API takes no bound parameters, so the model-supplied run id is checked here before it is quoted
    into the SQL; anything else matches no run.
    """
    return run_id is None or _SPAN_ID.fullmatch(run_id) is not None


def _literal(value: str) -> str:
    """Quote `value` as a SQL string literal."""
    return "'" + value.replace("'", "''") + "'"


def _json(value: object) -> object:
    """Logfire returns a JSON attribute either decoded or as its JSON text."""
    if isinstance(value, str):
        try:
            return cast(object, json.loads(value))
        except ValueError:
            return value
    return value


def _text(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value, default=str)


def _list(value: object) -> list[object]:
    return cast(list[object], value) if isinstance(value, list) else []


def _dicts(value: object) -> list[dict[str, object]]:
    return [cast(dict[str, object], item) for item in _list(value) if isinstance(item, dict)]


def _str_or_none(value: object) -> str | None:
    return None if value is None else str(value)


def _response_part(part: dict[str, object]) -> ModelResponsePart:
    kind = part.get('type')
    if kind == 'text':
        return TextPart(content=_text(part.get('content', '')))
    if kind == 'thinking':
        return ThinkingPart(content=_text(part.get('content', '')))
    if kind == 'tool_call':
        call_type = NativeToolCallPart if part.get('builtin') else ToolCallPart
        return call_type(
            tool_name=str(part.get('name', '')),
            args=_arguments(part.get('arguments')),
            tool_call_id=str(part.get('id', '')),
        )
    if kind == 'tool_call_response':
        # A native tool's result (web search, code execution) is part of the model's response.
        return NativeToolReturnPart(
            tool_name=str(part.get('name', '')), content=part.get('result'), tool_call_id=str(part.get('id', ''))
        )
    return TextPart(content=f'[{kind}]')


def _arguments(value: object) -> dict[str, object] | str | None:
    if isinstance(value, dict):
        return cast(dict[str, object], value)
    return value if isinstance(value, str) else None


def _request_part(part: dict[str, object], role: object) -> ModelRequestPart:
    kind = part.get('type')
    if kind == 'tool_call_response':
        return ToolReturnPart(
            tool_name=str(part.get('name', '')), content=part.get('result'), tool_call_id=str(part.get('id', ''))
        )
    if kind == 'text' and role == 'system':
        return SystemPromptPart(content=_text(part.get('content', '')))
    if kind == 'text':
        return UserPromptPart(content=_text(part.get('content', '')))
    return UserPromptPart(content=f'[{kind}]')


def otel_to_messages(otel_messages: object) -> list[ModelMessage]:
    """Rebuild `ModelMessage`s from the gen_ai message format of `pydantic_ai.all_messages`.

    The format keeps the text, tool calls, tool results and thinking of each message, not every field of the original
    parts, so the result is for reading and searching, not for continuing a run. Parts the format holds by reference
    (images, files) become a short text placeholder. Every stored entry yields one message, an empty one if it holds no
    parts, so a message's position matches its position in the stored history.
    """
    messages: list[ModelMessage] = []
    for entry in _list(otel_messages):
        message = cast(dict[str, object], entry) if isinstance(entry, dict) else {}
        role = message.get('role')
        parts = _dicts(message.get('parts'))
        if role == 'assistant':
            messages.append(ModelResponse(parts=[_response_part(part) for part in parts]))
        else:
            messages.append(ModelRequest(parts=[_request_part(part, role) for part in parts]))
    return messages


@dataclass(frozen=True)
class _Run:
    span_id: str
    conversation_id: str | None
    messages: list[ModelMessage]


class LogfireHistorySource:
    """A `SearchableHistorySource` over the agent run spans an instrumented agent sends to Logfire.

    Pass it to `ConversationSearch` to let an agent search its own past runs where they already are, with nothing
    stored or indexed locally:

    ```python
    from logfire.query_client import AsyncLogfireQueryClient

    from pydantic_ai_harness.conversation_search import ConversationSearch, LogfireHistorySource

    client = AsyncLogfireQueryClient(read_token=...)
    search = ConversationSearch(LogfireHistorySource(client, service_name='support-agent'), scope='all')
    ```

    Scope is fixed by the application, never by the model: every query is restricted to `service_name`, and to
    `agent_name` and `conversation_ids` when given. To recall earlier conversations ("what did we decide last week"),
    use `ConversationSearch(..., scope='all')`, with `conversation_ids` as the allowlist when users must not see each
    other's conversations; `scope='conversation'` only searches the calling run's own conversation.

    A Logfire read token can read the whole project, so the token, not this source, is the security boundary: use it
    for your own agents, or one tenant per project. Don't point it at a project that holds other users' or tenants'
    traces, or private work you wouldn't show the model.

    Matching runs in Logfire is a substring match on the stored history, so the search covers every message that
    reached Logfire, with no limit on how many are scanned. Conversations holding more of the query's words are read
    first, one run each, since a later run carries the earlier runs' messages again.

    Logfire stores each run's history as it stood when the run ended, so messages a compaction dropped during that run
    are not searchable, and `run_history` returns the summary that replaced them. When an agent compacts within a run,
    use `StepPersistence` with `SqliteIndexedHistorySource` instead.
    """

    def __init__(
        self,
        client: _AsyncQueryClient,
        *,
        service_name: str,
        agent_name: str | None = None,
        conversation_ids: Collection[str] | None = None,
        lookback: timedelta = DEFAULT_LOOKBACK,
        max_runs: int = DEFAULT_MAX_RUNS,
    ) -> None:
        """Create the source.

        Args:
            client: A Logfire query client, such as `logfire.query_client.AsyncLogfireQueryClient(read_token=...)`.
            service_name: Only runs from this service (`service_name` in Logfire) are searched.
            agent_name: Only runs of this agent (`gen_ai.agent.name`) are searched, when given.
            conversation_ids: Only these conversations are searched, when given. An empty collection searches nothing.
            lookback: How far back to search.
            max_runs: The most runs read per search, one per conversation, those holding the most query words first.
                Each is a whole conversation's history, so this bounds the work and memory a search takes.
        """
        if not service_name:
            raise UserError('`LogfireHistorySource` needs a `service_name`, so a search never spans every service.')
        if max_runs < 1:
            raise UserError('`max_runs` must be positive.')
        self._client = client
        self._lookback = lookback
        self._max_runs = max_runs
        conditions = [
            # Run spans of instrumentation version 3 and later; version 2 named them 'agent run'.
            "span_name LIKE 'invoke_agent%'",
            f'service_name = {_literal(service_name)}',
            "attributes->>'pydantic_ai.all_messages' IS NOT NULL",
        ]
        if agent_name is not None:
            conditions.append(f"attributes->>'gen_ai.agent.name' = {_literal(agent_name)}")
        if conversation_ids is not None:
            ids = sorted(set(conversation_ids))
            conditions.append(
                f"attributes->>'gen_ai.conversation.id' IN ({', '.join(map(_literal, ids))})" if ids else 'FALSE'
            )
        self._scope = ' AND '.join(conditions)

    async def _query(self, sql: str, limit: int) -> list[dict[str, object]]:
        now = datetime.now(UTC)
        result = await self._client.query_json_rows(sql, min_timestamp=now - self._lookback, limit=limit)
        return _dicts(result.get('rows'))

    def _where(self, conversation_id: str | None, run_id: str | None) -> str:
        where = self._scope
        if conversation_id is not None:
            where += f" AND attributes->>'gen_ai.conversation.id' = {_literal(conversation_id)}"
        if run_id is not None:
            where += f' AND span_id = {_literal(run_id)}'
        return where

    async def search(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> list[HistoryMatch]:
        """Return up to `limit` BM25-ranked matches for `query` from the conversations holding the most of its words."""
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms or not _valid_run_id(run_id):
            return []
        text = "lower(attributes->>'pydantic_ai.all_messages')"
        # Words under 3 characters ("we", "a") match nearly every run, so they don't select runs, unless nothing else
        # is left. They still count in the ranking below.
        selecting = [term for term in terms if len(term) >= MIN_SELECTING_TERM_LENGTH] or terms
        held = [f'CASE WHEN strpos({text}, {_literal(term)}) > 0 THEN 1 ELSE 0 END' for term in selecting]
        hits = '(' + ' + '.join(held) + ')'
        conversation = "coalesce(attributes->>'gen_ai.conversation.id', span_id)"
        # Conversations holding more of the query's words come first, so a common word can't fill `max_runs` with
        # recent conversations and push out an older one that holds the rare words. Within a conversation, the run
        # holding the most words is read, the newest on a tie: later runs carry the earlier runs' messages again.
        sql = (
            'SELECT span_id, conversation_id, messages FROM ('
            f"SELECT span_id, attributes->>'gen_ai.conversation.id' AS conversation_id, "
            f"attributes->'pydantic_ai.all_messages' AS messages, start_timestamp, {hits} AS hits, "
            f'row_number() OVER (PARTITION BY {conversation} ORDER BY {hits} DESC, start_timestamp DESC) AS best '
            f'FROM records WHERE {self._where(conversation_id, run_id)} AND {hits} > 0'
            ') AS runs WHERE best = 1 ORDER BY hits DESC, start_timestamp DESC'
        )
        rows = await self._query(sql, self._max_runs)
        # Rebuilding and ranking whole histories is CPU work, so it runs off the event loop.
        return await anyio.to_thread.run_sync(_rank_rows, rows, terms, limit, context_lines)

    async def list_runs(self) -> list[RunRecord]:
        """Return the newest `MAX_LISTED_RUNS` runs in scope, oldest first, identified by their span id."""
        sql = (
            "SELECT span_id, attributes->>'gen_ai.conversation.id' AS conversation_id, "
            "attributes->>'gen_ai.agent.name' AS agent_name, start_timestamp "
            f'FROM records WHERE {self._scope} ORDER BY start_timestamp DESC'
        )
        return [
            RunRecord(
                run_id=str(row['span_id']),
                conversation_id=_str_or_none(row.get('conversation_id')),
                agent_name=_str_or_none(row.get('agent_name')),
                started_at=datetime.fromisoformat(str(row['start_timestamp'])),
            )
            for row in reversed(await self._query(sql, MAX_LISTED_RUNS))
        ]

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:
        """Return the messages the run added, from its span's history. An unknown or out-of-scope `run_id` yields `[]`.

        The history is the run's as it stood when the run ended: if a compaction ran during the run, this holds its
        summary, not the messages it dropped.
        """
        if not _valid_run_id(run_id):
            return []
        sql = (
            "SELECT attributes->'pydantic_ai.all_messages' AS messages, "
            "attributes->>'pydantic_ai.new_message_index' AS new_index "
            f'FROM records WHERE {self._where(None, run_id)}'
        )
        rows = await self._query(sql, 1)
        if not rows:
            return []
        new_index = int(str(rows[0].get('new_index') or 0))
        return otel_to_messages(_list(_json(rows[0].get('messages')))[new_index:])


def _rank_rows(rows: list[dict[str, object]], terms: list[str], limit: int, context_lines: int) -> list[HistoryMatch]:
    runs = [
        _Run(
            str(row['span_id']), _str_or_none(row.get('conversation_id')), otel_to_messages(_json(row.get('messages')))
        )
        for row in rows
    ]
    return _rank(runs, terms, limit, context_lines)


def _rank(runs: Sequence[_Run], terms: list[str], limit: int, context_lines: int) -> list[HistoryMatch]:
    """Rank the messages of `runs` against `terms` and return windows around the best, without repeating a message.

    Messages are ranked on the text a match shows, as in the other sources: thinking is not searched, so a run the
    SQL selected only for a word in its thinking returns no match rather than an excerpt that does not show it.
    """
    documents = [
        (run_index, position, Counter(tokenize(format_message(message, terms=None))))
        for run_index, run in enumerate(runs)
        for position, message in enumerate(run.messages)
    ]
    if not documents:
        return []
    candidates = [document for document in documents if any(term in document[2] for term in terms)]
    avgdl = sum(counts.total() for _, _, counts in documents) / len(documents)
    ranked = bm25_scores(
        terms,
        [counts for _, _, counts in candidates],
        len(documents),
        avgdl,
        Bm25Params(k1=DEFAULT_BM25_K1, b=DEFAULT_BM25_B),
    )
    matches: list[HistoryMatch] = []
    shown: dict[int, set[int]] = {}
    for index, _ in ranked:
        if len(matches) == limit:
            break
        run_index, position, _ = candidates[index]
        run_shown = shown.setdefault(run_index, set())
        if position in run_shown:
            continue
        run = runs[run_index]
        start, end = _window(position, len(run.messages), context_lines, run_shown)
        run_shown.update(range(start, end))
        matches.append(
            HistoryMatch(
                messages=run.messages[start:end],
                conversation_id=run.conversation_id,
                run_id=run.span_id,
                first_index=start,
            )
        )
    return matches


def _window(position: int, size: int, context_lines: int, shown: set[int]) -> tuple[int, int]:
    """The window around `position`, stopping short of messages an earlier match already showed, so none repeats."""
    start = max(max((p for p in shown if p < position), default=-1) + 1, position - context_lines)
    end = min(min((p for p in shown if p > position), default=size), position + context_lines + 1)
    return start, end
