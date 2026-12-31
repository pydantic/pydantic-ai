"""`LogfireHistorySource`: search an agent's past runs in the traces it already sends to Logfire.

An instrumented agent run span carries the run's whole message history so far in `pydantic_ai.all_messages`, the
index where the run's own messages start in `pydantic_ai.new_message_index`, and the conversation in
`gen_ai.conversation.id`. This source queries those spans through the Logfire query API, so nothing is copied or
indexed locally: Logfire narrows the runs, and the matching messages are ranked here.
"""

from __future__ import annotations

import copy
import inspect
import json
import uuid
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import anyio.to_thread
from opentelemetry.trace import NoOpTracer
from pydantic import TypeAdapter, ValidationError

from pydantic_ai import RunContext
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
from pydantic_ai_harness.compaction._summary import SUMMARY_PREFIX
from pydantic_ai_harness.conversation_search._browse import (
    BoundTimelineBackend,
    BrowseResult,
    HistoryTurn,
    TimelineBackend,
    TimeWindow,
    TurnKey,
    datetime_to_us,
    extract_turns,
    format_timestamp,
    us_to_datetime,
)
from pydantic_ai_harness.conversation_search._read import (
    BoundReadBackend,
    LocatedHistory,
    LocatedMessage,
    ReadableBackend,
    RunRef,
    SearchHit,
    StoreRef,
    encode_run_ref,
    message_fingerprint,
)
from pydantic_ai_harness.conversation_search._source import HistoryMatch, RunScope
from pydantic_ai_harness.conversation_search._toolset import DEFAULT_BM25_B, DEFAULT_BM25_K1, format_message
from pydantic_ai_harness.step_persistence import RunRecord

if TYPE_CHECKING:
    import logfire
    from logfire.query_client import AsyncLogfireQueryClient

__all__ = ['LogfireHistorySource']

DEFAULT_LOOKBACK = timedelta(days=30)
DEFAULT_MAX_RUNS = 20
MIN_SELECTING_TERM_LENGTH = 3
# The trace format's own keys and values, which the stored history of nearly every run holds.
_FORMAT_WORDS = frozenset(
    {'role', 'parts', 'type', 'content', 'text', 'user', 'assistant', 'system', 'name', 'arguments', 'result'}
)
_NOT_RECORDED = '[content not recorded]'
"""Stands in for what a run recorded with `include_content=False` left out, so it doesn't read as an empty value."""
MAX_LISTED_RUNS = 10_000
_RUN_ID = "attributes->>'gen_ai.agent.call.id'"
"""The agent's run id (`ctx.run_id`), which the run span records: the id `list_runs` returns and `run_history` takes."""
_CONVERSATION_ID = "nullif(attributes->>'gen_ai.conversation.id', '')"
"""The run's conversation id. Instrumentation records a run without one as `''`, which this reads as none."""
_DATETIME_ADAPTER = TypeAdapter(datetime)


class _AsyncQueryClient(Protocol):
    """The part of `logfire.query_client.AsyncLogfireQueryClient` this source uses (not the synchronous client)."""

    async def query_json_rows(
        self,
        sql: str,
        *,
        min_timestamp: datetime,
        max_timestamp: datetime | None = None,
        limit: int | None = None,
        environment: str | list[str] | None = None,
    ) -> Mapping[str, object]: ...  # pragma: no cover


_MISSING_LOGFIRE = (
    '`LogfireHistorySource` needs `logfire>=5.0.0` to read its configuration and query Logfire: install it with '
    '`pip install "pydantic-ai-harness[logfire]" "logfire>=5.0.0"` or '
    '`uv add "pydantic-ai-harness[logfire]" "logfire>=5.0.0"`, or pass your own `client` with a `service_name`.'
)


def _instance(instance: logfire.Logfire | None) -> logfire.Logfire:
    if instance is not None:
        return instance
    try:
        import logfire
    except ImportError as e:
        raise UserError(_MISSING_LOGFIRE) from e

    return logfire.DEFAULT_LOGFIRE_INSTANCE


def _configured_service(instance: logfire.Logfire | None) -> str:
    return _instance(instance).config.service_name or ''


def _configured_environment(instance: logfire.Logfire | None) -> str | None:
    return _instance(instance).config.environment or None


def _client_from_logfire(instance: logfire.Logfire | None) -> AsyncLogfireQueryClient:
    """A query client authenticated with the project API key the Logfire instance was configured with."""
    config = _instance(instance).config
    try:
        from logfire.query_client import AsyncLogfireQueryClient
    except ImportError as e:
        raise UserError(_MISSING_LOGFIRE) from e
    # The `logfire` extra allows 4.31, whose `query_json_rows` takes no `environment`: that arrived in 5.0.
    if 'environment' not in inspect.signature(AsyncLogfireQueryClient.query_json_rows).parameters:
        raise UserError(_MISSING_LOGFIRE)

    api_key = config.api_key
    if not api_key:
        raise UserError(
            '`LogfireHistorySource` needs a Logfire project API key to search: set `LOGFIRE_API_KEY` or pass '
            '`logfire.configure(api_key=...)`, using a key of the project the agent sends to, with the '
            '`project:read_otlp` scope (and `project:write_otlp` to send with it too). A write token can only send. '
            'Or pass your own `client`.'
        )
    return AsyncLogfireQueryClient(read_token=api_key, base_url=config.advanced.generate_base_url(api_key))


def _valid_run_id(run_id: str | None) -> bool:
    """Whether `run_id` is a UUID in its canonical form: lowercase hex in hyphenated groups, as pydantic-ai mints them.

    The Logfire query client takes no bound parameters, so the model-supplied run id is checked here before it is
    quoted into the SQL; anything else matches no run.
    """
    if run_id is None:
        return True
    try:
        return str(uuid.UUID(run_id)) == run_id
    except ValueError:
        return False


def _quotable(value: str) -> bool:
    """Whether `value` can go into a SQL string literal by doubling quotes alone.

    Backslashes and control characters are refused, not escaped: whether a backslash escapes the next character depends
    on the SQL dialect, so a value holding one could end the literal early in some dialects.
    """
    return '\\' not in value and all(ch >= ' ' for ch in value)


def _literal(value: str) -> str:
    """Quote `value` as a SQL string literal. Callers check `_quotable` first."""
    if not _quotable(value):
        raise UserError(
            f'{value!r} holds a backslash or control character, which `LogfireHistorySource` does not quote.'
        )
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
    # Instrumentation records a run without a conversation id as `''`.
    return None if value is None or value == '' else str(value)


def _content_left_out(entries: list[object]) -> bool:
    """Whether the run was recorded with `include_content=False`.

    Instrumentation always records a text or thinking part's `content` when content is included, so one without it
    says the run left content out. A tool call's `arguments` or a tool's `result` is also absent when it was `None`,
    so those alone don't say so.
    """
    return any(
        part.get('type') in ('text', 'thinking') and 'content' not in part
        for message in _dicts(entries)
        for part in _dicts(message.get('parts'))
    )


def _content(part: dict[str, object]) -> str:
    # A text or thinking part without `content` only comes from a run that left content out.
    return _text(part['content']) if 'content' in part else _NOT_RECORDED


def _result(part: dict[str, object], left_out: bool) -> object:
    if 'result' in part:
        return part['result']
    return _NOT_RECORDED if left_out else None


def _response_part(part: dict[str, object], left_out: bool) -> ModelResponsePart:
    kind = part.get('type')
    if kind == 'text':
        return TextPart(content=_content(part))
    if kind == 'thinking':
        return ThinkingPart(content=_content(part))
    if kind == 'tool_call':
        call_type = NativeToolCallPart if part.get('builtin') else ToolCallPart
        return call_type(
            tool_name=str(part.get('name', '')),
            args=_arguments(part, left_out),
            tool_call_id=str(part.get('id', '')),
        )
    if kind == 'tool_call_response':
        # A native tool's result (web search, code execution) is part of the model's response.
        return NativeToolReturnPart(
            tool_name=str(part.get('name', '')),
            content=_result(part, left_out),
            tool_call_id=str(part.get('id', '')),
        )
    return TextPart(content=f'[{kind}]')


def _arguments(part: dict[str, object], left_out: bool) -> dict[str, object] | str | None:
    if 'arguments' not in part:
        return {'arguments': _NOT_RECORDED} if left_out else None
    value = part['arguments']
    if isinstance(value, dict):
        return cast(dict[str, object], value)
    return value if isinstance(value, str) else None


def _request_part(part: dict[str, object], role: object, left_out: bool) -> ModelRequestPart | None:
    kind = part.get('type')
    if 'kind' in part:
        # A record of a change between requests (tool availability, loaded capabilities, model settings), not
        # something said in the conversation.
        return None
    if 'state_statement' in part:
        # A statement of keyed state, of any `StatePart` kind. The trace records neither its key nor its `on_change`, so
        # a value a later statement replaced can't be told from a current one, and it would read as the user's words.
        # The run's live context states the current value again anyway.
        return None
    if kind == 'tool_call_response':
        return ToolReturnPart(
            tool_name=str(part.get('name', '')),
            content=_result(part, left_out),
            tool_call_id=str(part.get('id', '')),
        )
    if kind == 'text' and role == 'system':
        content = _content(part)
        # The trace doesn't record a system prompt's scope, so one that applied to a single request (`scope='request'`)
        # can't be told from the conversation's own, and the other sources leave those out. Only a compaction summary
        # saved as a system prompt, which is the conversation's, is kept.
        return SystemPromptPart(content=content) if content.startswith(SUMMARY_PREFIX) else None
    if kind == 'text':
        return UserPromptPart(content=_content(part))
    return UserPromptPart(content=f'[{kind}]')


def otel_to_messages(otel_messages: object, *, start: int = 0) -> list[ModelMessage]:
    """Rebuild `ModelMessage`s from the gen_ai message format of `pydantic_ai.all_messages`.

    The format keeps the text, tool calls, tool results and thinking of each message, not every field of the original
    parts, so the result is for reading and searching, not for continuing a run. Parts the format holds by reference
    (images, files) become a short text placeholder, as does content a run recorded with `include_content=False` left
    out. Records of state changes between requests are left out, and so are statements of keyed state (`StatePart`),
    since the trace doesn't record which ones a later statement replaced. System prompts are left out too, but for a
    compaction summary saved as one, since the trace doesn't record which applied to a single request only. Every
    stored entry from `start` on yields one message, an empty one if it holds no parts, so a message's position matches
    its position in the stored history.
    Whether the run left content out is judged from all of its entries, not only those from `start`.
    """
    entries = _list(otel_messages)
    left_out = _content_left_out(entries)
    messages: list[ModelMessage] = []
    for entry in entries[start:]:
        message = cast(dict[str, object], entry) if isinstance(entry, dict) else {}
        role = message.get('role')
        parts = _dicts(message.get('parts'))
        if role == 'assistant':
            messages.append(ModelResponse(parts=[_response_part(part, left_out) for part in parts]))
        else:
            request_parts = [_request_part(part, role, left_out) for part in parts]
            messages.append(ModelRequest(parts=[part for part in request_parts if part is not None]))
    return messages


@dataclass(frozen=True)
class _Run:
    run_id: str
    conversation_id: str | None
    messages: list[ModelMessage]
    started_at: datetime | None
    new_index: int | None
    """Index in `messages` where this run's own messages start, or `None` when the span's attribute was unparsable."""


class LogfireHistorySource:
    """A `SearchableHistorySource` over the agent run spans an instrumented agent sends to Logfire.

    Pass it to `ConversationSearch` to let an agent search its own past runs where they already are, with nothing
    stored or indexed locally:

    ```python
    import logfire

    from pydantic_ai_harness.conversation_search import ConversationSearch, LogfireHistorySource

    logfire.configure(service_name='support-agent')  # with LOGFIRE_API_KEY set
    search = ConversationSearch(LogfireHistorySource(), scope='all')
    ```

    By default it uses the configuration the instrumentation uses: the Logfire instance's project API key, service
    name and deployment environment. The key needs the `project:read_otlp` scope and must belong to the project the
    agent sends to.

    Scope is fixed by the application, never by the model: every query is restricted to the service, by default to the
    instance's environment and the searching agent's name, and to `conversation_ids` when given. To recall
    earlier conversations ("what did we decide last week"), use `ConversationSearch(..., scope='all')`, with
    `conversation_ids` as the allowlist when users must not see each other's conversations; `scope='conversation'`
    only searches the calling run's own conversation.

    A Logfire API key or read token can read the whole project, so the key, not this source, is the security boundary:
    use it for your own agents, or one tenant per project. Don't point it at a project that holds other users' or
    tenants' traces, or private work you wouldn't show the model.

    Matching runs in Logfire is a substring match on the stored history, so the search covers every message that
    reached Logfire, with no limit on how many are scanned. Conversations holding more of the query's words are read
    first, one run each, since a later run carries the earlier runs' messages again.

    Logfire stores each run's history as it stood when the run ended, so messages a compaction dropped during that run
    are not searchable, and `run_history` returns the summary that replaced them. When an agent compacts within a run,
    use `StepPersistence` with `SqliteIndexedHistorySource` instead.

    The trace records less about each part than the history does, so this source searches less, or labels it less
    precisely, than the others: `StatePart` statements and system prompts are left out (see `otel_to_messages`), and
    what a capability added on the user channel, such as a sub-agent's report or a compaction's note, is recorded as
    plain user text, so it comes back, and is shown, as the user's words.
    """

    def __init__(
        self,
        client: _AsyncQueryClient | None = None,
        *,
        logfire_instance: logfire.Logfire | None = None,
        service_name: str | None = None,
        environment: str | Sequence[str] | None = None,
        agents: Literal['self', 'all'] | Sequence[str] = 'self',
        conversation_ids: Collection[str] | None = None,
        lookback: timedelta = DEFAULT_LOOKBACK,
        max_runs: int = DEFAULT_MAX_RUNS,
    ) -> None:
        """Create the source.

        Args:
            client: A Logfire query client, such as `logfire.query_client.AsyncLogfireQueryClient(read_token=...)`
                from `logfire>=5.0.0`. The source uses it for every query and never closes it, so queries share its
                connection pool; whether one reuses an open connection is up to the client. By default the source
                builds a client with the project API key the Logfire instance was configured with (`LOGFIRE_API_KEY`
                or `logfire.configure(api_key=...)`) for each query and closes it afterwards, so `logfire.configure()`
                can run after the agent is created; that needs `logfire>=5.0.0`.
            logfire_instance: The Logfire instance whose configuration supplies the API key, service and environment.
                Defaults to the one `logfire.configure()` sets up.
            service_name: Only runs from this service (`service_name` in Logfire) are searched. Defaults to the
                Logfire instance's service name.
            environment: Only runs from this deployment environment, or these environments, are searched. Defaults to
                the Logfire instance's environment; when it has none, only runs recorded without an environment. With
                a `client` and no `logfire_instance`, defaults to the environment `logfire.configure()` set, and when
                there is none, every environment is searched: pass `environment` when that project holds several.
            agents: Whose runs are searched, by `gen_ai.agent.name`. `'self'` (the default) searches runs recorded
                under the calling agent's `name` (`'agent'` when unnamed). Agents with the same name share history.
                `'all'` searches every agent in the service; a list of
                names searches those agents, such as an agent's current and former name after a rename. An agent's
                name is often inferred from the variable it is assigned to, so renaming that variable also hides
                its earlier runs. The searching agent is only known inside a search, so with `'self'` the
                `list_runs` and `run_history` methods return `[]` when called directly.
            conversation_ids: Only these conversations are searched, when given. An empty collection searches nothing.
                An empty conversation id is refused: runs without a conversation id record it as `''`.
            lookback: How far back to search.
            max_runs: The most runs read per search, one per conversation, those holding the most query words first.
                Each is a whole conversation's history, so this bounds the work and memory a search takes.
        """
        if max_runs < 1:
            raise UserError('`max_runs` must be positive.')
        for name, value in (('agents', agents), ('conversation_ids', conversation_ids)):
            if isinstance(value, str) and (name == 'conversation_ids' or value not in ('self', 'all')):
                raise TypeError(f'`{name}` must be a collection of names, not a single string: use `[{value!r}]`.')
        self._client = client
        self._logfire_instance = logfire_instance
        self._environment = environment
        if service_name is None and client is not None and logfire_instance is None:
            service_name = ''
        self._service_name = service_name
        if service_name is not None:
            self._check_service(service_name)
        self._lookback = lookback
        self._max_runs = max_runs
        self._agents = agents
        # Until `for_run` names the searching agent, a 'self' source searches no agent's runs.
        self._agent_names: list[str] | None = (
            None if agents == 'all' else [] if agents == 'self' else list(dict.fromkeys(agents))
        )
        self._narrowing = [] if conversation_ids is None else [self._conversation_condition(conversation_ids)]

    @staticmethod
    def _conversation_condition(conversation_ids: Collection[str]) -> str:
        ids = sorted(set(conversation_ids))
        if '' in ids:
            # Instrumentation records a run without a conversation id as `''`, so allowing `''` would allow every such
            # run in the service.
            raise UserError('`conversation_ids` must not contain an empty conversation id.')
        return f"attributes->>'gen_ai.conversation.id' IN ({', '.join(map(_literal, ids))})" if ids else 'FALSE'

    @staticmethod
    def _check_service(service_name: str) -> None:
        if not service_name:
            raise UserError(
                '`LogfireHistorySource` needs a `service_name`, so a search never spans every service: pass one, or '
                'set it with `logfire.configure(service_name=...)`.'
            )

    @property
    def _scope(self) -> str:
        """The conditions every query carries. The service comes from Logfire's configuration when not given."""
        service_name = self._service_name
        if service_name is None:
            service_name = _configured_service(self._logfire_instance)
            self._check_service(service_name)
        conditions = [
            # Run spans of instrumentation version 3 and later; version 2 named them 'agent run'.
            "span_name LIKE 'invoke_agent%'",
            f'service_name = {_literal(service_name)}',
            "attributes->>'pydantic_ai.all_messages' IS NOT NULL",
            # Runs recorded before pydantic-ai 1.75 have no `gen_ai.agent.call.id`, so no run id to name them by.
            f"{_RUN_ID} <> ''",
            *self._agent_condition(),
            *self._narrowing,
        ]
        return ' AND '.join(conditions)

    def _agent_condition(self) -> list[str]:
        names = self._agent_names
        if names is None:
            return []
        if not names:
            return ['FALSE']
        return [f"attributes->>'gen_ai.agent.name' IN ({', '.join(map(_literal, names))})"]

    async def for_run(self, ctx: RunContext[Any]) -> RunScope:
        """Narrow the source to the searching run: runs under its agent's name, unless `agents` says otherwise.

        When the run isn't traced, or its traces leave out message content, the tool result says so: what this run
        says won't be found by later searches.
        """
        bound = copy.copy(self)
        if self._agents == 'self':
            bound._agent_names = [(ctx.agent.name if ctx.agent else None) or 'agent']
        notice = None
        if isinstance(ctx.tracer, NoOpTracer):
            notice = (
                'This run is not traced, so this conversation is not being recorded in Logfire and later searches '
                'will not find it. Earlier traced runs are still searched.'
            )
        elif not ctx.trace_include_content:
            notice = (
                "This run's traces leave out message content (`include_content=False`), so this conversation is not "
                'being recorded in a searchable form and later searches will not find it.'
            )
        return RunScope(bound, notice=notice)

    async def _query(self, sql: str, limit: int) -> list[dict[str, object]]:
        min_timestamp = datetime.now(UTC) - self._lookback
        environment = self._environments()
        if environment == []:
            # Logfire reads an empty environment list as no filter; here it means no environment, so nothing.
            return []
        if self._client is not None:
            result = await self._client.query_json_rows(
                sql, min_timestamp=min_timestamp, limit=limit, environment=environment
            )
        else:
            async with _client_from_logfire(self._logfire_instance) as client:
                result = await client.query_json_rows(
                    sql, min_timestamp=min_timestamp, limit=limit, environment=environment
                )
        return _dicts(result.get('rows'))

    def _environments(self) -> list[str] | None:
        if self._environment is None:
            if self._client is not None and self._logfire_instance is None:
                # A given client may read another project, so only an environment `logfire.configure()` set narrows
                # it: having none says nothing about the runs there. Without `logfire` installed, none was set.
                try:
                    configured = _configured_environment(None)
                except UserError:
                    configured = None
                return [configured] if configured else None
            configured = _configured_environment(self._logfire_instance)
            # '' matches runs recorded with no environment, like this agent's own.
            return [configured or '']
        return [self._environment] if isinstance(self._environment, str) else list(self._environment)

    def _where(self, conversation_id: str | None, run_id: str | None, window: TimeWindow | None = None) -> str:
        # The scope and each filter are parenthesized, so a filter can only narrow the scope, never widen it.
        where = f'({self._scope})'
        if conversation_id is not None:
            where += f" AND (attributes->>'gen_ai.conversation.id' = {_literal(conversation_id)})"
        if run_id is not None:
            where += f' AND ({_RUN_ID} = {_literal(run_id)})'
        if window is not None and window.since is not None:
            where += f' AND (start_timestamp >= {_literal(window.since.isoformat())})'
        if window is not None and window.until is not None:
            where += f' AND (start_timestamp < {_literal(window.until.isoformat())})'
        return where

    def _lookback_notice(self, window: TimeWindow) -> tuple[bool, str | None]:
        cutoff = datetime.now(UTC) - self._lookback
        if window.until is not None and window.until <= cutoff:
            return (
                True,
                f"Requested window ends before this Logfire source's lookback cutoff ({format_timestamp(cutoff)}).",
            )
        if window.since is not None and window.since < cutoff:
            return (
                False,
                f"Note: history before {format_timestamp(cutoff)} is outside this Logfire source's configured lookback.",
            )
        return False, None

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
        hits = await self._search_hits(
            query, conversation_id=conversation_id, run_id=run_id, limit=limit, context_lines=context_lines
        )
        return [hit.match for hit in hits]

    async def _search_hits(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
        window: TimeWindow | None = None,
    ) -> list[SearchHit]:
        terms = list(dict.fromkeys(tokenize(query)))
        # Spans without a conversation id record it as '', which must never select those runs.
        if conversation_id is not None and (not conversation_id or not _quotable(conversation_id)):
            return []
        if not terms or not _valid_run_id(run_id):
            return []
        text = "lower(attributes->>'pydantic_ai.all_messages')"
        # Words under 3 characters ("we", "a") and the trace format's own words ("user", "text") match nearly every
        # run, so they don't select runs, unless nothing else is left. They still count in the ranking below.
        selecting = [
            term for term in terms if len(term) >= MIN_SELECTING_TERM_LENGTH and term not in _FORMAT_WORDS
        ] or terms
        held = [f'CASE WHEN strpos({text}, {_literal(term)}) > 0 THEN 1 ELSE 0 END' for term in selecting]
        hits = '(' + ' + '.join(held) + ')'
        # When filtering by a time window, do not collapse to one span per conversation: a newer run inherits
        # earlier runs' messages and would shadow an earlier in-window run's own added messages.
        windowed = window is not None and (window.since is not None or window.until is not None)
        if windowed:
            return await self._search_windowed_batches(
                terms,
                hits_expr=hits,
                where=self._where(conversation_id, run_id, window),
                limit=limit,
                context_lines=context_lines,
                window=window,
            )
        # A run without a conversation id is a conversation of its own, not one shared by all such runs.
        conversation = f'coalesce({_CONVERSATION_ID}, span_id)'
        # Conversations holding more of the query's words come first, so a common word can't fill `max_runs` with
        # recent conversations and push out an older one that holds the rare words. Within a conversation, the run
        # holding the most words is read, the newest on a tie: later runs carry the earlier runs' messages again.
        sql = (
            'SELECT run_id, conversation_id, messages, start_timestamp, new_index FROM ('
            f'SELECT {_RUN_ID} AS run_id, {_CONVERSATION_ID} AS conversation_id, '
            "attributes->'pydantic_ai.all_messages' AS messages, "
            f"attributes->>'pydantic_ai.new_message_index' AS new_index, start_timestamp, {hits} AS hits, "
            f'row_number() OVER (PARTITION BY {conversation} ORDER BY {hits} DESC, start_timestamp DESC) AS best '
            f'FROM records WHERE {self._where(conversation_id, run_id, window)} AND ({hits} > 0)'
            ') AS runs WHERE best = 1 ORDER BY hits DESC, start_timestamp DESC'
        )
        rows = await self._query(sql, self._max_runs)
        # Rebuilding and ranking whole histories is CPU work, so it runs off the event loop.
        return await anyio.to_thread.run_sync(_rank_rows, rows, terms, limit, context_lines, window)

    async def _search_windowed_batches(
        self,
        terms: list[str],
        *,
        hits_expr: str,
        where: str,
        limit: int,
        context_lines: int,
        window: TimeWindow | None,
    ) -> list[SearchHit]:
        """Fetch windowed runs in `max_runs` batches so runs whose match is only inherited cannot starve later runs."""
        collected_rows: list[dict[str, object]] = []
        cursor_clause = ''
        for _ in range(5):
            sql = (
                f'SELECT {_RUN_ID} AS run_id, {_CONVERSATION_ID} AS conversation_id, '
                "attributes->'pydantic_ai.all_messages' AS messages, "
                f"attributes->>'pydantic_ai.new_message_index' AS new_index, start_timestamp, {hits_expr} AS hits "
                f'FROM records WHERE {where} AND ({hits_expr} > 0){cursor_clause} '
                f'ORDER BY {hits_expr} DESC, start_timestamp ASC, {_RUN_ID} ASC'
            )
            batch = await self._query(sql, self._max_runs)
            if not batch:
                break
            collected_rows.extend(batch)
            ranked = await anyio.to_thread.run_sync(_rank_rows, collected_rows, terms, limit, context_lines, window)
            if len(ranked) >= limit or len(batch) < self._max_runs:
                return ranked
            cursor_clause = _window_search_cursor(batch[-1], hits_expr)
            if not cursor_clause:
                return ranked
        return await anyio.to_thread.run_sync(_rank_rows, collected_rows, terms, limit, context_lines, window)

    def _read_backend(self) -> ReadableBackend | None:
        if type(self) is not LogfireHistorySource:
            return None
        return BoundReadBackend(self._search_hits_with_counts, self._locate_ref)

    def _timeline_backend(self) -> TimelineBackend | None:
        if type(self) is not LogfireHistorySource:
            return None
        return BoundTimelineBackend(self._search_hits_window, self._browse_turns)

    async def _search_hits_window(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
        window: TimeWindow,
    ) -> tuple[list[SearchHit], int | None, int | None, str | None]:
        outside, notice = self._lookback_notice(window)
        if outside:
            return [], None, None, notice
        hits = await self._search_hits(
            query,
            conversation_id=conversation_id,
            run_id=run_id,
            limit=limit,
            context_lines=context_lines,
            window=window,
        )
        return hits, None, None, notice

    def _browse_sql(self, conversation_id: str | None, window: TimeWindow, before: TurnKey | None) -> str:
        where = self._where(conversation_id, None, window)
        if before is not None and before.started_at_us is not None:
            before_iso = _literal(us_to_datetime(before.started_at_us).isoformat())
            if _quotable(before.tie_id):
                tie_lit = _literal(before.tie_id)
                where += f' AND ((start_timestamp < {before_iso}) OR (start_timestamp = {before_iso} AND {_RUN_ID} < {tie_lit}))'
            else:
                where += f' AND (start_timestamp < {before_iso})'
        return (
            f'SELECT {_RUN_ID} AS run_id, {_CONVERSATION_ID} AS conversation_id, '
            "attributes->'pydantic_ai.all_messages' AS messages, "
            "attributes->>'pydantic_ai.new_message_index' AS new_index, start_timestamp "
            f'FROM records WHERE {where} ORDER BY start_timestamp DESC, {_RUN_ID} DESC'
        )

    async def _browse_turns(
        self,
        *,
        conversation_id: str | None,
        window: TimeWindow,
        before: TurnKey | None,
        limit: int,
        shown: Callable[[ModelRequestPart | ModelResponsePart], bool],
        mint_refs: bool,
    ) -> BrowseResult:
        if conversation_id is not None and (not conversation_id or not _quotable(conversation_id)):
            return BrowseResult(turns=[], has_more=False)
        outside, notice = self._lookback_notice(window)
        if outside:
            return BrowseResult(turns=[], has_more=False, notice=notice)
        collected: list[HistoryTurn] = []
        scan_before = before
        has_more = False
        next_key: TurnKey | None = None
        fetch_size = max(limit, 20)
        for _ in range(5):
            rows = await self._query(self._browse_sql(conversation_id, window, scan_before), fetch_size + 1)
            batch_more = len(rows) > fetch_size
            batch_turns, last_key = await anyio.to_thread.run_sync(
                _extract_logfire_batch, rows[:fetch_size], limit - len(collected), shown, mint_refs
            )
            collected.extend(batch_turns)
            if len(collected) >= limit:
                has_more = batch_more or last_key is not None
                next_key = collected[-1].key
                break
            if not batch_more or last_key is None or last_key == scan_before:
                has_more = False
                break
            scan_before = last_key
            has_more = True
            next_key = last_key
        return BrowseResult(turns=collected[:limit], has_more=has_more, notice=notice, next_cursor_key=next_key)

    async def _search_hits_with_counts(
        self,
        query: str,
        *,
        conversation_id: str | None,
        run_id: str | None,
        limit: int,
        context_lines: int,
    ) -> tuple[list[SearchHit], int | None, int | None]:
        hits = await self._search_hits(
            query, conversation_id=conversation_id, run_id=run_id, limit=limit, context_lines=context_lines
        )
        return hits, None, None

    async def _locate_ref(self, ref: StoreRef | RunRef, conversation_id: str | None) -> LocatedHistory | None:
        if not isinstance(ref, RunRef):
            return None
        return await self._locate(ref, conversation_id=conversation_id)

    async def _locate(self, ref: RunRef, *, conversation_id: str | None) -> LocatedHistory | None:
        """Authorize and locate `ref` in Logfire for `read_conversation_history`."""
        if not _valid_run_id(ref.r):
            return None
        if conversation_id is not None and (not conversation_id or not _quotable(conversation_id)):
            return None
        sql = (
            f'SELECT {_CONVERSATION_ID} AS conversation_id, '
            "attributes->'pydantic_ai.all_messages' AS messages, "
            "attributes->>'pydantic_ai.new_message_index' AS new_index, start_timestamp "
            f'FROM records WHERE {self._where(conversation_id, ref.r)} '
            'ORDER BY start_timestamp DESC'
        )
        rows = await self._query(sql, 1)
        if not rows:
            return None
        # Rebuilding the whole history and fingerprinting is CPU work, so it runs off the event loop.
        return await anyio.to_thread.run_sync(_locate_row, rows[0], ref)

    async def list_runs(self) -> list[RunRecord]:
        """Return the newest `MAX_LISTED_RUNS` runs in scope, oldest first, identified by the agent's run id.

        With `agents='self'` the searching agent is only known inside a search, so called directly this returns `[]`;
        pass `agents='all'` or a list of names to list runs outside a search.
        """
        sql = (
            f'SELECT {_RUN_ID} AS run_id, {_CONVERSATION_ID} AS conversation_id, '
            "attributes->>'gen_ai.agent.name' AS agent_name, start_timestamp "
            f'FROM records WHERE {self._where(None, None)} ORDER BY start_timestamp DESC'
        )
        return [
            RunRecord(
                run_id=str(row['run_id']),
                conversation_id=_str_or_none(row.get('conversation_id')),
                agent_name=_str_or_none(row.get('agent_name')),
                started_at=datetime.fromisoformat(str(row['start_timestamp'])),
            )
            for row in reversed(await self._query(sql, MAX_LISTED_RUNS))
        ]

    async def run_history(self, *, run_id: str) -> list[ModelMessage]:
        """Return the messages the run added, from its span's history. An unknown or out-of-scope `run_id` yields `[]`.

        `run_id` is the agent's run id; one that is not a canonical UUID, such as a custom `run_id=` passed to
        `Agent.run`, matches nothing, since the model supplies it and the query API takes no bound parameters.

        With `agents='self'`, called outside a search, every run is out of scope; pass `agents='all'` or names instead.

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
        new_index = _parse_new_index(rows[0].get('new_index')) or 0
        return otel_to_messages(_json(rows[0].get('messages')), start=new_index)


def _parse_timestamp(value: object) -> datetime | None:
    if value is None or value == '':
        return None
    try:
        return _DATETIME_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _parse_new_index(value: object) -> int | None:
    """Parse `pydantic_ai.new_message_index`.

    `Instrumentation` omits the attribute when `0`, so missing/empty parses as `0`. Malformed values return `None` so
    `_rank` omits the match timestamp rather than stamping inherited messages, while `run_history` falls back to `0`.
    """
    if value is None or value == '':
        return 0
    try:
        return int(str(value))
    except ValueError:
        return None


def _locate_row(row: dict[str, object], ref: RunRef) -> LocatedHistory | None:
    messages = otel_to_messages(_json(row.get('messages')))
    if ref.i >= len(messages) or message_fingerprint(messages[ref.i]) != ref.h:
        return None
    started_at = _parse_timestamp(row.get('start_timestamp'))
    new_index = _parse_new_index(row.get('new_index'))
    target_timestamp = started_at if new_index is not None and ref.i >= new_index else None
    located_messages = [LocatedMessage(original=msg, kept=msg) for msg in messages]
    return LocatedHistory(
        messages=located_messages,
        target_index=ref.i,
        direction=ref.d,
        conversation_id=_str_or_none(row.get('conversation_id')),
        run_id=ref.r,
        target_timestamp=target_timestamp,
        title=None,
        boundary_label='run',
        mint_ref=lambda idx, direction: encode_run_ref(ref.r, idx, messages[idx], direction),
    )


def _rank_rows(
    rows: list[dict[str, object]],
    terms: list[str],
    limit: int,
    context_lines: int,
    window: TimeWindow | None = None,
) -> list[SearchHit]:
    runs = [
        _Run(
            str(row['run_id']),
            _str_or_none(row.get('conversation_id')),
            otel_to_messages(_json(row.get('messages'))),
            started_at=_parse_timestamp(row.get('start_timestamp')),
            new_index=_parse_new_index(row.get('new_index')),
        )
        for row in rows
    ]
    return _rank(runs, terms, limit, context_lines, window)


def _match_timestamp(run: _Run, position: int) -> datetime | None:
    return run.started_at if run.new_index is not None and position >= run.new_index else None


def _timestamp_in_window(ts: datetime | None, window: TimeWindow | None) -> bool:
    if window is None or (window.since is None and window.until is None):
        return True
    if ts is None:
        return False
    if window.since is not None and ts < window.since:
        return False
    return window.until is None or ts < window.until


def _rank_documents(runs: Sequence[_Run], window: TimeWindow | None) -> list[tuple[int, int, Counter[str]]]:
    return [
        (run_index, position, Counter(tokenize(format_message(message))))
        for run_index, run in enumerate(runs)
        for position, message in enumerate(run.messages)
        if _timestamp_in_window(_match_timestamp(run, position), window)
    ]


def _rank(
    runs: Sequence[_Run],
    terms: list[str],
    limit: int,
    context_lines: int,
    window: TimeWindow | None = None,
) -> list[SearchHit]:
    """Rank the messages of `runs` against `terms` and return windows around the best, without repeating a message.

    Messages are ranked on the text a match shows, as in the other sources: thinking is not searched, so a run the
    SQL selected only for a word in its thinking returns no match rather than an excerpt that does not show it.
    """
    documents = _rank_documents(runs, window)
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
    hits: list[SearchHit] = []
    shown: dict[int, set[int]] = {}
    for index, _ in ranked:
        if len(hits) == limit:
            break
        run_index, position, _ = candidates[index]
        run_shown = shown.setdefault(run_index, set())
        if position in run_shown:
            continue
        run = runs[run_index]
        match_ts = _match_timestamp(run, position)
        start, end = _window(position, len(run.messages), context_lines, run_shown)
        run_shown.update(range(start, end))
        hits.append(
            SearchHit(
                match=HistoryMatch(
                    messages=run.messages[start:end],
                    conversation_id=run.conversation_id,
                    run_id=run.run_id,
                    first_index=start,
                    timestamp=match_ts,
                ),
                ref=encode_run_ref(run.run_id, position, run.messages[position]),
                match_offset=position - start,
            )
        )
    return hits


def _window_search_cursor(last_row: dict[str, object], hits_expr: str) -> str:
    """Build a keyset `AND (...)` predicate advancing past `last_row` in `(hits DESC, start_timestamp ASC, run_id ASC)`."""
    last_ts = _parse_timestamp(last_row.get('start_timestamp'))
    raw_hits = last_row.get('hits')
    run_id = _str_or_none(last_row.get('run_id'))
    if last_ts is None or not isinstance(raw_hits, int) or isinstance(raw_hits, bool):
        return ''
    ts_lit = _literal(last_ts.isoformat())
    if run_id is not None and _quotable(run_id):
        run_lit = _literal(run_id)
        return (
            f' AND (({hits_expr} < {raw_hits})'
            f' OR ({hits_expr} = {raw_hits} AND start_timestamp > {ts_lit})'
            f' OR ({hits_expr} = {raw_hits} AND start_timestamp = {ts_lit} AND {_RUN_ID} > {run_lit}))'
        )
    return f' AND (({hits_expr} < {raw_hits}) OR ({hits_expr} = {raw_hits} AND start_timestamp > {ts_lit}))'


def _mint_logfire_run_ref(pos: int, *, run_id: str, messages: Sequence[ModelMessage], mint_refs: bool) -> str | None:
    return encode_run_ref(run_id, pos, messages[pos]) if mint_refs else None


def _turn_from_logfire_row(
    row: dict[str, object],
    *,
    shown: Callable[[ModelRequestPart | ModelResponsePart], bool],
    mint_refs: bool,
) -> tuple[HistoryTurn | None, TurnKey | None]:
    run_id = str(row['run_id'])
    conv_id = _str_or_none(row.get('conversation_id'))
    started_at = _parse_timestamp(row.get('start_timestamp'))
    scanned = (
        TurnKey(started_at_us=datetime_to_us(started_at), tie_id=run_id, start_index=0)
        if started_at is not None
        else None
    )
    new_index = _parse_new_index(row.get('new_index'))
    if started_at is None or new_index is None:
        return None, scanned
    messages = otel_to_messages(_json(row.get('messages')))
    added = messages[new_index:]
    if not added:
        return None, scanned

    extracted, _ = extract_turns(
        added,
        conversation_id=conv_id,
        run_id=run_id,
        title=None,
        window=TimeWindow(since=None, until=None),
        shown=shown,
        mint_ref=partial(_mint_logfire_run_ref, run_id=run_id, messages=messages, mint_refs=mint_refs),
        index_offset=new_index,
    )
    if not extracted:
        return None, scanned
    first, last = extracted[0], extracted[-1]
    turn_key = TurnKey(started_at_us=datetime_to_us(started_at), tie_id=run_id, start_index=new_index)
    turn = HistoryTurn(
        key=turn_key,
        started_at=started_at,
        last_at=started_at,
        message_count=sum(t.message_count for t in extracted),
        conversation_id=conv_id,
        run_id=run_id,
        title=None,
        user_part=first.user_part,
        assistant_part=last.assistant_part,
        ref=last.ref,
    )
    return turn, turn_key


def _extract_logfire_batch(
    rows: Sequence[dict[str, object]],
    need: int,
    shown: Callable[[ModelRequestPart | ModelResponsePart], bool],
    mint_refs: bool,
) -> tuple[list[HistoryTurn], TurnKey | None]:
    """Extract up to `need` turns from `rows`, returning `(turns, trailing_key)`.

    When fewer than `need` turns are produced, `trailing_key` is the last scanned row's key so the caller can
    advance past skipped rows; when `need` turns are filled early, `trailing_key` is non-None iff more rows remain.
    """
    turns: list[HistoryTurn] = []
    last_scanned: TurnKey | None = None
    for idx, row in enumerate(rows):
        turn, scanned = _turn_from_logfire_row(row, shown=shown, mint_refs=mint_refs)
        if scanned is not None:
            last_scanned = scanned
        if turn is None:
            continue
        turns.append(turn)
        if len(turns) == need:
            return turns, turn.key if idx + 1 < len(rows) else None
    return turns, last_scanned


def _window(position: int, size: int, context_lines: int, shown: set[int]) -> tuple[int, int]:
    """The window around `position`, stopping short of messages an earlier match already showed, so none repeats."""
    start = max(max((p for p in shown if p < position), default=-1) + 1, position - context_lines)
    end = min(min((p for p in shown if p > position), default=size), position + context_lines + 1)
    return start, end
