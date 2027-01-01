"""The `ConversationSearch` capability: recall over persisted conversation history."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import KW_ONLY, dataclass, field
from datetime import UTC, tzinfo
from typing import Annotated, Any, Protocol, TypeVar, assert_never

from pydantic import GetPydanticSchema
from pydantic_core import core_schema

from pydantic_ai.agent.abstract import AgentInstructions
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs, durable_operation
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition
from pydantic_ai.toolsets import AgentToolset
from pydantic_ai_harness._combine import one_per_id
from pydantic_ai_harness._conversation_search_kinds import CONVERSATION_BROWSE_KIND, CONVERSATION_SEARCH_KIND
from pydantic_ai_harness.conversation_search._fts import SqliteIndexedHistorySource
from pydantic_ai_harness.conversation_search._scope import ScopeHook
from pydantic_ai_harness.conversation_search._source import HistorySource, SearchableHistorySource
from pydantic_ai_harness.conversation_search._toolset import (
    DEFAULT_MAX_SCANNED_MESSAGES,
    ConversationSearchToolset,
    SearchScope,
    SearchWhen,
    TimezoneResolver,
    check_allow_browse,
    check_allow_read,
    check_scope,
    check_search_when,
    check_timezone,
    resolve_timezone,
    with_browsed_at,
    with_searched_at,
)

_WHOLE_HISTORY_NOTE = (
    'What happened and what was decided in past conversations stays searchable, so there is no need to save events, '
    'decisions or one-off details to memory.'
)
"""Added under `scope='all'` when the source keeps and searches the whole history. Elsewhere this sentence could lose
an event for good: a `HistorySource` search skips messages beyond `max_scanned_messages`, and another
`SearchableHistorySource` may stop at a time window or a retention period."""


ToolsetT = TypeVar('ToolsetT', bound=ConversationSearchToolset[Any])


_Source = Annotated[
    HistorySource | SearchableHistorySource,
    # A spec cannot write a source object. Pydantic renders a union of two such types as `anyOf: []`, so
    # `AgentSpec`'s schema would publish forms nothing satisfies; one instance check publishes none.
    GetPydanticSchema(lambda _, __: core_schema.is_instance_schema((HistorySource, SearchableHistorySource))),
]

_TimezoneSchema = GetPydanticSchema(
    lambda _, __: core_schema.union_schema([core_schema.is_instance_schema(tzinfo), core_schema.callable_schema()])
)

_ScopeSchema = GetPydanticSchema(
    lambda _, handler: core_schema.union_schema([handler.generate_schema(SearchScope), core_schema.callable_schema()]),
    lambda _, handler: handler(core_schema.literal_schema(['conversation', 'all'])),
)


class _SearchOperation(Protocol[AgentDepsT]):
    def __call__(
        self,
        ctx: RunContext[AgentDepsT],
        query: str,
        run_id: str | None,
        since: str | None = None,
        until: str | None = None,
    ) -> Awaitable[str]: ...  # pragma: no cover


class _OperationToolset(ConversationSearchToolset[AgentDepsT]):
    """Searches, reads, and browses through `ConversationSearch`'s durable operations."""

    operation: _SearchOperation[AgentDepsT]
    read_operation: Callable[[RunContext[AgentDepsT], str, int | None, int], Awaitable[str]]
    browse_operation: Callable[[RunContext[AgentDepsT], str | None, str | None, str | None], Awaitable[str]]

    async def _search(
        self,
        ctx: RunContext[AgentDepsT],
        query: str,
        run_id: str | None,
        since: str | None = None,
        until: str | None = None,
    ) -> str:
        # Omit `since`/`until` when both are `None` so existing durable journals and cache keys for unbounded searches
        # keep the exact 3-argument `(ctx, query, run_id)` operation signature.
        if since is None and until is None:
            return await self.operation(ctx, query, run_id)
        return await self.operation(ctx, query, run_id, since, until)

    async def _read(
        self,
        ctx: RunContext[AgentDepsT],
        ref: str,
        part: int | None,
        offset: int,
    ) -> str:
        return await self.read_operation(ctx, ref, part, offset)

    async def _browse(
        self,
        ctx: RunContext[AgentDepsT],
        since: str | None,
        until: str | None,
        cursor: str | None,
    ) -> str:
        return await self.browse_operation(ctx, since, until, cursor)


@dataclass
class ConversationSearch(AbstractCapability[AgentDepsT]):
    """Search persisted conversation history, ranked with dependency-free BM25 or by the source itself.

    This capability persists nothing itself: it reads whatever history a persistence
    capability already stores, through a `HistorySource`, or asks a
    `SearchableHistorySource` to search its own index. Pair it with
    `StepPersistence` sharing the same store, and the model can recall what
    compaction dropped from the live context as well as anything from past runs in
    the same conversation:

    ```python
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import CompactionThreshold
    from pydantic_ai_harness.compaction import SlidingWindowCompaction
    from pydantic_ai_harness.conversation_search import ConversationSearch, SnapshotHistorySource
    from pydantic_ai_harness.step_persistence import SqliteStepStore, StepPersistence

    store = SqliteStepStore(database='sessions.db')
    agent = Agent(
        'openai:gpt-5',
        capabilities=[
            StepPersistence(store=store),
            ConversationSearch(SnapshotHistorySource(store), scope='conversation'),
            CompactionThreshold(fraction=0.8),
            SlidingWindowCompaction(keep_messages=40),
        ],
    )


    async def ask(question: str, conversation_id: str) -> str:
        result = await agent.run(question, conversation_id=conversation_id)
        return result.output
    ```

    Search is conversation-scoped by default (see `scope`), so reaching a past run
    requires both runs to share a `conversation_id`. A run inherits the id from
    `message_history`, so threading history through follow-up runs keeps them in one
    conversation. Over a `HistorySource`, history a run inherits is indexed under
    the run that first persisted it, except a request a later run adds an
    instruction change to, which is indexed again with that change.

    `StepPersistence` snapshots each step boundary before the next compaction runs, so
    the union of a run's snapshots still holds messages a compaction later replaced.
    The capabilities can be listed in any order: the tool reads the store when called.
    """

    telemetry_namespace = 'conversation_search'

    source: _Source
    """Where search results come from. Use `SnapshotHistorySource` over the store a
    `StepPersistence` capability writes to, or a `SearchableHistorySource` that searches its own
    index. `max_scanned_messages`, `bm25_k1` and `bm25_b` apply only to a `HistorySource`;
    setting one to a non-default value with a searchable source raises a `UserError`."""

    scope: Annotated[SearchScope | ScopeHook[AgentDepsT], _ScopeSchema] = 'conversation'
    """How much of the store one search, read, or browse call may reach.

    `conversation` restricts the corpus to runs whose `conversation_id` matches the
    calling run's. A run with no `conversation_id` searches nothing and the tool says
    so, rather than falling back to every other unlabelled run. `all` searches
    everything the source holds and must only be used when the store is already isolated
    to one principal. A `SearchableHistorySource` applies the restriction itself.

    Pass a dynamic hook (`(ctx) -> AbstractAsyncContextManager[HistoryAccess]`, e.g.
    decorated with `@asynccontextmanager`) to decide access per tool call inside the
    durable operation and hold a database transaction or shared lock across the query.
    Passing an `async def` function raises `UserError`; any other unknown string raises
    `ValueError`.
    """

    tool_id: str = 'conversation-search'
    """Toolset id for the `search_conversation_history` tool."""

    max_matches: int = 10
    """Maximum number of matching excerpts the search tool returns. Must be non-negative."""

    context_lines: int = 5
    """Number of surrounding messages shown around each search match. Must be non-negative.

    Over a `HistorySource` they stay within the match's run.
    """

    bm25_k1: float = 1.5
    """BM25 term-frequency saturation, non-negative. This capability's default; Lucene's
    `BM25Similarity` uses `1.2`. Applies to a `HistorySource` only."""

    bm25_b: float = 0.75
    """BM25 length-normalization, between `0.0` and `1.0` (Lucene/Elasticsearch default).
    Applies to a `HistorySource` only."""

    add_instructions: bool = True
    """Emit a short instruction telling the model when to search earlier turns and past runs."""

    _: KW_ONLY
    search_when: SearchWhen = 'when_needed'
    """How readily the model is told to search earlier turns and past runs.

    `when_needed` tells it to search when the task depends on earlier work, and, even when the task looks fully
    specified, to check first if it names someone or something there's history with. `always` tells it to search
    before acting, which costs more per task. With `add_instructions=False` no instruction is emitted, but `domain`
    still requires `always`.
    """

    domain: str | None = None
    """What the app's past runs are about, such as `'customer support'`, to name in the `always` instruction.

    Setting it with `search_when='when_needed'` raises a `UserError`.
    """

    max_scanned_messages: int = DEFAULT_MAX_SCANNED_MESSAGES
    """How many of the newest in-scope messages one search scores. Must be positive.

    Ranking runs on the event loop, so this bounds how long one search can hold it. When the
    corpus is larger, older messages are not searched and the tool result says so. Raise it
    to search further back at the cost of slower searches. Applies to a `HistorySource` only.
    """

    allow_read: bool = False
    """Expose `read_conversation_history` alongside `search_conversation_history` for supported sources.

    Defaults to `False` to preserve the single-tool surface for existing agents. Set `allow_read=True` to
    include `ref` handles in search results and register `read_conversation_history`. Passing `allow_read=True`
    with a custom `SearchableHistorySource` or a subclass of a built-in searchable source raises `UserError`.
    """

    allow_browse: bool = False
    """Expose `browse_conversation_history` and enable ISO-8601 `since`/`until` bounds on `search_conversation_history`.

    Defaults to `False` to preserve the existing tool surface and `search_conversation_history` schema. Setting
    `allow_browse=True` both registers `browse_conversation_history` and adds `since`/`until` parameters to
    `search_conversation_history`. Passing `allow_browse=True` with a custom `SearchableHistorySource` or a subclass
    of a built-in searchable source raises `UserError`.
    """

    timezone: Annotated[tzinfo | TimezoneResolver[AgentDepsT], _TimezoneSchema] = UTC
    """Time zone used to interpret naive ISO-8601 `since`/`until` bounds and format displayed timestamps.

    Pass a fixed `tzinfo` (default `UTC`) or a sync callable `(ctx: RunContext[AgentDepsT]) -> tzinfo` to resolve
    each user's time zone per run on a shared `Agent` (fails closed with `UserError` if it returns a non-`tzinfo`).
    """

    id: str | None = 'conversation_search'
    """Stable capability ID, so its instructions are addressable and `defer_loading=True` needs none.

    Separate from `tool_id`, which identifies the toolset. Two `ConversationSearch` sharing this `id` are one
    search stated twice when they agree, and an error when they differ, since a merge could widen the corpus
    one of them was given. To keep two, give each its own `id` and `tool_id` and wrap them in `PrefixTools`,
    since their tool names are the same.
    """

    _scan_limit_warned: bool = field(default=False, init=False, repr=False, compare=False)
    """Whether a truncated search has already warned, so a long session warns once, not once per search.

    `_search` builds a new `ConversationSearchToolset` for every call, so the state it would keep is
    handed to that toolset and read back from it, rather than living there. A
    `ConversationSearchToolset` used directly still warns once per instance.
    """

    _toolset: _OperationToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)
    """The one search toolset, so a run that re-collects toolsets returns the leaf durable execution registered."""

    def __post_init__(self) -> None:
        check_scope(self.scope)
        check_search_when(self.search_when)
        check_allow_read(self.source, allow_read=self.allow_read)
        check_allow_browse(self.source, allow_browse=self.allow_browse)
        check_timezone(self.timezone)
        if self.domain is not None and self.search_when != 'always':
            raise UserError("`domain` is only used with `search_when='always'`.")
        if self.domain is not None and not self.domain.strip():
            raise UserError('`domain` must name what the past runs are about, not be blank.')

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Two under one `id` are one search stated twice; two that disagree raise rather than merge."""
        return one_per_id(capabilities)

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        """Provide the search (and optional read/browse) tools over the source, built once."""
        if self._toolset is None:
            self._toolset = self._build_toolset(_OperationToolset[AgentDepsT])
            self._toolset.operation = self._search
            self._toolset.read_operation = self._read
            self._toolset.browse_operation = self._browse
        return self._toolset

    @durable_operation('search')
    async def _search(
        self,
        ctx: RunContext[AgentDepsT],
        query: str,
        run_id: str | None,
        since: str | None = None,
        until: str | None = None,
    ) -> str:
        toolset = self._build_toolset(ConversationSearchToolset[AgentDepsT])
        # The toolset is new for every search, so the "already warned" state lives here instead.
        # Call `_search` directly: `search_conversation_history` on the outer `_OperationToolset` already
        # validated `query` and prepends `Searched at:` from the live `ctx.messages` outside the durable unit.
        toolset._scan_limit_warned = self._scan_limit_warned  # pyright: ignore[reportPrivateUsage]
        result = await toolset._search(ctx, query, run_id, since, until)  # pyright: ignore[reportPrivateUsage]
        self._scan_limit_warned = toolset._scan_limit_warned  # pyright: ignore[reportPrivateUsage]
        return result

    @durable_operation('read')
    async def _read(
        self,
        ctx: RunContext[AgentDepsT],
        ref: str,
        part: int | None,
        offset: int,
    ) -> str:
        toolset = self._build_toolset(ConversationSearchToolset[AgentDepsT])
        return await toolset._read(ctx, ref, part, offset)  # pyright: ignore[reportPrivateUsage]

    @durable_operation('browse')
    async def _browse(
        self,
        ctx: RunContext[AgentDepsT],
        since: str | None,
        until: str | None,
        cursor: str | None,
    ) -> str:
        toolset = self._build_toolset(ConversationSearchToolset[AgentDepsT])
        return await toolset._browse(ctx, since, until, cursor)  # pyright: ignore[reportPrivateUsage]

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        """Stamp deterministic current time in workflow context when a tool ran inside an activity without `ctx.messages`."""
        if tool_def.tool_kind == CONVERSATION_SEARCH_KIND.id and isinstance(result, str):
            return with_searched_at(ctx, result, tz=resolve_timezone(self.timezone, ctx))
        if tool_def.tool_kind == CONVERSATION_BROWSE_KIND.id and isinstance(result, str):
            return with_browsed_at(ctx, result, tz=resolve_timezone(self.timezone, ctx))
        return result

    def _build_toolset(self, toolset_type: type[ToolsetT]) -> ToolsetT:
        return toolset_type(
            self.source,
            tool_id=self.tool_id,
            max_matches=self.max_matches,
            context_lines=self.context_lines,
            bm25_k1=self.bm25_k1,
            bm25_b=self.bm25_b,
            scope=self.scope,
            max_scanned_messages=self.max_scanned_messages,
            search_when=self.search_when,
            allow_read=self.allow_read,
            allow_browse=self.allow_browse,
            timezone=self.timezone,
        )

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        """Tell the model when to search earlier turns and past runs, unless `add_instructions` is false.

        The wording follows `scope` so it never describes a corpus narrower than the
        one configured. When a search covers every past conversation, it also tells the model
        not to copy events into memory.
        """
        if not self.add_instructions:
            return None
        runs = 'past runs' if self.domain is None else f'past {self.domain} runs'
        if callable(self.scope):
            sources = f'earlier turns and {runs} available to this run'
        elif self.scope == 'all':
            sources = f'earlier turns, {runs} and saved conversations in the same store'
        else:
            sources = f'earlier turns and {runs} of this conversation'
        corpus = f'{sources}, including what compaction dropped from your context'
        if self.search_when == 'when_needed':
            text = (
                f'The `search_conversation_history` tool searches {corpus}. Search them when the task '
                'depends on earlier work. Even when a task looks fully specified, check first if it names someone '
                "or something there's history with."
            )
        elif self.search_when == 'always':
            text = f'Before acting, use `search_conversation_history` to search {corpus}, for what earlier work taught you.'
        else:
            assert_never(self.search_when)
        if callable(self.scope):
            text = f'{text} Coverage depends on the current run and may change between calls; each result states what was searched.'
        source = self.source
        if self.scope == 'all' and isinstance(source, SqliteIndexedHistorySource) and source._keeps_whole_history:  # pyright: ignore[reportPrivateUsage]
            text = f'{text} {_WHOLE_HISTORY_NOTE}'
        return text
