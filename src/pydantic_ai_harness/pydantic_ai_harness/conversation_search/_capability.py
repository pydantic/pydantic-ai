"""The `ConversationSearch` capability: recall over persisted conversation history."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import Annotated, Any, Final, TypeVar, assert_never

from pydantic import GetPydanticSchema
from pydantic_core import core_schema

from pydantic_ai.agent.abstract import AgentInstructions
from pydantic_ai.capabilities import AbstractCapability, durable_operation
from pydantic_ai.conversation_store import ConversationStore
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import AgentToolset
from pydantic_ai_harness._combine import one_per_id
from pydantic_ai_harness.conversation_search._fts import SqliteIndexedHistorySource
from pydantic_ai_harness.conversation_search._source import HistorySource, SearchableHistorySource
from pydantic_ai_harness.conversation_search._store_source import (
    ConversationScopeFunc,
    ConversationStoreHistorySource,
)
from pydantic_ai_harness.conversation_search._toolset import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_MAX_SCANNED_MESSAGES,
    ConversationSearchToolset,
    SearchScope,
    SearchWhen,
    check_scope,
    check_search_when,
)

_WHOLE_HISTORY_NOTE = (
    'What happened and what was decided in past conversations stays searchable, so there is no need to save events, '
    'decisions or one-off details to memory.'
)
"""Added under `scope='all'` when the source keeps and searches the whole history. Elsewhere this sentence could lose
an event for good: a `HistorySource` search skips messages beyond `max_scanned_messages`, and another
`SearchableHistorySource` may stop at a time window or a retention period."""


ToolsetT = TypeVar('ToolsetT', bound=ConversationSearchToolset[Any])


class _Unset:
    pass


_UNSET: Final = _Unset()


_Source = Annotated[
    HistorySource | SearchableHistorySource | ConversationStore,
    # A spec cannot write a source or store object. Pydantic renders a union of such types as `anyOf: []`, so
    # `AgentSpec`'s schema would publish forms nothing satisfies; one instance check publishes none.
    GetPydanticSchema(
        lambda _, __: core_schema.is_instance_schema((HistorySource, SearchableHistorySource, ConversationStore))
    ),
]

_ConversationScope = Annotated[
    str | None | ConversationScopeFunc[AgentDepsT] | _Unset,
    GetPydanticSchema(lambda _, __: core_schema.is_instance_schema((str, type(None), _Unset))),
]


class _OperationToolset(ConversationSearchToolset[AgentDepsT]):
    """Searches through `operation`, `ConversationSearch`'s durable `search` operation."""

    operation: Callable[[RunContext[AgentDepsT], str, str | None], Awaitable[str]]

    async def _search(self, ctx: RunContext[AgentDepsT], query: str, run_id: str | None) -> str:
        return await self.operation(ctx, query, run_id)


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

    source: _Source
    """Where search results come from. Pass a `ConversationStore` directly (with `conversation_scope=`),
    `SnapshotHistorySource` over the store a `StepPersistence` capability writes to, or a
    `SearchableHistorySource` that searches its own index. `max_scanned_messages`, `bm25_k1` and `bm25_b`
    apply only to a `HistorySource`; setting one to a non-default value with a searchable source or
    `ConversationStore` raises a `UserError`."""

    scope: SearchScope = 'conversation'
    """How much of the store one search may reach.

    `conversation` restricts the corpus to runs whose `conversation_id` matches the
    calling run's. A run with no `conversation_id` searches nothing and the tool says
    so, rather than falling back to every other unlabelled run. `all` searches
    everything the source holds and must only be used when the store is already isolated
    to one principal. A `SearchableHistorySource` applies the restriction itself. Any other
    value raises `ValueError`.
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
    conversation_scope: _ConversationScope[AgentDepsT] = _UNSET
    """Required when `source` is a `ConversationStore`; forbidden for other sources.

    Only search conversations saved with this `scope`, under either `ConversationSearch(scope=...)`. Pass an
    owner string, a sync or async callable `(ctx) -> str` to resolve the owner per run on a shared `Agent`
    (fails closed with `UserError` on `None`, blank strings, or non-strings), or `None` to search every
    owner's conversations.
    """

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

    _partial_index_warned: list[bool] = field(default_factory=lambda: [False], init=False, repr=False, compare=False)
    """Shared one-time warning flag handed to the `ConversationStoreHistorySource` built for a direct store."""

    _toolset: _OperationToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)
    """The one search toolset, so a run that re-collects toolsets returns the leaf durable execution registered."""

    def __post_init__(self) -> None:
        check_scope(self.scope)
        check_search_when(self.search_when)
        if self.domain is not None and self.search_when != 'always':
            raise UserError("`domain` is only used with `search_when='always'`.")
        if self.domain is not None and not self.domain.strip():
            raise UserError('`domain` must name what the past runs are about, not be blank.')
        self._resolve_source()

    def _resolve_source(self) -> HistorySource | SearchableHistorySource:
        # Check `HistorySource` / `SearchableHistorySource` first so custom types implementing both a store
        # and a history source keep their history-source behavior.
        if isinstance(self.source, (HistorySource, SearchableHistorySource)):
            if not isinstance(self.conversation_scope, _Unset):
                raise UserError(
                    '`conversation_scope` can only be set when passing a `ConversationStore` directly to '
                    '`ConversationSearch`.'
                )
            return self.source
        if isinstance(self.source, ConversationStore):
            if isinstance(self.conversation_scope, _Unset):
                raise UserError(
                    '`ConversationSearch(store, ...)` requires `conversation_scope=` (pass an owner string, '
                    'a per-run callable `(ctx) -> str`, or `None` to search every owner).'
                )
            if (
                self.max_scanned_messages != DEFAULT_MAX_SCANNED_MESSAGES
                or self.bm25_k1 != DEFAULT_BM25_K1
                or self.bm25_b != DEFAULT_BM25_B
            ):
                raise UserError(
                    '`max_scanned_messages`, `bm25_k1`, and `bm25_b` cannot be set on `ConversationSearch` with a '
                    '`ConversationStore`. Pass `ConversationStoreHistorySource(store, conversation_scope=..., '
                    'max_scanned_messages=...)` or enable `search_index=True` on the store.'
                )
            source = ConversationStoreHistorySource(self.source, conversation_scope=self.conversation_scope)
            source._partial_index_warned = self._partial_index_warned  # pyright: ignore[reportPrivateUsage]
            return source
        raise UserError(
            f'`ConversationSearch` expects a `HistorySource`, `SearchableHistorySource`, or `ConversationStore`, '
            f'got {type(self.source).__name__}.'
        )

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Two under one `id` are one search stated twice; two that disagree raise rather than merge."""
        return one_per_id(capabilities)

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        """Provide the `search_conversation_history` tool over the source, built once."""
        if self._toolset is None:
            self._toolset = self._build_toolset(_OperationToolset[AgentDepsT])
            self._toolset.operation = self._search
        return self._toolset

    @durable_operation('search')
    async def _search(self, ctx: RunContext[AgentDepsT], query: str, run_id: str | None) -> str:
        toolset = self._build_toolset(ConversationSearchToolset[AgentDepsT])
        # The toolset is new for every search, so the "already warned" state lives here instead.
        toolset._scan_limit_warned = self._scan_limit_warned  # pyright: ignore[reportPrivateUsage]
        result = await toolset.search_conversation_history(ctx, query, run_id)
        self._scan_limit_warned = toolset._scan_limit_warned  # pyright: ignore[reportPrivateUsage]
        return result

    def _build_toolset(self, toolset_type: type[ToolsetT]) -> ToolsetT:
        return toolset_type(
            self._resolve_source(),
            tool_id=self.tool_id,
            max_matches=self.max_matches,
            context_lines=self.context_lines,
            bm25_k1=self.bm25_k1,
            bm25_b=self.bm25_b,
            scope=self.scope,
            max_scanned_messages=self.max_scanned_messages,
            search_when=self.search_when,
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
        if self.scope == 'all':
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
        source = self._resolve_source()
        if self.scope == 'all' and isinstance(source, SqliteIndexedHistorySource) and source._keeps_whole_history:  # pyright: ignore[reportPrivateUsage]
            text = f'{text} {_WHOLE_HISTORY_NOTE}'
        return text
