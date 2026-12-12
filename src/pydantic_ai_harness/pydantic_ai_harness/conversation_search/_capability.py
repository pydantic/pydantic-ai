"""The `ConversationSearch` capability: recall over persisted conversation history."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import Annotated, Any, Literal, TypeVar, get_args

from pydantic import GetPydanticSchema
from pydantic_core import core_schema

from pydantic_ai.agent.abstract import AgentInstructions
from pydantic_ai.capabilities import AbstractCapability, durable_operation
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import AgentToolset
from pydantic_ai_harness._combine import one_per_id
from pydantic_ai_harness._warn import warn_default_changed
from pydantic_ai_harness.conversation_search._source import HistorySource, SearchableHistorySource
from pydantic_ai_harness.conversation_search._toolset import (
    DEFAULT_MAX_SCANNED_MESSAGES,
    SCOPE_DEFAULT_CHANGE_IMPACT,
    ConversationSearchToolset,
    SearchScope,
    check_scope,
)

_INSTRUCTIONS_PREFIX = (
    'A `search_conversation_history` tool can retrieve exact details from persisted history: '
    'earlier turns that context compaction has since dropped from the live context, and past '
)
_CONVERSATION_CORPUS = 'runs in the same conversation.'
"""Corpus wording under `scope='conversation'`, where the corpus stops at the conversation."""

_ALL_CORPUS = 'runs persisted in the same store.'
"""Corpus wording under `scope='all'`. Naming the conversation boundary here would talk the
model out of the cross-conversation recall that opting into `all` exists to enable."""

_PastRunSearch = Literal['when_needed', 'always']
"""How readily the model is told to search past runs; see `ConversationSearch.search_past_runs`."""

_WHEN_TO_SEARCH: dict[_PastRunSearch, str] = {
    'when_needed': (
        ' Reach for it when the current context, or a compaction summary, lacks a detail you need, or when the'
        ' task may depend on something from earlier: a person, account or entity you have dealt with before, a'
        " convention or correction you were taught, or anything the instructions don't settle."
        ' Even when the task looks fully specified, if it names someone or something you have history with,'
        ' check that history first.'
    ),
    'always': (
        ' Check it before every task,'
        ' and again whenever the current context, or a compaction summary, lacks a detail you need.'
    ),
}


ToolsetT = TypeVar('ToolsetT', bound=ConversationSearchToolset[Any])


_Source = Annotated[
    HistorySource | SearchableHistorySource,
    # A spec cannot write a source object. Pydantic renders a union of two such types as `anyOf: []`, so
    # `AgentSpec`'s schema would publish forms nothing satisfies; one instance check publishes none.
    GetPydanticSchema(lambda _, __: core_schema.is_instance_schema((HistorySource, SearchableHistorySource))),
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
    """Where search results come from. Use `SnapshotHistorySource` over the store a
    `StepPersistence` capability writes to, or a `SearchableHistorySource` that searches its own
    index. `max_scanned_messages`, `bm25_k1` and `bm25_b` apply only to a `HistorySource`;
    setting one to a non-default value with a searchable source raises a `UserError`."""

    scope: SearchScope | None = None
    """How much of the store one search may reach.

    `conversation` restricts the corpus to runs whose `conversation_id` matches the
    calling run's. A run with no `conversation_id` searches nothing and the tool says
    so, rather than falling back to every other unlabelled run. `all` searches
    everything the source holds and must only be used when the store is already isolated
    to one principal. A `SearchableHistorySource` applies the restriction itself.

    `None` means the caller did not choose. It resolves to `conversation` and emits a
    `HarnessDeprecationWarning` once per instance, because this default was `all` in
    earlier releases and a store-wide caller would otherwise get a narrower corpus with no
    error. Pass either value to silence it; neither is deprecated. The warning will be
    removed in the next breaking release; the conversation-scoped default will remain.
    Any other value raises `ValueError`.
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
    """Emit a short instruction telling the model the recall tool exists."""

    _: KW_ONLY
    search_past_runs: Literal['when_needed', 'always'] = 'when_needed'
    """How readily the instruction tells the model to search past runs.

    `'when_needed'` has it search when the current context lacks a detail, or when the task names someone or
    something it has history with. `'always'` has it search before every task: more searches, so each task costs
    more, which suits an autonomous, long-running agent whose tasks usually build on earlier work. Has no effect
    when `add_instructions` is false. Any other value raises `ValueError`.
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

    def __post_init__(self) -> None:
        if self.scope is None:
            warn_default_changed(
                owner='ConversationSearch',
                option='scope',
                old='all',
                new='conversation',
                impact=SCOPE_DEFAULT_CHANGE_IMPACT,
            )
        check_scope(self.effective_scope)
        if self.search_past_runs not in get_args(_PastRunSearch):
            raise ValueError(f"`search_past_runs` must be 'when_needed' or 'always', got {self.search_past_runs!r}.")

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Two under one `id` are one search stated twice; two that disagree raise rather than merge."""
        return one_per_id(capabilities)

    @property
    def effective_scope(self) -> SearchScope:
        """The scope actually applied: the caller's choice, or `conversation` when unset."""
        return 'conversation' if self.scope is None else self.scope

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        """Provide the `search_conversation_history` tool over the source."""
        toolset = self._build_toolset(_OperationToolset[AgentDepsT])
        toolset.operation = self._search
        return toolset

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
            self.source,
            tool_id=self.tool_id,
            max_matches=self.max_matches,
            context_lines=self.context_lines,
            bm25_k1=self.bm25_k1,
            bm25_b=self.bm25_b,
            scope=self.effective_scope,
            max_scanned_messages=self.max_scanned_messages,
        )

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        """Tell the model the recall tool exists, unless `add_instructions` is false.

        The wording follows `scope` so it never describes a corpus narrower than the
        one configured, and `search_past_runs` for how readily to search.
        """
        if not self.add_instructions:
            return None
        corpus = _CONVERSATION_CORPUS if self.effective_scope == 'conversation' else _ALL_CORPUS
        return f'{_INSTRUCTIONS_PREFIX}{corpus}{_WHEN_TO_SEARCH[self.search_past_runs]}'
