"""Let the model keep a todo plan for the conversation, drawn in the transcript as it changes.

The built-in `planning` plugin binds harness `Planning` with a `SqlitePlanStore` in `plan.db`, beside
`sessions.db`, holding one plan per saved conversation: `/resume` brings the plan back, while `/new` and a
fork start without one. It is off by default, since its tools and guidance go with every request.
"""

import logging
import os
import sqlite3
from collections.abc import Callable, Sequence
from contextlib import closing, suppress
from dataclasses import dataclass, field
from pathlib import Path

from anyio import to_thread
from rich.console import Group, RenderableType
from rich.text import Text

from pydantic_ai import AgentRunResult, AgentStreamEvent, FunctionToolResultEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, WrapRunHandler, on_event
from pydantic_ai_harness.planning import (
    InMemoryPlanStore,
    PlanCreatedEvent,
    PlanDeletedEvent,
    PlanItem,
    Planning,
    PlanStore,
    PlanUpdatedEvent,
    SqlitePlanStore,
    TaskStatus,
)
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax.plugins import ConversationDeleted, DepsT, NoSettings, Plugin, PluginHost, SessionStart
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

_LOGGER = logging.getLogger(__name__)

PLAN_DATABASE = 'plan.db'
"""The plans' database, in the folder that holds the settings database and `sessions.db`."""
_PAGE = 1000

_MARKS = {
    TaskStatus.pending: ('◻', ''),
    TaskStatus.in_progress: ('◼', theme.ACCENT),
    TaskStatus.completed: ('✓', theme.MUTED),
    TaskStatus.cancelled: ('✗', theme.MUTED),
    TaskStatus.blocked: ('!', theme.WARNING),
}
"""Each status's mark and the theme role its step is painted in; `''` keeps the terminal's colour."""


def run_planning(ctx: RunContext[DepsT]) -> Planning[DepsT] | None:
    """The run's `Planning`, found by type.

    A plan event's `capability_id` is set by whoever emits it, so it doesn't say which `Planning` owns the plan.
    """
    return next((cap for cap in ctx.capabilities.values() if isinstance(cap, Planning)), None)


@dataclass
class _TrackedRun:
    """A shown conversation's active run: its store and the plan-changing tool calls queued to render."""

    store: PlanStore
    call_ids: set[str] = field(default_factory=set[str])


@dataclass
class PlanPanels(AbstractCapability[DepsT]):
    """Bind each shown-conversation plan change to its tool call id, and drop state when the run ends."""

    fallback_conversation: Callable[[], str | None] | None = None
    database: Path | None = None
    _db_ready: bool = field(default=False, init=False, repr=False)
    _runs: dict[str | None, _TrackedRun] = field(default_factory=dict[str | None, _TrackedRun], init=False, repr=False)
    _panels: dict[str, Sequence[PlanItem]] = field(
        default_factory=dict[str, Sequence[PlanItem]], init=False, repr=False
    )

    def track(self, run_id: str | None, store: PlanStore) -> None:
        self._runs[run_id] = _TrackedRun(store)

    async def before_run(self, ctx: RunContext[DepsT]) -> None:
        del ctx
        if self.database is not None and not self._db_ready:
            await to_thread.run_sync(_create_private, self.database)
            self._db_ready = True

    async def wrap_run(self, ctx: RunContext[DepsT], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        try:
            return await handler()
        finally:
            if (tracked := self._runs.pop(ctx.run_id, None)) is not None:
                for call_id in tracked.call_ids:
                    self._panels.pop(call_id, None)

    @on_event(PlanCreatedEvent, PlanUpdatedEvent, PlanDeletedEvent)
    async def _changed(
        self, ctx: RunContext[DepsT], event: PlanCreatedEvent | PlanUpdatedEvent | PlanDeletedEvent
    ) -> None:
        if event.tool_call_id is None:
            return
        if (tracked := self._runs.get(ctx.run_id)) is not None:
            self._panels[event.tool_call_id] = await tracked.store.get_items()
            tracked.call_ids.add(event.tool_call_id)
        elif (
            self.fallback_conversation is not None
            and ctx.conversation_id == self.fallback_conversation()
            and (owner := run_planning(ctx)) is not None
        ):
            store = owner.resolve_store(ctx)
            self._runs[ctx.run_id] = _TrackedRun(store, {event.tool_call_id})
            self._panels[event.tool_call_id] = await store.get_items()

    def take(self, tool_call_id: str) -> Sequence[PlanItem] | None:
        return self._panels.pop(tool_call_id, None)


def render_plan_panel(items: Sequence[PlanItem]) -> Group:
    """The plan under the plan tool's header, a row per step: its mark, and the running one by its present-tense label."""
    rows: list[Text] = []
    for item in items:
        mark, role = _MARKS[item.status]
        label = item.active_form if item.status is TaskStatus.in_progress and item.active_form else item.content
        style = theme.color(role)
        row = Text(f'  {mark} ', style=style, overflow='ellipsis', no_wrap=True)
        if item.status in (TaskStatus.completed, TaskStatus.cancelled):
            style += ' strike'
        row.append(terminal_text(label, keep=''), style=style)
        rows.append(row)
    return Group(*rows)


def _create_private(path: Path) -> None:
    """Create `path` owner-only, like `sessions.db`, unless it exists: the plans are about the user's work."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with suppress(FileExistsError):
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))


async def _clear_deleted(database: Path, *, keep: str) -> None:
    """Clear the plans of conversations deleted from `sessions.db` beside `database` while planning was off."""
    sessions = database.with_name('sessions.db')
    planned = await to_thread.run_sync(_planned, database) - {keep}
    if not planned or not await to_thread.run_sync(sessions.exists):
        return
    store = SqliteSessionStore(database=sessions)
    offset = 0
    while planned and (page := await store.listing(limit=_PAGE, offset=offset, archived=None, order_by='created_at')):
        planned -= {summary.id for summary in page}
        offset += len(page)
    for conversation_id in planned:
        # Paging can miss a conversation saved meanwhile, so each one is looked up before its plan goes.
        try:
            await store.get(conversation_id=conversation_id)
        except LookupError:
            await clear_plan(database, conversation_id)


def _planned(database: Path) -> set[str]:
    with closing(sqlite3.connect(database)) as connection:
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'plan_items'").fetchone():
            return set()  # No plan was saved yet.
        return {row[0] for row in connection.execute('SELECT DISTINCT session FROM plan_items')}


async def clear_plan(database: Path | None, conversation_id: str) -> None:
    """Clear the saved plan for `conversation_id` when `database` exists."""
    if database is not None and await to_thread.run_sync(database.exists):
        await SqlitePlanStore(str(database), session=conversation_id).set_items([])


class PlanningPlugin(Plugin[NoSettings, DepsT]):
    """Harness `Planning` with a plan per saved conversation, and the plan drawn after each plan tool that changes it."""

    def __init__(self, host: PluginHost[DepsT], settings: NoSettings) -> None:
        super().__init__(host, settings)
        database = host.settings_database
        self._database = None if database is None else database.with_name(PLAN_DATABASE)
        self._planning = Planning[DepsT](store_resolver=self._store)
        self._panels = PlanPanels[DepsT]()

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        return (self._planning, self._panels)

    async def on_session_start(self, event: SessionStart) -> None:
        if self._database is None:
            return
        await to_thread.run_sync(_create_private, self._database)
        # Only a session that saves its conversations: an unsaved one's plan would look deleted.
        if event.reason == 'startup' and self.host.sessions is not None:
            try:
                await _clear_deleted(self._database, keep=self.host.conversation.conversation_id)
            except (sqlite3.Error, ValueError):  # Housekeeping: a busy or unreadable database is tried next start.
                _LOGGER.warning('Could not clear the plans of deleted conversations.', exc_info=True)

    async def on_conversation_deleted(self, event: ConversationDeleted) -> None:
        await clear_plan(self._database, event.conversation_id)

    def _store(self, ctx: RunContext[DepsT]) -> PlanStore:
        """The plan of the conversation on screen; any other run, such as a delegated task's, plans in memory."""
        conversation_id = self.host.conversation.conversation_id
        if self._database is None or ctx.conversation_id != conversation_id:
            return InMemoryPlanStore()
        store = SqlitePlanStore(str(self._database), session=conversation_id)
        self._panels.track(ctx.run_id, store)
        return store

    def render(self, event: AgentStreamEvent) -> RenderableType | None:
        if (
            isinstance(event, FunctionToolResultEvent)
            and (items := self._panels.take(event.part.tool_call_id)) is not None
        ):
            return render_plan_panel(items)
        return None
