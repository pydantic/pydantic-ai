"""The `planning` toolset: whole-plan replacement plus granular step tools."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Iterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Generic

import anyio
from pydantic import BaseModel

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec import BaseDurabilityCapability
from pydantic_ai.framing import register_tag, wrap
from pydantic_ai.messages import ToolReturn
from pydantic_ai.tools import AgentDepsT, RunContext, ToolFuncContext
from pydantic_ai.toolsets import FunctionToolset, ToolsetTool
from pydantic_ai_harness._run_capability import find_run_capability
from pydantic_ai_harness.planning._events import (
    PlanCompletedEvent,
    PlanCreatedEvent,
    PlanDeletedEvent,
    PlanStatusChangedEvent,
    PlanUpdatedEvent,
)
from pydantic_ai_harness.planning._types import PlanItem, PlanStatusUpdate, TaskStatus

if TYPE_CHECKING:
    from pydantic_ai_harness.planning._capability import Planning
    from pydantic_ai_harness.planning._store import PlanStore

WRITE_PLAN_DESCRIPTION = """\
Create or replace the entire plan. Pass the whole ordered list every time -- \
including steps that are unchanged, completed, or cancelled -- so there are no \
indices to track. Keep exactly one step `in_progress`. Call this first for \
multi-step work, then again as you start and finish steps.\
"""

READ_PLAN_DESCRIPTION = """\
Read the current plan: each step's id, content, and status, plus a progress \
summary. Use it before granular edits (the ids come from here) and to check \
what is left.\
"""

ADD_TASK_DESCRIPTION = """\
Append one new `pending` step without replacing the plan. Prefer this over \
write_plan when you only need to add a single step.\
"""

UPDATE_TASK_STATUS_DESCRIPTION = """\
Update one step's status by id. Set `in_progress` when you START a step and \
`completed` when it is fully done -- never mark work complete while tests fail \
or the implementation is partial.\
"""

UPDATE_TASK_STATUSES_DESCRIPTION = """\
Update several steps' statuses in one call -- ideal for handing off from a \
finished step to the next one. The whole batch is validated first: if any entry \
is invalid nothing is applied and the errors are returned. Entries apply in \
order, so when a batch both completes a prerequisite and starts its dependent, \
list the prerequisite's completion first.\
"""

REMOVE_TASK_DESCRIPTION = """\
Permanently delete a step by id -- use it for steps that are no longer relevant \
or were created in error. To mark work done, use update_task_status instead.\
"""

ADD_SUBTASK_DESCRIPTION = """\
Add a `pending` subtask under an existing step, creating a parent/child link. \
Break a complex step into a handful of independently completable subtasks, and \
complete them before completing the parent.\
"""

SET_DEPENDENCY_DESCRIPTION = """\
Record that one step must wait for another to complete. The dependent step is \
automatically marked `blocked` until its prerequisite is resolved (`completed` \
or `cancelled`). Self-dependencies, cycles, and duplicates are rejected.\
"""

GET_AVAILABLE_TASKS_DESCRIPTION = """\
List the steps that can be worked on now -- those that are not completed, not \
blocked, and have no incomplete dependencies. Use it to choose the next step \
when dependencies are involved.\
"""

CORE_TOOL_NAMES = ('write_plan', 'read_plan', 'add_task', 'update_task_status', 'update_task_statuses', 'remove_task')
"""Tools registered in every mode."""

SUBTASK_TOOL_NAMES = ('add_subtask', 'set_dependency', 'get_available_tasks')
"""Tools registered only when `enable_subtasks` is set."""

_ALL_DONE_NOTE = 'All steps are completed. Do NOT call read_plan again -- respond to the user with a summary instead.'
_MULTI_IN_PROGRESS_NOTE = '\n\nNote: keep only one step in_progress at a time.'

_ICONS = {
    TaskStatus.pending: '[ ]',
    TaskStatus.in_progress: '[~]',
    TaskStatus.completed: '[x]',
    TaskStatus.cancelled: '[-]',
    TaskStatus.blocked: '[!]',
}


def available_tool_names(*, subtasks: bool) -> set[str]:
    """Return every tool name the toolset registers in the given mode."""
    return {*CORE_TOOL_NAMES, *(SUBTASK_TOOL_NAMES if subtasks else ())}


def reject_unknown_tool_names(names: Iterable[str] | None, offered: set[str], *, field: str) -> None:
    """Raise if `names` mentions a tool this mode does not register.

    A typo here is otherwise inert -- an unknown `descriptions` key is ignored, and an unknown
    `tools` entry silently narrows nothing -- so it surfaces at construction instead of as a
    tool the model never sees. Subtask tool names are only offered with `enable_subtasks`.
    """
    if names is None:
        return
    unknown = sorted(set(names) - offered)
    if unknown:
        raise ValueError(f'Unknown planning {field}: {", ".join(unknown)}. Available: {", ".join(sorted(offered))}.')


def status_icon(status: TaskStatus) -> str:
    """Return the one-glyph status marker for a step."""
    return _ICONS[status]


def _item_line(number: int, item: PlanItem) -> str:
    return f'{number}. {status_icon(item.status)} [{item.id}] {item.content}'


def render_plan(items: list[PlanItem]) -> str:
    """Render the compact classic checklist with a one-line progress summary."""
    if not items:
        return 'No plan yet.'
    lines = [f'{index}. {status_icon(item.status)} {item.content}' for index, item in enumerate(items, 1)]
    completed = sum(1 for item in items if item.status is TaskStatus.completed)
    lines.append(f'({completed}/{len(items)} completed)')
    return '\n'.join(lines)


PLAN_ORIGIN = 'pydantic-ai-harness.planning.plan_reminder.v1'
"""The `origin` in the `metadata` of a plan the planning tools returned.

A plan tool's `ToolReturnPart` carries `{'origin': PLAN_ORIGIN, 'plan': <framed plan>}`. A plan `Planning` records is a
`PlanReminderPart`; an earlier version recorded a `TextContent` with `{'origin': PLAN_ORIGIN}` instead. `Planning`
finds the latest plan in the conversation by this metadata and that type, never by text.
"""

_PLAN_REMINDER_TAG = register_tag('plan_reminder')
"""The frame the plan is shown in. Registered, so core's own data frames escape it too."""


def framed_plan(items: list[PlanItem]) -> str:
    """The plan rendered in its `<plan_reminder>` frame, as a plan tool returns it."""
    return frame_plan_text(render_plan(items))


def frame_plan_text(plan: str) -> str:
    """A rendered plan in its `<plan_reminder>` frame, as a plan tool returns it.

    The steps are written by the model, so the `<` of every opening or closing `plan_reminder` tag and of every other
    framing tag is escaped as `&lt;`.
    """
    return wrap(_PLAN_REMINDER_TAG, f'\n{plan}\n')


class _PlanReply(str):
    """A plan tool's reply that ends with the plan it left, so `call_tool` can mark that plan in the tool return."""

    plan: str

    def __new__(cls, message: str, items: list[PlanItem], suffix: str = '') -> _PlanReply:
        plan = framed_plan(items)
        reply = super().__new__(cls, f'{message}\n\n{plan}{suffix}')
        reply.plan = plan
        return reply


def find_item(items: list[PlanItem], item_id: str) -> PlanItem | None:
    """Return the step with `item_id` from a snapshot list, or `None`."""
    return next((item for item in items if item.id == item_id), None)


def has_cycle(items: list[PlanItem], item_id: str, depends_on_id: str) -> bool:
    """Return whether making `item_id` depend on `depends_on_id` would form a cycle."""
    by_id = {item.id: item for item in items}
    visited: set[str] = set()

    def visit(current: str) -> bool:
        if current == item_id:
            return True
        if current in visited:
            return False
        visited.add(current)
        node = by_id.get(current)
        if node is not None:
            return any(visit(dep) for dep in node.depends_on)
        return False

    return visit(depends_on_id)


def is_terminal(status: TaskStatus) -> bool:
    """Return whether `status` is terminal -- a step that will not progress further."""
    return status in (TaskStatus.completed, TaskStatus.cancelled)


def is_blocked(items: list[PlanItem], item: PlanItem) -> bool:
    """Return whether `item` has a dependency that is not yet resolved.

    A terminal prerequisite (completed or cancelled) no longer blocks -- a
    cancelled step will never complete, so it must not hold up its dependents.
    """
    by_id = {node.id: node for node in items}
    for dep_id in item.depends_on:
        dep = by_id.get(dep_id)
        if dep is not None and not is_terminal(dep.status):
            return True
    return False


def dependency_block_transitions(items: list[PlanItem]) -> Iterator[tuple[PlanItem, TaskStatus]]:
    """Yield `(item, new_status)` for each step whose dependency-driven block must change.

    A step with an unresolved prerequisite becomes `blocked`; a `blocked` step
    whose prerequisites are all resolved returns to `pending`. Steps without
    dependencies, and terminal steps, are left as they are. Every transition is
    computed against the same input snapshot, so callers can apply them in any
    order.
    """
    for item in items:
        if not item.depends_on:
            continue
        blocked = is_blocked(items, item)
        if blocked and item.status in (TaskStatus.pending, TaskStatus.in_progress):
            yield item, TaskStatus.blocked
        elif not blocked and item.status is TaskStatus.blocked:
            yield item, TaskStatus.pending


def _duplicate_ids_error(items: list[PlanItem]) -> str | None:
    ids = [item.id for item in items]
    duplicates = sorted({id_ for id_ in ids if ids.count(id_) > 1})
    if duplicates:
        return f'Duplicate step ids: {", ".join(duplicates)}. Every step needs a unique id.'
    return None


def validate_hierarchy(items: list[PlanItem]) -> str | None:
    """Return an error if the plan has duplicate ids, broken/cyclic parents, or bad dependencies, else `None`."""
    if error := _duplicate_ids_error(items):
        return error
    by_id = {item.id: item for item in items}
    return (
        _unknown_reference_error(items, by_id)
        or _parent_cycle_error(items, by_id)
        or _dependency_cycle_error(items, by_id)
    )


def _unknown_reference_error(items: list[PlanItem], by_id: dict[str, PlanItem]) -> str | None:
    for item in items:
        if item.parent_id is not None and item.parent_id not in by_id:
            return f"Step '{item.id}' has parent_id '{item.parent_id}', which is not in the plan."
        for dep_id in item.depends_on:
            if dep_id not in by_id:
                return f"Step '{item.id}' depends on '{dep_id}', which is not in the plan."
    return None


def _parent_cycle_error(items: list[PlanItem], by_id: dict[str, PlanItem]) -> str | None:
    for item in items:
        seen: set[str] = set()
        parent_id = item.parent_id
        while parent_id is not None:
            if parent_id in seen:
                return f"Step '{item.id}' is part of a parent cycle."
            seen.add(parent_id)
            parent = by_id.get(parent_id)
            parent_id = parent.parent_id if parent is not None else None
    return None


def _dependency_cycle_error(items: list[PlanItem], by_id: dict[str, PlanItem]) -> str | None:
    color: dict[str, int] = {}
    for item in items:
        if color.get(item.id, 0) == 0 and _has_dependency_cycle(by_id, color, item.id):
            return 'Plan has a dependency cycle.'
    return None


def _has_dependency_cycle(by_id: dict[str, PlanItem], color: dict[str, int], node_id: str) -> bool:
    color[node_id] = 1
    for dep_id in by_id[node_id].depends_on:
        state = color.get(dep_id, 0)
        if state == 1 or (state == 0 and _has_dependency_cycle(by_id, color, dep_id)):
            return True
    color[node_id] = 2
    return False


def render_flat(items: list[PlanItem], *, subtasks: bool) -> str:
    """Render the detailed numbered list with ids, annotating parents/dependencies."""
    lines = ['Current plan:']
    for index, item in enumerate(items, 1):
        lines.append(_item_line(index, item))
        if subtasks and item.parent_id:
            lines.append(f'   (subtask of: {item.parent_id})')
        if subtasks and item.depends_on:
            lines.append(f'   (depends on: {", ".join(item.depends_on)})')
    return '\n'.join(lines)


def render_tree(items: list[PlanItem]) -> str:
    """Render the plan as an indented parent/child tree."""
    children: dict[str | None, list[PlanItem]] = {}
    for item in items:
        children.setdefault(item.parent_id, []).append(item)
    lines = ['Current plan (hierarchical view):']
    counter = [0]
    seen: set[str] = set()

    def walk(parent_id: str | None, depth: int) -> None:
        for item in children.get(parent_id, []):
            if item.id in seen:
                continue
            seen.add(item.id)
            counter[0] += 1
            indent = '  ' * depth
            lines.append(f'{indent}{_item_line(counter[0], item)}')
            if item.depends_on:
                lines.append(f'{indent}   depends on: {", ".join(item.depends_on)}')
            walk(item.id, depth + 1)

    walk(None, 0)
    return '\n'.join(lines)


def _counts(items: list[PlanItem]) -> dict[TaskStatus, int]:
    counts = {status: 0 for status in TaskStatus}
    for item in items:
        counts[item.status] += 1
    return counts


def status_counts_line(items: list[PlanItem]) -> str:
    """Render the `X completed, Y in progress, Z pending` status tally."""
    counts = _counts(items)
    parts = [f'{counts[TaskStatus.completed]} completed']
    if counts[TaskStatus.blocked] > 0:
        parts.append(f'{counts[TaskStatus.blocked]} blocked')
    parts.append(f'{counts[TaskStatus.in_progress]} in progress')
    parts.append(f'{counts[TaskStatus.pending]} pending')
    if counts[TaskStatus.cancelled] > 0:
        parts.append(f'{counts[TaskStatus.cancelled]} cancelled')
    return ', '.join(parts)


def render_summary(items: list[PlanItem]) -> str:
    """Render the trailing `Summary:` block, with the all-done note when finished."""
    counts = _counts(items)
    summary = f'Summary: {status_counts_line(items)}'
    active = counts[TaskStatus.pending] + counts[TaskStatus.in_progress] + counts[TaskStatus.blocked]
    if active == 0 and counts[TaskStatus.completed] > 0:
        summary += f'\n\n{_ALL_DONE_NOTE}'
    return summary


_TOOL_CALL_STORE: ContextVar[PlanStore | None] = ContextVar(
    'pydantic_ai_harness.planning.tool_call_store', default=None
)
"""The store a plan tool call resolved once, for the durable operations it makes to share."""


def tool_call_store() -> PlanStore | None:
    """The store the current plan tool call resolved, if a plan tool call is running."""
    return _TOOL_CALL_STORE.get()


async def resolve_run_store(
    ctx: RunContext[AgentDepsT], capability: Planning[AgentDepsT], toolset: PlanningToolset[AgentDepsT]
) -> PlanStore:
    """Resolve the store through the run's copy of the capability, which shares `toolset`.

    The copy holds the store `for_run` resolved once for the run. A durable worker's tree holds
    the construction-time capability instead, so the store is resolved for this call without
    caching it there, where it would leak into later runs. A toolset used outside such a tree
    keeps `capability`'s store.
    """
    run_capability = find_run_capability(ctx, capability, toolset)
    if run_capability is None:
        return capability.resolve_store(ctx)
    if run_capability is capability:
        run_capability = await run_capability.for_run(ctx)
    return run_capability.resolve_store(ctx)


class PlanItemUpdate(BaseModel):
    """The fields `PlanStore.update_item` changes; `None` leaves a field as it is."""

    content: str | None = None
    status: TaskStatus | None = None
    active_form: str | None = None
    parent_id: str | None = None
    depends_on: list[str] | None = None


@dataclass(frozen=True)
class PlanStoreOperations(Generic[AgentDepsT]):
    """The durable operations a `Planning` capability runs each plan store call through, and its run's plan calls."""

    get_items: Callable[[RunContext[AgentDepsT]], Awaitable[list[PlanItem]]]
    set_items: Callable[[RunContext[AgentDepsT], list[PlanItem]], Awaitable[None]]
    get_item: Callable[[RunContext[AgentDepsT], str], Awaitable[PlanItem | None]]
    add_item: Callable[[RunContext[AgentDepsT], PlanItem], Awaitable[PlanItem]]
    update_item: Callable[[RunContext[AgentDepsT], str, PlanItemUpdate], Awaitable[PlanItem | None]]
    remove_item: Callable[[RunContext[AgentDepsT], str], Awaitable[bool]]
    plan_calls: Callable[[RunContext[AgentDepsT]], set[str]]
    """The ids of the run's plan tool calls that are running or replied with the plan."""


@dataclass(frozen=True)
class _RecordedPlanStore(Generic[AgentDepsT]):
    """A `PlanStore` for one tool call that runs each store call as a durable operation."""

    operations: PlanStoreOperations[AgentDepsT]
    ctx: RunContext[AgentDepsT]

    async def get_items(self) -> list[PlanItem]:
        return await self.operations.get_items(self.ctx)

    async def set_items(self, items: list[PlanItem]) -> None:
        await self.operations.set_items(self.ctx, items)

    async def get_item(self, item_id: str) -> PlanItem | None:
        return await self.operations.get_item(self.ctx, item_id)

    async def add_item(self, item: PlanItem) -> PlanItem:
        return await self.operations.add_item(self.ctx, item)

    async def update_item(
        self,
        item_id: str,
        *,
        content: str | None = None,
        status: TaskStatus | None = None,
        active_form: str | None = None,
        parent_id: str | None = None,
        depends_on: list[str] | None = None,
    ) -> PlanItem | None:
        update = PlanItemUpdate(
            content=content, status=status, active_form=active_form, parent_id=parent_id, depends_on=depends_on
        )
        return await self.operations.update_item(self.ctx, item_id, update)

    async def remove_item(self, item_id: str) -> bool:
        return await self.operations.remove_item(self.ctx, item_id)


def run_durability(ctx: RunContext[AgentDepsT]) -> BaseDurabilityCapability[AgentDepsT] | None:
    """The durability capability of this run's agent, under which its tool calls may run in durable units."""
    # A durable unit's context holds the run tree too: an in-process unit gets a copy of the run's context, and one in
    # another process gets the worker agent's tree attached when its context is restored.
    root = ctx.root_capability
    if root is None:
        return None
    found: BaseDurabilityCapability[AgentDepsT] | None = None

    def check(capability: AbstractCapability[AgentDepsT]) -> None:
        nonlocal found
        if isinstance(capability, BaseDurabilityCapability):
            found = capability

    root.apply(check)
    return found


def _runs_function_tools_in_workflow_code(ctx: RunContext[AgentDepsT]) -> bool:
    """Whether this run is in durable workflow code under an engine that doesn't wrap function tools in units."""
    return ctx.durability.runs_function_tools_inline


class PlanningToolset(FunctionToolset[AgentDepsT]):
    """Plan tools registered against a `Planning` capability's resolved store.

    `write_plan` (whole-plan replacement) is always present, alongside granular
    `read_plan`, `add_task`, `update_task_status`, `update_task_statuses`, and
    `remove_task`. When `enable_subtasks` is set, `add_subtask`, `set_dependency`,
    and `get_available_tasks` are added and the `blocked` status becomes valid.

    `Planning` passes `operations` so that each store call a plan tool makes runs
    as one of its durable operations, whose result durable execution records
    instead of repeating the call on recovery. A `PlanningToolset` built without
    `operations` calls its store directly, so under durable execution its store
    calls are neither recorded nor kept in order.
    """

    def __init__(
        self, capability: Planning[AgentDepsT], *, operations: PlanStoreOperations[AgentDepsT] | None = None
    ) -> None:
        super().__init__(id='planning')
        self._capability = capability
        self._operations = operations
        self._subtasks = capability.enable_subtasks
        # A store is keyed by `id()`, as it need not be hashable; `call_tool` holds it while its entry exists.
        self._locks: dict[tuple[str, object], anyio.Lock] = {}
        descriptions = capability.descriptions or {}
        offered = available_tool_names(subtasks=self._subtasks)
        reject_unknown_tool_names(capability.tools, offered, field='tools')
        reject_unknown_tool_names(descriptions, offered, field='descriptions')
        selected = offered if capability.tools is None else set(capability.tools)

        def register(name: str, function: ToolFuncContext[AgentDepsT, ...], default_description: str) -> None:
            if name in selected:
                self.add_function(function, name=name, description=descriptions.get(name, default_description))

        # Registration order is the order the model sees the tools in.
        register('write_plan', self.write_plan, WRITE_PLAN_DESCRIPTION)
        register('read_plan', self.read_plan_tree if self._subtasks else self.read_plan, READ_PLAN_DESCRIPTION)
        register('add_task', self.add_task, ADD_TASK_DESCRIPTION)
        register('update_task_status', self.update_task_status, UPDATE_TASK_STATUS_DESCRIPTION)
        register('update_task_statuses', self.update_task_statuses, UPDATE_TASK_STATUSES_DESCRIPTION)
        register('remove_task', self.remove_task, REMOVE_TASK_DESCRIPTION)
        register('add_subtask', self.add_subtask, ADD_SUBTASK_DESCRIPTION)
        register('set_dependency', self.set_dependency, SET_DEPENDENCY_DESCRIPTION)
        register('get_available_tasks', self.get_available_tasks, GET_AVAILABLE_TASKS_DESCRIPTION)

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        """Run each plan tool call alone under durable execution, unless a store keeps the plan and tools run in units.

        Without a configured store, a durable agent's run keeps the plan in capability state, which is copied into
        each tool call when it starts and written back when it ends. Two plan tool calls running at once would each
        start from the plan before the other's change, and the second to finish would raise rather than lose it, so
        they run one at a time, each starting from the plan the last one left. A run its durable engine recorded before
        this, which `Planning.before_run` finds out, keeps scheduling them alongside other tool calls, so its replay
        finds its recorded units where it recorded them.

        With a configured store, the same applies under an engine that runs function tools in workflow code, as DBOS
        does: there a plan tool's store calls are recorded steps in the workflow, and a plan tool makes several with
        awaits between them, so one running alongside other tool calls would interleave its steps by timing, and a
        replay could find them in a different order. Engines that run each tool in its own unit, like Temporal and
        Prefect, record no such steps, so tools on a configured store keep running alongside each other.
        """
        tools = await super().get_tools(ctx)
        keeps_run_plan = self._capability.store is None and self._capability.store_resolver is None
        sequential_run_plan = (
            keeps_run_plan and run_durability(ctx) is not None and self._capability.sequential_plan_tools(ctx)
        )
        if not sequential_run_plan and (self._operations is None or not _runs_function_tools_in_workflow_code(ctx)):
            return tools
        return {name: replace(tool, tool_def=replace(tool.tool_def, sequential=True)) for name, tool in tools.items()}

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        """Run the tool, marking the plan a plan-changing tool returns so `Planning` can find it in the history.

        Plan tools write back changes built from an earlier read, so calls from the same run, and calls on the
        same store, take turns: two running at once could each overwrite the other's change. A run's calls take
        turns even when a durable worker resolves a new store object for each. With durable operations, the run's
        store is resolved once for the call, so each durable operation it makes uses that store.
        """
        store = await resolve_run_store(ctx, self._capability, self)
        # Tracked from the start, as a background call can change the store before its reply arrives.
        call_id = ctx.tool_call_id
        calls = set[str]() if self._operations is None else self._operations.plan_calls(ctx)
        if call_id is not None:
            calls.add(call_id)
        result: Any = None
        try:
            # Always the run's turn first, so two calls can't each hold the lock the other waits for.
            async with self._turn(('run', ctx.run_id)), self._turn(('store', id(store))):
                if self._operations is None:
                    result = await super().call_tool(name, tool_args, ctx, tool)
                else:
                    token = _TOOL_CALL_STORE.set(store)
                    try:
                        result = await super().call_tool(name, tool_args, ctx, tool)
                    finally:
                        _TOOL_CALL_STORE.reset(token)
        finally:
            if call_id is not None and not isinstance(result, _PlanReply):
                calls.discard(call_id)
        if isinstance(result, _PlanReply):
            return ToolReturn(str(result), metadata={'origin': PLAN_ORIGIN, 'plan': result.plan})
        return result

    @asynccontextmanager
    async def _turn(self, key: tuple[str, object]) -> AsyncGenerator[None]:
        lock = self._locks.setdefault(key, anyio.Lock(fast_acquire=True))
        try:
            async with lock:
                yield
        finally:
            if not lock.locked() and self._locks.get(key) is lock:
                del self._locks[key]

    def _plan_reply(self, message: str, items: list[PlanItem], suffix: str = '', *, bare_plan: bool = False) -> str:
        """A plan-changing tool's reply: ending with the framed plan when `Planning` shows the model its plan.

        With `inject=False`, the reply doesn't carry the plan: it's the message, with the bare checklist after it for
        `write_plan` (`bare_plan`).
        """
        if self._capability.inject:
            return _PlanReply(message, items, suffix)
        if bare_plan:
            return f'{message}\n\n{render_plan(items)}{suffix}'
        return f'{message}{suffix}'

    async def _resolve(self, ctx: RunContext[AgentDepsT]) -> PlanStore:
        """The store for this call: through the capability's durable operations inside a tool call.

        A plan method called directly, outside `call_tool`, has no tool call store for its operations
        to share, so it resolves one store and uses it for the whole call.
        """
        if self._operations is not None and tool_call_store() is not None:
            return _RecordedPlanStore(self._operations, ctx)
        return await resolve_run_store(ctx, self._capability, self)

    def _valid_status(self, status: TaskStatus) -> bool:
        return self._subtasks or status is not TaskStatus.blocked

    async def _emit_changes(self, ctx: RunContext[AgentDepsT], before: list[PlanItem], after: list[PlanItem]) -> None:
        """Emit typed run events for the difference between two store snapshots.

        Each plan tool that changes the plan calls this after its last store call. Under an engine
        that runs function tools in workflow code, like DBOS, the event stream handler's steps for
        these events start while the tool is still running and share its step counter, so store
        calls made after emitting could replay in a different order than they were recorded.
        """
        old = {item.id: item for item in before}
        new = {item.id: item for item in after}
        for item in after:
            previous = old.get(item.id)
            if previous is None:
                await ctx.emit(PlanCreatedEvent(item=item))
                continue
            if item == previous:
                continue
            await ctx.emit(PlanUpdatedEvent(item=item, previous_item=previous))
            if item.status == previous.status:
                continue
            await ctx.emit(PlanStatusChangedEvent(item=item, previous_item=previous))
            if item.status is TaskStatus.completed:
                await ctx.emit(PlanCompletedEvent(item=item, previous_item=previous))
        for item in before:
            if item.id not in new:
                await ctx.emit(PlanDeletedEvent(item=item))

    async def write_plan(self, ctx: RunContext[AgentDepsT], items: list[PlanItem]) -> str:
        """Create or replace the whole plan.

        Args:
            ctx: Framework-provided run context.
            items: The complete ordered list of plan steps.
        """
        new_items = [item.model_copy(deep=True) for item in items]
        if error := _duplicate_ids_error(new_items):
            return f'Plan not updated: {error}'
        for item in new_items:
            if error := self._step_error(item):
                return error
        if self._subtasks:
            error = validate_hierarchy(new_items)
            if error is not None:
                return f'Plan not updated: {error}'
            # Reconcile dependency blocks in memory before storing, so `write_plan`
            # commits one bulk `set_items` and stays event-silent (no per-step events).
            for item, new_status in list(dependency_block_transitions(new_items)):
                item.status = new_status
        store = await self._resolve(ctx)
        before = await store.get_items()
        await store.set_items(new_items)
        # Render what the store holds rather than `new_items`: on a durable replay, steps given no
        # `id` are assigned fresh ones here, while the store's recorded result keeps the original ids.
        after = await store.get_items()
        await self._emit_changes(ctx, before, after)
        in_progress = sum(1 for item in after if item.status is TaskStatus.in_progress)
        note = '' if in_progress <= 1 else _MULTI_IN_PROGRESS_NOTE
        return self._plan_reply(f'Plan updated: {len(after)} step(s).', after, note, bare_plan=True)

    def _step_error(self, item: PlanItem) -> str | None:
        """Why `write_plan` refuses `item` under this toolset's subtask setting, or `None`."""
        if not self._valid_status(item.status):
            return f"Plan not updated: status '{item.status.value}' is only valid with subtasks enabled."
        if not self._subtasks and (item.parent_id is not None or item.depends_on):
            # Storing them would be a write the plan does not reflect: nothing reconciles
            # dependencies without the subtask tools, and no view renders the hierarchy.
            return (
                f"Plan not updated: step '{item.content}' sets parent_id/depends_on, which are "
                'only valid with subtasks enabled.'
            )
        if item.status is TaskStatus.blocked and not item.depends_on:
            # Nothing would ever free it: reconciliation only touches steps that have
            # dependencies, and `get_available_tasks` excludes `blocked`.
            return f"Plan not updated: step '{item.content}' is blocked but depends on nothing."
        return None

    async def read_plan(self, ctx: RunContext[AgentDepsT]) -> str:
        """Read the current plan."""
        store = await self._resolve(ctx)
        items = await store.get_items()
        if not items:
            return 'No plan yet. Use write_plan to create one.'
        return f'{render_flat(items, subtasks=False)}\n\n{render_summary(items)}'

    async def read_plan_tree(self, ctx: RunContext[AgentDepsT], hierarchical: bool = False) -> str:
        """Read the current plan.

        Args:
            ctx: Framework-provided run context.
            hierarchical: Render subtasks as an indented tree instead of a flat list.
        """
        store = await self._resolve(ctx)
        items = await store.get_items()
        if not items:
            return 'No plan yet. Use write_plan to create one.'
        body = render_tree(items) if hierarchical else render_flat(items, subtasks=True)
        return f'{body}\n\n{render_summary(items)}'

    async def add_task(self, ctx: RunContext[AgentDepsT], content: str, active_form: str = '') -> str:
        """Add one new pending step.

        Args:
            ctx: Framework-provided run context.
            content: The step description in imperative form.
            active_form: Optional present-continuous label, e.g. "Fix bug" -> "Fixing bug".
        """
        store = await self._resolve(ctx)
        before = await store.get_items()
        item = await store.add_item(PlanItem(content=content, active_form=active_form))
        after = await store.get_items()
        await self._emit_changes(ctx, before, after)
        return self._plan_reply(f"Added step '{content}' with id: {item.id}", after)

    async def _sync_dependency_blocks(self, store: PlanStore) -> None:
        """Keep dependency-driven `blocked` status in sync after a status change.

        A step with dependencies is `blocked` while any prerequisite is incomplete
        and returns to `pending` once they all complete. Steps without dependencies,
        and completed/cancelled steps, are left untouched. Each transition is written
        through the store, so the granular tools emit `status_changed` events for it.
        """
        items = await store.get_items()
        for item, new_status in list(dependency_block_transitions(items)):
            await store.update_item(item.id, status=new_status)

    @staticmethod
    def _refuse_inert_block(items: list[PlanItem], item: PlanItem, status: TaskStatus) -> str | None:
        """Refuse a `blocked` that the dependency reconciliation would undo in the same call.

        A step whose prerequisites are all resolved is not blocked by anything, so
        `dependency_block_transitions` returns it to `pending` immediately. Applying the write
        and then silently reversing it, while the reply says it worked, is the worst of the
        three available answers. A step with no dependencies at all is a different case and
        stays supported: nothing reconciles it, so a manual block there persists.
        """
        if status is not TaskStatus.blocked or not item.depends_on or is_blocked(items, item):
            return None
        return f"Cannot block '{item.content}': every step it depends on is already resolved."

    @staticmethod
    async def _stored_status(store: PlanStore, task_id: str, requested: TaskStatus) -> str:
        """The status the store now holds, which is not always the one that was asked for.

        Reconciliation may have blocked the step on an unmet dependency. Reporting the request
        instead would tell the model one thing and show it another in the next turn's plan.
        """
        item = await store.get_item(task_id)
        return (requested if item is None else item.status).value

    async def update_task_status(self, ctx: RunContext[AgentDepsT], task_id: str, status: TaskStatus) -> str:
        """Update one step's status by id.

        Args:
            ctx: Framework-provided run context.
            task_id: Id of the step to update.
            status: New status.
        """
        store = await self._resolve(ctx)
        if not self._valid_status(status):
            return "Invalid status 'blocked': subtasks are not enabled on this capability."
        items = await store.get_items()
        item = find_item(items, task_id)
        if item is None:
            return f"Step with id '{task_id}' not found."
        if self._subtasks and status is TaskStatus.in_progress and is_blocked(items, item):
            return f"Cannot start '{item.content}': it has incomplete dependencies."
        if refusal := self._refuse_inert_block(items, item, status):
            return refusal
        await store.update_item(task_id, status=status)
        await self._sync_dependency_blocks(store)
        after = await store.get_items()
        stored = await self._stored_status(store, task_id, status)
        await self._emit_changes(ctx, items, after)
        return self._plan_reply(f"Updated step '{item.content}' status to '{stored}'.", after)

    async def update_task_statuses(self, ctx: RunContext[AgentDepsT], updates: list[PlanStatusUpdate]) -> str:
        """Update several steps' statuses in one call.

        The batch is validated as a unit -- if any entry is invalid, nothing is
        applied. Valid updates are then written to the store sequentially (the
        store, not this method, decides how each write is committed).

        Args:
            ctx: Framework-provided run context.
            updates: The `{task_id, status}` entries to apply.
        """
        store = await self._resolve(ctx)
        if not updates:
            return 'No updates provided.'
        # Validate against a projection so earlier entries are visible to later ones
        # (e.g. completing a prerequisite and starting its dependent in one call).
        before = await store.get_items()
        projected = [item.model_copy(deep=True) for item in before]
        errors: list[str] = []
        resolved: list[tuple[PlanItem, TaskStatus]] = []
        for update in updates:
            if not self._valid_status(update.status):
                errors.append(f"Invalid status 'blocked' for '{update.task_id}': subtasks are not enabled.")
                continue
            item = find_item(projected, update.task_id)
            if item is None:
                errors.append(f"Step with id '{update.task_id}' not found.")
                continue
            if self._subtasks and update.status is TaskStatus.in_progress and is_blocked(projected, item):
                errors.append(f"Cannot start '{item.content}': it has incomplete dependencies.")
                continue
            if refusal := self._refuse_inert_block(projected, item, update.status):
                errors.append(refusal)
                continue
            item.status = update.status
            resolved.append((item, update.status))
        if errors:
            return 'No changes applied. Errors:\n' + '\n'.join(f'- {error}' for error in errors)
        for item, status in resolved:
            await store.update_item(item.id, status=status)
        await self._sync_dependency_blocks(store)
        after = await store.get_items()
        lines = [
            f'- [{item.id}] {item.content} -> {await self._stored_status(store, item.id, status)}'
            for item, status in resolved
        ]
        await self._emit_changes(ctx, before, after)
        return self._plan_reply(f'Updated {len(resolved)} step(s):\n' + '\n'.join(lines), after)

    async def remove_task(self, ctx: RunContext[AgentDepsT], task_id: str) -> str:
        """Remove a step by id.

        Args:
            ctx: Framework-provided run context.
            task_id: Id of the step to remove.
        """
        store = await self._resolve(ctx)
        before = await store.get_items()
        item = await store.get_item(task_id)
        if item is None:
            return f"Step with id '{task_id}' not found."
        await store.remove_item(task_id)
        subtasks_removed = await self._cleanup_after_removal(store, task_id) if self._subtasks else 0
        after = await store.get_items()
        await self._emit_changes(ctx, before, after)
        extra = f' and {subtasks_removed} subtask(s)' if subtasks_removed else ''
        return self._plan_reply(f"Removed step '{item.content}' (id: {task_id}){extra}.", after)

    async def _cleanup_after_removal(self, store: PlanStore, removed_id: str) -> int:
        """Cascade-remove the deleted step's descendants and drop dangling `depends_on` refs.

        Returns the number of descendant subtasks removed. Prevents orphaned
        subtasks and stale dependencies (which `is_blocked` would treat as met).
        """
        items = await store.get_items()
        children: dict[str, list[str]] = {}
        for item in items:
            if item.parent_id is not None:
                children.setdefault(item.parent_id, []).append(item.id)
        descendants: list[str] = []
        stack = list(children.get(removed_id, []))
        while stack:
            current = stack.pop()
            descendants.append(current)
            stack.extend(children.get(current, []))
        for descendant_id in descendants:
            await store.remove_item(descendant_id)
        gone = {removed_id, *descendants}
        stripped: list[str] = []
        for item in await store.get_items():
            if any(dep in gone for dep in item.depends_on):
                await store.update_item(item.id, depends_on=[dep for dep in item.depends_on if dep not in gone])
                stripped.append(item.id)
        # Only unblock steps whose dependencies we just changed -- removing a
        # prerequisite can free a dependent, but must not touch unrelated blocks.
        remaining = await store.get_items()
        for item in remaining:
            if item.id in stripped and item.status is TaskStatus.blocked and not is_blocked(remaining, item):
                await store.update_item(item.id, status=TaskStatus.pending)
        return len(descendants)

    async def add_subtask(
        self, ctx: RunContext[AgentDepsT], parent_id: str, content: str, active_form: str = ''
    ) -> str:
        """Add a subtask under an existing step.

        Args:
            ctx: Framework-provided run context.
            parent_id: Id of the parent step.
            content: The subtask description in imperative form.
            active_form: Optional present-continuous label.
        """
        store = await self._resolve(ctx)
        before = await store.get_items()
        parent = await store.get_item(parent_id)
        if parent is None:
            return f"Parent step with id '{parent_id}' not found."
        item = await store.add_item(PlanItem(content=content, active_form=active_form, parent_id=parent_id))
        after = await store.get_items()
        await self._emit_changes(ctx, before, after)
        return self._plan_reply(f"Added subtask '{content}' with id: {item.id} (parent: {parent_id})", after)

    async def set_dependency(self, ctx: RunContext[AgentDepsT], task_id: str, depends_on_id: str) -> str:
        """Make one step depend on another.

        Args:
            ctx: Framework-provided run context.
            task_id: The step that depends on another (it may become blocked).
            depends_on_id: The prerequisite that must complete first.
        """
        store = await self._resolve(ctx)
        items = await store.get_items()
        item = find_item(items, task_id)
        if item is None:
            return f"Step with id '{task_id}' not found."
        dependency = find_item(items, depends_on_id)
        if dependency is None:
            return f"Dependency step with id '{depends_on_id}' not found."
        if task_id == depends_on_id:
            return 'A step cannot depend on itself.'
        if has_cycle(items, task_id, depends_on_id):
            return 'Cannot add dependency: it would create a cycle.'
        if depends_on_id in item.depends_on:
            return 'Dependency already exists.'
        new_depends_on = [*item.depends_on, depends_on_id]
        if (
            not is_terminal(dependency.status)
            and not is_terminal(item.status)
            and item.status is not TaskStatus.blocked
        ):
            await store.update_item(task_id, depends_on=new_depends_on, status=TaskStatus.blocked)
            after = await store.get_items()
            await self._emit_changes(ctx, items, after)
            return self._plan_reply(
                f"Added dependency: '{item.content}' now depends on '{dependency.content}'. Step automatically blocked.",
                after,
            )
        await store.update_item(task_id, depends_on=new_depends_on)
        # A step already `blocked` keeps its status above, which leaves it blocked on a
        # prerequisite that may be terminal -- and so excluded from `get_available_tasks`
        # with nothing left to free it. Every other write reconciles; so does this one.
        await self._sync_dependency_blocks(store)
        after = await store.get_items()
        await self._emit_changes(ctx, items, after)
        return self._plan_reply(f"Added dependency: '{item.content}' now depends on '{dependency.content}'.", after)

    async def get_available_tasks(self, ctx: RunContext[AgentDepsT]) -> str:
        """List steps that can be worked on now (no incomplete dependencies)."""
        store = await self._resolve(ctx)
        items = await store.get_items()
        available = [
            item
            for item in items
            if item.status not in (TaskStatus.completed, TaskStatus.blocked, TaskStatus.cancelled)
            and not is_blocked(items, item)
        ]
        if not available:
            return 'No available steps. All steps are either completed, cancelled, or blocked.'
        lines = ['Available steps (no blocking dependencies):']
        lines.extend(_item_line(index, item) for index, item in enumerate(available, 1))
        return '\n'.join(lines)
