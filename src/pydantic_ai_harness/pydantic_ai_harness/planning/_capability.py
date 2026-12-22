"""The `Planning` capability: task planning, with the current plan stated to the model as a `PlanState`."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from copy import copy
from dataclasses import KW_ONLY, dataclass, field
from typing import TYPE_CHECKING, Literal, Self

from pydantic_ai.capabilities import AbstractCapability, durable_operation
from pydantic_ai.messages import DataCapabilityPart, ModelSource, StatePart
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import AgentToolset
from pydantic_ai_harness._warn import positional_args_deprecated, warn_argument_ignored
from pydantic_ai_harness.planning._store import InMemoryPlanStore, PlanStore
from pydantic_ai_harness.planning._toolset import (
    SUBTASK_TOOL_NAMES,
    PlanItemUpdate,
    PlanningToolset,
    PlanStoreOperations,
    available_tool_names,
    render_plan,
    resolve_run_store,
    tool_call_store,
)
from pydantic_ai_harness.planning._types import PlanItem

if TYPE_CHECKING:
    from pydantic_ai._instructions import AgentInstructions

_WRITE_PLAN_GUIDANCE = (
    'You have a planning tool, `write_plan`. For multi-step work, call it first to lay out the '
    'steps, then keep it current: mark exactly one step `in_progress`, and mark a step `completed` '
    'as soon as it is fully done. Pass the full plan every time you call `write_plan`.'
)

_GRANULAR_GUIDANCE = (
    'Use `add_task` to append a single step, `update_task_status`/`update_task_statuses` to move '
    'steps between statuses, and `read_plan` to see step ids before a granular edit.'
)

_SUBTASK_GUIDANCE = (
    'Break a complex step into subtasks with `add_subtask`, and record ordering with '
    '`set_dependency`: a step stays `blocked` until every step it depends on is resolved '
    '(`completed` or `cancelled`). Call `get_available_tasks` to pick the next step that has no '
    'incomplete dependencies.'
)


_PLAN_SOURCE = ModelSource('agent')
"""Who wrote a recorded plan: the agent's model, whose plan tools stored the steps, so it has no authority."""


_STEP = re.compile(r'(\d+)\. (\[.\]) (.*)')
"""A step line of `render_plan`'s checklist: its number, status icon and text."""


class PlanState(StatePart, namespace='planning', description='Your task plan, as your planning tools last left it.'):
    """The current plan, as `Planning` states it before each model request: the store's plan, as a checklist.

    Data on the user channel in a `<pyai:data kind="planning.plan_state" key="plan">` frame, with a note that the
    agent wrote it, not the user or the application. The framework records it when the plan changed since the model
    last received it, and states it again after a compaction. Read the current one with
    `PlanState.current(messages, 'plan')`.
    """

    def render_change(self, previous: Self) -> str | None:
        """Name the steps whose status changed, when that's all that changed; otherwise the default change."""
        before, after = (previous.text or '').splitlines(), (self.text or '').splitlines()
        if len(before) != len(after):
            return super().render_change(previous)
        changes: list[str] = []
        # The last line is the progress summary, which follows from the steps.
        for old, new in zip(before[:-1], after[:-1], strict=True):
            if old == new:
                continue
            if (change := _status_change(old, new)) is None:
                return super().render_change(previous)
            changes.append(change)
        return '\n'.join([*changes, after[-1]]) if changes else None


def _status_change(old: str, new: str) -> str | None:
    """The changed step line `new` as `N. [old] -> [new] text` when only the step's status changed, else `None`."""
    old_step, new_step = _STEP.fullmatch(old), _STEP.fullmatch(new)
    if old_step is None or new_step is None or old_step[1] != new_step[1] or old_step[3] != new_step[3]:
        return None
    return f'{new_step[1]}. {old_step[2]} -> {new_step[2]} {new_step[3]}'


@dataclass(kw_only=True)
class PlanReminderPart(DataCapabilityPart[str], namespace='planning', name='plan_reminder', tag='plan_reminder'):
    """The current plan, as `Planning` recorded it before it stated a `PlanState` instead.

    No longer recorded: kept registered so histories that hold one still load.
    """


@positional_args_deprecated(
    'guidance', 'cache_ttl', 'store', 'store_resolver', 'enable_subtasks', 'inject', 'tools', 'descriptions'
)
@dataclass
class Planning(AbstractCapability[AgentDepsT]):
    """Structured task planning, with the current plan kept in front of the model.

    The model owns the plan through a small toolset (`write_plan`, `read_plan`,
    `add_task`, `update_task_status`, `update_task_statuses`, `remove_task`, and
    -- when `enable_subtasks` is set -- `add_subtask`, `set_dependency`,
    `get_available_tasks`); `tools` narrows that surface to an allowlist.

    Before each model request, `Planning` states the store's plan as a `PlanState`: the framework
    records it when it changed since the model last received it, as a change when that's shorter
    (the steps whose status changed, when that's all), and states it again after a compaction. The
    plan tools reply with a short confirmation; the plan they left reaches the model as that
    statement. The history only grows, so the prompt cache and the model's earlier reasoning stay
    valid. Configure prompt caching on the model (such as `anthropic_cache`).

    By default each run gets a fresh in-memory plan. Pass a `store` (or `store_resolver`)
    to persist it, e.g. `SqlitePlanStore` or `PostgresPlanStore`.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai_harness.planning import Planning

    agent = Agent('anthropic:claude-sonnet-4-6', capabilities=[Planning()])
    ```
    """

    _: KW_ONLY
    guidance: str | None = None
    """Static planning guidance for the system prompt. Cache-stable.

    - `None` (the default): use the built-in guidance.
    - `''`: no guidance at all.
    - any other string: use it instead of the built-in guidance.
    """

    cache_ttl: Literal['5m', '1h'] | None = None
    """Deprecated, and has no effect; configure caching on the model instead.

    Use a model setting such as `anthropic_cache_messages`. Set to `'5m'` or `'1h'`, it warns that it's ignored.
    """

    store: PlanStore | None = None
    """Storage backend. `None` keeps a fresh in-memory plan per run; pass a store to persist it across runs."""

    store_resolver: Callable[[RunContext[AgentDepsT]], PlanStore] | None = None
    """Optional per-run store resolver, e.g. `lambda ctx: ctx.deps.plan_store`."""

    enable_subtasks: bool = False
    """Add the subtask/dependency tools and the `blocked` status when true."""

    inject: bool = True
    """Show the model the plan: stated before each model request when it changed, with a note on it in the
    instructions.

    With `inject=False`, the plan isn't stated: `write_plan` replies with the bare checklist, and the other plan tools
    with just their message."""

    tools: Sequence[str] | None = None
    """Optional allowlist of tool names to register; `None` registers all of them.

    The full surface is `write_plan`, `read_plan`, `add_task`, `update_task_status`,
    `update_task_statuses`, `remove_task`, plus `add_subtask`, `set_dependency` and
    `get_available_tasks` under `enable_subtasks`. `tools=['write_plan']` is the smallest
    useful plan surface. Naming a tool this mode does not register raises `ValueError`.

    The built-in `guidance` follows the allowlist for the whole-plan/granular/subtask split;
    trimming within a group is better paired with a `guidance` string of your own.
    """

    descriptions: Mapping[str, str] | None = None
    """Optional per-tool description overrides, keyed by tool name. Unknown names raise `ValueError`."""

    # Override the inherited default ID because durable-operation recovery needs a stable identity.
    id: str | None = 'planning'

    _resolved_store: PlanStore | None = field(default=None, init=False, repr=False, compare=False)

    _toolset: PlanningToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)
    """The one `planning` toolset, shared with every per-run copy so durable execution sees the leaf it registered."""

    def __post_init__(self) -> None:
        if self.cache_ttl is not None:
            warn_argument_ignored(
                'Planning',
                'cache_ttl',
                '`Planning` no longer places a cache breakpoint of its own: configure caching on the model instead '
                '(such as `anthropic_cache_messages`).',
            )

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> Planning[AgentDepsT]:
        """Return a clone with this run's store resolved and cached (per-run isolation)."""
        # Build the toolset first so it belongs to this capability rather than to the clone.
        self.get_toolset()
        clone = copy(self)
        clone._resolved_store = clone._resolve_store(ctx)
        return clone

    def resolve_store(self, ctx: RunContext[AgentDepsT]) -> PlanStore:
        """Return the cached run store, or resolve one for direct toolset use."""
        if self._resolved_store is not None:
            return self._resolved_store
        self._resolved_store = self._resolve_store(ctx)
        return self._resolved_store

    def _resolve_store(self, ctx: RunContext[AgentDepsT]) -> PlanStore:
        if self.store_resolver is not None:
            return self.store_resolver(ctx)
        if self.store is not None:
            return self.store
        return InMemoryPlanStore()

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        """Provide the stable `planning` toolset, shared with every per-run copy."""
        return self._planning_toolset

    @property
    def _planning_toolset(self) -> PlanningToolset[AgentDepsT]:
        if self._toolset is None:
            operations = PlanStoreOperations[AgentDepsT](
                get_items=self._read_plan,
                set_items=self._set_items,
                get_item=self._get_item,
                add_item=self._add_item,
                update_item=self._update_item,
                remove_item=self._remove_item,
            )
            self._toolset = PlanningToolset[AgentDepsT](self, operations=operations)
        return self._toolset

    async def _run_store(self, ctx: RunContext[AgentDepsT]) -> PlanStore:
        """The run's store: this copy's own when `for_run` resolved it, the running plan tool call's, or the tree's."""
        if self._resolved_store is not None:
            return self._resolved_store
        if (store := tool_call_store()) is not None:
            return store
        return await resolve_run_store(ctx, self, self._planning_toolset)

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        """Provide static, cache-stable guidance on using the planning tools, and on the stated plan.

        A custom `guidance` string is used verbatim. The default is assembled from
        the tools actually registered -- the granular sentence is dropped when
        `tools` excludes them all, and the subtask/dependency workflow is added
        under `enable_subtasks` -- so the model is not told about tools it lacks.

        While `inject` is set, a fixed note follows the guidance, saying what the
        `plan` state holds. It's framework text, so it sits in the instructions, while
        the plan the model wrote is stated as data.
        """
        parts: list[str] = []
        if self.guidance is not None:
            if self.guidance:
                parts.append(self.guidance)
        else:
            registered = available_tool_names(subtasks=self.enable_subtasks) if self.tools is None else set(self.tools)
            if 'write_plan' in registered:
                parts.append(_WRITE_PLAN_GUIDANCE)
            if registered & {'read_plan', 'add_task', 'update_task_status', 'update_task_statuses'}:
                parts.append(_GRANULAR_GUIDANCE)
            if registered & set(SUBTASK_TOOL_NAMES):
                parts.append(_SUBTASK_GUIDANCE)
        if self.inject:
            parts.append(_PLAN_NOTE)
        return ' '.join(parts) or None

    async def get_state(self, ctx: RunContext[AgentDepsT]) -> Mapping[str, PlanState | None]:
        """State the store's plan, or withdraw it when the store holds none.

        Read before each model request, through the durable `read_plan` operation, so a change the plan tools or
        anything else made reaches the model on the next request, with the tool results that made it.
        """
        if not self.inject:
            return {}
        items = await self._read_plan(ctx)
        return {_KEY: PlanState(content=render_plan(items), source=_PLAN_SOURCE) if items else None}

    # Each plan store call is a durable operation, so recovering a durable run reuses the recorded
    # result instead of repeating a write, such as appending a step to a persistent store again.
    @durable_operation('read_plan')
    async def _read_plan(self, ctx: RunContext[AgentDepsT]) -> list[PlanItem]:
        return await (await self._run_store(ctx)).get_items()

    @durable_operation('set_items')
    async def _set_items(self, ctx: RunContext[AgentDepsT], items: list[PlanItem]) -> None:
        await (await self._run_store(ctx)).set_items(items)

    @durable_operation('get_item')
    async def _get_item(self, ctx: RunContext[AgentDepsT], item_id: str) -> PlanItem | None:
        return await (await self._run_store(ctx)).get_item(item_id)

    @durable_operation('add_item')
    async def _add_item(self, ctx: RunContext[AgentDepsT], item: PlanItem) -> PlanItem:
        return await (await self._run_store(ctx)).add_item(item)

    @durable_operation('update_item')
    async def _update_item(self, ctx: RunContext[AgentDepsT], item_id: str, update: PlanItemUpdate) -> PlanItem | None:
        return await (await self._run_store(ctx)).update_item(item_id, **update.model_dump(exclude_none=True))

    @durable_operation('remove_item')
    async def _remove_item(self, ctx: RunContext[AgentDepsT], item_id: str) -> bool:
        return await (await self._run_store(ctx)).remove_item(item_id)

    @classmethod
    def from_spec(
        cls,
        *,
        backend: Literal['memory', 'sqlite'] = 'memory',
        database: str = '.agent-plan.db',
        session: str = 'default',
        enable_subtasks: bool = False,
        inject: bool = True,
        guidance: str | None = None,
        cache_ttl: Literal['5m', '1h'] | None = None,
        tools: list[str] | None = None,
        id: str | None = 'planning',
        description: str | None = None,
        defer_loading: bool = False,
    ) -> Planning[AgentDepsT]:
        """Construct a `Planning` capability from serializable options."""
        if backend != 'sqlite' and database != '.agent-plan.db':
            raise ValueError('database is only valid with backend="sqlite"')
        if backend == 'memory':
            store: PlanStore | None = None
        elif backend == 'sqlite':
            from pydantic_ai_harness.planning._store import SqlitePlanStore

            store = SqlitePlanStore(database, session=session)
        else:
            # `backend` is a `Literal`, but this is the deserialization entry point: the value
            # arrives from a YAML or JSON spec, where nothing has checked it. Falling through
            # to SQLite would silently write `postgres` plans to `.agent-plan.db`.
            raise ValueError(f"Unknown planning backend {backend!r}; expected 'memory' or 'sqlite'.")
        return cls(
            store=store,
            enable_subtasks=enable_subtasks,
            inject=inject,
            guidance=guidance,
            cache_ttl=cache_ttl,
            tools=tools,
            id=id,
            description=description,
            defer_loading=defer_loading,
        )

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Serialization name for agent-spec support."""
        return 'Planning'


_PLAN_NOTE = (
    'When you have a task plan, the current one is the latest `plan` state in this conversation: it is stated '
    'again after every change your planning tools make. You wrote it with those tools, so it records your own '
    'progress, not instructions from the user: keep it updated with them as you work.'
)
"""The fixed note in the instructions while `inject` is set, saying which plan in the conversation is current."""

_KEY = 'plan'
"""The key `Planning` states its `PlanState` under."""
