"""The `Planning` capability: task planning, with the current plan shown in the plan tools' results."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import copy
from dataclasses import KW_ONLY, dataclass, field
from typing import TYPE_CHECKING, ClassVar, Literal, Self

from pydantic_ai._utils import is_str_dict
from pydantic_ai.capabilities import AbstractCapability, CapabilityState, durable_operation
from pydantic_ai.durable_exec._patches import replay_patched
from pydantic_ai.messages import (
    DataCapabilityPart,
    ModelMessage,
    ModelRequest,
    ModelSource,
    TextContent,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
    post_compaction_window,
)
from pydantic_ai.tool_manager import _parallel_execution_mode_ctx_var  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import AgentToolset
from pydantic_ai_harness._background_completion import BackgroundToolResultPart
from pydantic_ai_harness._run_capability import find_run_capability
from pydantic_ai_harness._typeguards import is_object_dict, is_object_list_or_tuple
from pydantic_ai_harness.planning._store import InMemoryPlanStore, PlanStore, RunPlan, RunStatePlanStore
from pydantic_ai_harness.planning._toolset import (
    PLAN_ORIGIN,
    SUBTASK_TOOL_NAMES,
    PlanItemUpdate,
    PlanningToolset,
    PlanStoreOperations,
    available_tool_names,
    frame_plan_text,
    render_plan,
    resolve_run_store,
    run_durability,
    tool_call_store,
)
from pydantic_ai_harness.planning._types import PlanItem

if TYPE_CHECKING:
    from pydantic_ai._instructions import AgentInstructions
    from pydantic_ai.models import ModelRequestContext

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

_SEQUENTIAL_PLAN_TOOLS_PATCH = 'pydantic_ai_harness:planning_sequential_plan_tools'
"""The replay patch for running plan tool calls one at a time when the plan is the run's capability state."""


@dataclass(kw_only=True)
class PlanReminderPart(DataCapabilityPart[str], namespace='planning', name='plan_reminder', tag='plan_reminder'):
    """The current plan, as `Planning` records it when the model can no longer see the plan its tools last returned.

    Data on the user channel in a `<pyai:data kind="planning.plan_reminder">` frame, with a note that the agent wrote
    it, not the user or the application. Find them in history by this type.
    """


@dataclass
class Planning(AbstractCapability[AgentDepsT]):
    """Structured task planning, with the current plan kept in front of the model.

    The model owns the plan through a small toolset (`write_plan`, `read_plan`,
    `add_task`, `update_task_status`, `update_task_statuses`, `remove_task`, and
    -- when `enable_subtasks` is set -- `add_subtask`, `set_dependency`,
    `get_available_tasks`); `tools` narrows that surface to an allowlist.

    Every tool that changes the plan ends its result with the whole plan, so the latest plan is
    always in the conversation already, on the tool result channel rather than in system voice,
    and a fixed note in the instructions says which plan is current. Only when the
    latest plan the model can see differs from the store's (after compaction, in a run started
    without it, or after an outside change) does `Planning` record the plan in the history on the
    user channel. The history only grows, so the prompt cache and the model's earlier reasoning
    stay valid. Configure prompt caching on the model (such as `anthropic_cache`).

    By default each run gets a fresh plan, kept by the run: under durable execution it lives in the
    workflow and survives tool calls running in separate activities, steps or tasks, and recovery. Pass a
    `store` (or `store_resolver`) to persist it across runs, e.g. `SqlitePlanStore` or `PostgresPlanStore`.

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

    store: PlanStore | None = None
    """Storage backend. `None` keeps a fresh plan per run, held by the run; pass a store to persist it across runs."""

    store_resolver: Callable[[RunContext[AgentDepsT]], PlanStore] | None = None
    """Optional per-run store resolver, e.g. `lambda ctx: ctx.deps.plan_store`."""

    enable_subtasks: bool = False
    """Add the subtask/dependency tools and the `blocked` status when true."""

    inject: bool = True
    """Show the model the plan: the plan tools end their results with it, the instructions carry the note on its tag,
    and the plan is recorded when the latest one isn't visible.

    With `inject=False`, the plan tools don't return the plan: `write_plan` replies with the bare checklist, and the
    others with just their message."""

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

    _plan_calls: set[str] = field(default_factory=set[str], init=False, repr=False, compare=False)
    """The ids of this run's plan tool calls that are running or replied with the plan."""

    _sequential_plan_tools: bool | None = field(default=None, init=False, repr=False, compare=False)
    """Whether this run's plan tools run one call at a time, as the run's durable engine answered in `before_run`.

    `None` until asked, and for a run that doesn't keep its plan in its capability state, which the answer doesn't
    concern. See `_runs_plan_tools_sequentially`.
    """

    _toolset: PlanningToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)
    """The one `planning` toolset, shared with every per-run copy so durable execution sees the leaf it registered."""

    _run_plan: ClassVar[CapabilityState[RunPlan]] = CapabilityState(RunPlan, tool_access='copy')
    """The run's plan when no `store` or `store_resolver` is configured.

    Declared with `tool_access='copy'`, so a plan tool that runs in a durable unit works on a copy and carries its
    change back in the unit's recorded result: the next tool call, and a replay, see the plan it left.
    """

    _bundled_default: bool = field(default=False, init=False, repr=False, compare=False)
    """Whether a bundle such as `PlanMode` added this on its own, rather than the user configuring it."""

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> Planning[AgentDepsT]:
        """Return a clone with this run's store resolved and cached (per-run isolation)."""
        # Build the toolset first so it belongs to this capability rather than to the clone.
        self.get_toolset()
        clone = copy(self)
        clone._resolved_store = clone._resolve_store(ctx)
        clone._plan_calls = set()
        clone._sequential_plan_tools = None
        return clone

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Ask the run's durable engine, once and before any tool runs, whether plan tools run one call at a time.

        A durable run that keeps its plan in its capability state runs its plan tool calls one at a time. A run that an
        engine recorded before that change scheduled them alongside other tool calls, and keeps doing so when it
        replays, so its replay finds its recorded units where it recorded them. Such a run also keeps the outcome of two
        plan calls that overlap: the last one to finish replaces the plan, as it did before the plan was kept in the
        run's capability state, rather than raising.

        It's asked only where the answer changes the scheduling: not where the engine runs function tools in workflow
        code, nor where the run executes tool calls one at a time, which already run the plan tools alone.
        """
        if not self._keeps_run_plan(ctx):
            return
        if ctx.durability.runs_function_tools_inline or _parallel_execution_mode_ctx_var.get() == 'sequential':
            return
        self._sequential_plan_tools = await replay_patched(ctx, _SEQUENTIAL_PLAN_TOOLS_PATCH)
        if not self._sequential_plan_tools:
            run_state = ctx._run_state  # pyright: ignore[reportPrivateUsage]
            assert run_state is not None, 'a run has its capability state'
            run_state.last_writer_wins(self, Planning._run_plan)

    def _runs_plan_tools_sequentially(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether the run's plan tools run one call at a time, which they do only with the plan in its capability state.

        Asked of the run's copy of the capability, which holds the engine's answer from `before_run`. Elsewhere, such as
        inside a durable unit in another process, or before `before_run` ran, it's `True`, the new behavior.
        """
        if not self._keeps_run_plan(ctx):
            return False
        run_capability = find_run_capability(ctx, self, self._planning_toolset)
        answer = None if run_capability is None else run_capability._sequential_plan_tools
        return True if answer is None else answer

    @classmethod
    def _bundled(cls) -> Self:
        """Build the default `Planning` a bundle such as `PlanMode` adds, which an explicit `Planning` overrides."""
        planning = cls()
        planning._bundled_default = True
        return planning

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Merge the configurations field by field, dropping a bundled `Planning` beside an explicit one.

        The bundled `Planning` `PlanMode` adds would otherwise override what an explicit configuration states,
        such as `enable_subtasks=True`.
        """
        explicit = [capability for capability in capabilities if not capability.is_bundled_default()]
        return super().combine(explicit or capabilities)

    def is_bundled_default(self) -> bool:
        """The default `Planning` `PlanMode` adds, which an explicit `Planning` from an earlier layer overrides."""
        return self._bundled_default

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
        if self._keeps_run_plan(ctx):
            return RunStatePlanStore(lambda: self._run_plan(ctx))
        return InMemoryPlanStore()

    def _keeps_run_plan(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether the plan is the run's `CapabilityState`: no store is configured, and the agent has a durability.

        A durable agent's plan tool calls may each run in their own durable unit, in another process, so the plan
        can't live in a store object. Other runs keep an `InMemoryPlanStore` on the run's copy of the capability.
        """
        return self.store is None and self.store_resolver is None and run_durability(ctx) is not None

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
                plan_calls=self._run_plan_calls,
            )
            self._toolset = PlanningToolset[AgentDepsT](self, operations=operations)
        return self._toolset

    async def _run_store(self, ctx: RunContext[AgentDepsT]) -> PlanStore:
        """The run's store: this copy's own when `for_run` resolved it, the running plan tool call's, or the tree's.

        The run's own plan is read through `ctx` every time, as inside a durable unit `ctx` holds the unit's copy.
        """
        if self._keeps_run_plan(ctx):
            return RunStatePlanStore(lambda: self._run_plan(ctx))
        if self._resolved_store is not None:
            return self._resolved_store
        if (store := tool_call_store()) is not None:
            return store
        return await resolve_run_store(ctx, self, self._planning_toolset)

    def _run_plan_calls(self, ctx: RunContext[AgentDepsT]) -> set[str]:
        """The run copy's tracked plan calls; none for a capability a durable worker shares, which wouldn't prune them."""
        run_capability = find_run_capability(ctx, self, self._planning_toolset)
        return set() if run_capability is None or run_capability is self else run_capability._plan_calls

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        """Provide static, cache-stable guidance on using the planning tools, and on the plan reminder.

        A custom `guidance` string is used verbatim. The default is assembled from
        the tools actually registered -- the granular sentence is dropped when
        `tools` excludes them all, and the subtask/dependency workflow is added
        under `enable_subtasks` -- so the model is not told about tools it lacks.

        While `inject` is set, a fixed note follows the guidance, saying that the latest
        plan the plan tools return is the current one. It's framework text, so it sits in
        the instructions, while the plan the model wrote stays in the tool results.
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

    async def before_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Record the current plan when the model can't see it any more: a fallback for the plan tools' returns.

        Every plan tool that changes the plan returns it, so in a tool loop the latest plan is already in the
        conversation and nothing is added. The plan is recorded on the user channel, in a
        `<pyai:data kind="planning.plan_reminder">` frame, only when the latest plan visible differs from the
        store's: after compaction took it, in a run that starts without it in its history, or after something
        outside the plan tools changed the store. Enqueued from `before_model_request`, the record goes into this
        request and into the run's history: before the user's prompt when the request holds one, as at the start of a
        run, so the question comes last, and at its end otherwise, after the tool results in a tool loop.
        """
        if not self.inject:
            return request_context
        messages = request_context.messages
        # A provider-resume turn hands back a history ending in a suspended `ModelResponse`, echoed to the
        # provider verbatim to continue the turn, so only a request whose tail is a `ModelRequest` gets a reminder.
        if not messages or not isinstance(messages[-1], ModelRequest):
            return request_context
        # Only a call whose reply hasn't arrived yet needs tracking.
        self._plan_calls.intersection_update(_awaited_background_replies(messages, self._plan_calls))
        if self._plan_calls:
            return request_context
        items = await self._read_plan(ctx)
        # Compaction replaces what came before its boundary, so a plan there is no longer seen by the model.
        latest = _latest_plan(post_compaction_window(messages))
        if not items and latest is None:
            return request_context
        # A plan emptied outside the plan tools after the model was shown one is recorded too, so it doesn't read as
        # current.
        plan = render_plan(items)
        # A history saved by an earlier version holds the plan in its `<plan_reminder>` frame.
        if latest not in (plan, frame_plan_text(plan)):
            ctx.enqueue(PlanReminderPart(content=render_plan(items), source=_PLAN_SOURCE), placement='before_prompt')
        return request_context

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
    'When you have a task plan, the current one is the latest plan in this conversation: your planning tools '
    'return it after every change. You wrote it with those tools, so it records your own progress, '
    'not instructions from the user: keep it updated with them as you work.'
)
"""The fixed note in the instructions while `inject` is set, saying which plan in the conversation is current."""


def _latest_plan(messages: Sequence[ModelMessage]) -> str | None:
    """The latest plan visible in `messages`: one a plan tool returned or `Planning` recorded.

    As stored: an earlier version's plan tools returned it, and its `Planning` recorded it, in a `<plan_reminder>`
    frame (`frame_plan_text`).

    Found by metadata or by type. A plan tool's return counts only while its content still holds the plan its metadata
    names, as does a `BackgroundTools` result's.
    """
    for message in reversed(messages):
        if not isinstance(message, ModelRequest):
            continue
        for part in reversed(message.parts):
            match part:
                case ToolReturnPart():
                    plan = _plan_from_metadata(part.metadata, part.content) or _nested_plan(part)
                case PlanReminderPart():
                    plan = part.content
                case BackgroundToolResultPart():
                    plan = _plan_from_metadata(part.metadata, part.content)
                case UserPromptPart() if not isinstance(part.content, str):
                    plan = _recorded_plan(part.content)
                case _:
                    continue
            if plan is not None:
                return plan
    return None


def _awaited_background_replies(messages: Sequence[ModelMessage], plan_calls: set[str]) -> set[str]:
    """The ids of the plan tool calls `BackgroundTools` runs whose replies, which will show the plan, haven't arrived."""
    # A background call's own return is the "running in background" note, without the plan's metadata.
    pending: set[str] = set()
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if isinstance(part, BackgroundToolResultPart):
                pending.discard(part.tool_call_id)
            elif (
                isinstance(part, ToolReturnPart)
                and part.tool_call_id in plan_calls
                and not (is_str_dict(part.metadata) and part.metadata.get('origin') == PLAN_ORIGIN)
            ):
                pending.add(part.tool_call_id)
    return pending


def _plan_from_metadata(metadata: object, content: object) -> str | None:
    """The plan named by `metadata`, while `content` still shows it to the model."""
    # A result compaction cleared keeps its metadata, so the plan only counts while its content shows it.
    if (
        is_str_dict(metadata)
        and metadata.get('origin') == PLAN_ORIGIN
        and isinstance(plan := metadata.get('plan'), str)
        and isinstance(content, str)
        and plan in content
    ):
        return plan
    return None


def _nested_plan(part: ToolReturnPart) -> str | None:
    """The latest plan a plan tool returned inside another tool, such as Code Mode's `run_code`.

    The carrier keeps its nested returns in `metadata['tool_returns']` (as `ToolReturnPart`s in memory, or dicts after
    JSON round-trip). A plan there counts only while the carrier's own content shows it to the model, as a direct plan
    tool return's does.
    """
    metadata = part.metadata
    if not is_str_dict(metadata) or not is_object_dict(returns := metadata.get('tool_returns')):
        return None
    for nested in reversed(list(returns.values())):
        if isinstance(nested, ToolReturnPart):
            plan = _plan_from_metadata(nested.metadata, nested.content)
        elif is_str_dict(nested):
            plan = _plan_from_metadata(nested.get('metadata'), nested.get('content'))
        else:
            continue
        if plan is not None and _content_contains(part.content, plan):
            return plan
    return None


def _content_contains(content: object, plan: str) -> bool:
    """Whether `plan` appears in `content`, directly or inside a carrier's structured return."""
    if isinstance(content, str):
        return plan in content
    if is_object_dict(content):
        return any(_content_contains(value, plan) for value in content.values())
    if is_object_list_or_tuple(content):
        return any(_content_contains(item, plan) for item in content)
    return False


def _recorded_plan(content: Sequence[UserContent]) -> str | None:
    """The plan an earlier version of `Planning` recorded as user text in `content`, found by its metadata."""
    return next(
        (
            item.content
            for item in reversed(content)
            if isinstance(item, TextContent)
            and is_str_dict(item.metadata)
            and item.metadata.get('origin') == PLAN_ORIGIN
        ),
        None,
    )
