"""Plan mode: explore and plan with read-only tools until the user approves implementing the plan."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ValidationError
from typing_extensions import deprecated

from pydantic_ai._utils import is_str_dict
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, CombinedCapability, WrapperCapability
from pydantic_ai.exceptions import ApprovalRequired, SkipToolExecution, UserError
from pydantic_ai.messages import (
    _PYDANTIC_AI_METADATA_KEY,  # pyright: ignore[reportPrivateUsage]
    CompactionSurvival,
    InstructionCapabilityPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    OperatorSource,
    ToolCallPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import (
    AgentDepsT,
    DeferredToolApprovalResult,
    DeferredToolRequests,
    DeferredToolResults,
    RunContext,
    ToolApproved,
    ToolDefinition,
    ToolDenied,
)
from pydantic_ai.toolsets import AgentToolset, FunctionToolset
from pydantic_ai_harness._capability_tree import capabilities_of_type
from pydantic_ai_harness._dynamic_workflow_markers import RUN_WORKFLOW_METADATA_KEY
from pydantic_ai_harness._ipython_code_mode_kinds import IPYTHON_RUN_CODE_KIND
from pydantic_ai_harness._plan_mode_kinds import (
    EXIT_PLAN_MODE_KIND,
    EXIT_PLAN_MODE_TOOL_NAME,
    ExitPlanModeArgs,
    ExitPlanModeCallPart,
)
from pydantic_ai_harness._plan_mode_markers import DENIED_IN_PLAN_MODE_METADATA_KEY
from pydantic_ai_harness._shell_command import shell_command
from pydantic_ai_harness._tool_names import tool_name_exposes
from pydantic_ai_harness._warn import HarnessDeprecationWarning
from pydantic_ai_harness.capability_creation._toolset import AUTHORING_TOOL_METADATA_KEY, WRITING_AUTHORING_TOOL_NAMES
from pydantic_ai_harness.file_system._tool_kinds import WRITE_TOOL_KINDS
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_harness.planning import Planning
from pydantic_ai_harness.sub_agents import SELF_AGENT_NAME, DelegationTasks, SubAgents
from pydantic_ai_harness.sub_agents._toolset import ANSWER_TASK_TOOL_NAME, MESSAGE_TASK_TOOL_NAME

DEFAULT_PLAN_MODE_INSTRUCTIONS = (
    'Plan mode is active. Explore the codebase with read-only tools, clarify requirements when a choice '
    'materially affects the design, and write a concrete implementation plan using your planning tools '
    '(or present the plan clearly if no planning tools are attached). Do not modify files, run shell commands, '
    'or delegate to writable sub-agents while in plan mode. When the plan is ready, call `exit_plan_mode` '
    'with a concise summary to ask the user to approve it before implementing.'
)
"""Default instructions stated while plan mode is active."""

_PlanAction = Literal['write', 'command', 'delegate', 'exit']
_APPROVED_KEY = 'plan_mode_approved'


class _PlanAsked(BaseModel):
    summary: str


class _PlanAskedMetadata(BaseModel):
    """What `PlanMode` attaches to a held `exit_plan_mode` call, read back by `plan_approval_requests`."""

    plan_mode: _PlanAsked


class _PlanApproved(BaseModel):
    """What earlier versions recorded under `ModelRequest.metadata['__pydantic_ai__']['plan_mode_approved']`.

    Only read, so a conversation approved before plan mode was switched off by unloading `PlanModeGuard` stays approved.
    """

    run_id: str | None


@dataclass(kw_only=True)
class _PlanApprovedForRunPart(
    InstructionCapabilityPart,
    namespace='plan_mode',
    name='plan_approved_for_run',
    compaction_survival=CompactionSurvival(keep_latest_by=('plan_mode_id',), lifetime='run'),
):
    """What `PlanMode` records when a plan is approved while its `active` function still returns `True`.

    It keeps plan mode off for the rest of the run that recorded it: a compaction in that run adds it again, and a
    later run doesn't read it. An approval after which `active` returns `False` records none, so plan mode loads again
    when `active` next returns `True`, in the same run too.
    """

    plan_mode_id: str
    """The id the approved `PlanModeGuard` is registered under. Never sent to the model."""

    run_id: str | None
    """The run the plan was approved in, which a compaction doesn't change wherever it adds the part again. Never sent
    to the model."""


@dataclass(frozen=True, kw_only=True)
class PlanApprovalRequest:
    """An `exit_plan_mode` call held until a person approves or asks to revise the plan."""

    call: ToolCallPart
    """The held `exit_plan_mode` call."""

    summary: str
    """The plan summary the model passed to `exit_plan_mode`, empty when omitted."""


@dataclass(frozen=True, kw_only=True)
class PlanApprovalDecision:
    """The answer to one `PlanApprovalRequest`."""

    approved: bool
    """Leave plan mode and let the run proceed with normal permissions, or stay in plan mode to revise."""

    feedback: str | None = None
    """When not approved, optional feedback sent to the model so it can revise the plan."""


PlanApprover = Callable[[PlanApprovalRequest], Awaitable[PlanApprovalDecision]]
"""Asks a person to approve or revise a proposed plan."""


@dataclass
class PlanModeGuard(AbstractCapability[AgentDepsT]):
    """Filter write, shell, IPython, and non-read-only delegation tools, state plan-mode guidance, and expose `exit_plan_mode`.

    Plan mode is on while this capability is loaded. It's an [on-demand capability only application code
    loads](https://pydantic.dev/docs/ai/capabilities/on-demand/#host-only): `defer_loading` is `True` and
    `model_loadable` is `False`, so the model can't switch plan mode on or off itself. `PlanMode` loads it as a run
    starts, following `active`, and it unloads itself when the user approves `exit_plan_mode`. Your code switches plan
    mode on or off with [`AgentRun.load_capability`][pydantic_ai.run.AgentRun.load_capability] and
    [`AgentRun.unload_capability`][pydantic_ai.run.AgentRun.unload_capability], or `ctx.load_capability()` and
    `ctx.unload_capability()` from a hook. On its own, without `PlanMode`, nothing loads it until your code does: pass
    `active=False` to say so, as a guard on its own with `active` set emits a `HarnessDeprecationWarning`.
    """

    telemetry_namespace = 'plan_mode'

    active: bool | Callable[[RunContext[AgentDepsT]], bool] = True
    """Whether `PlanMode` starts plan mode in a new conversation, or a function plan mode follows.

    With `True`, `PlanMode` loads this capability as a run starts, unless the conversation's history records it
    unloaded since, as after an approved plan. A function is read as each run starts and before each model request:
    plan mode is loaded while it returns `True` and unloaded while it returns `False`. It's also read before each tool
    call while plan mode isn't loaded, so a call made before plan mode loads, such as one of the response the function
    started returning `True` during, is denied as plan mode would deny it.

    An approval switches plan mode off. If the function still returns `True` once `on_approve` has run, plan mode stays
    off for the rest of that run, compaction included; if `on_approve` made it return `False`, plan mode loads again
    when it next returns `True`, in the same run too.
    """

    _: KW_ONLY

    instructions: str = DEFAULT_PLAN_MODE_INSTRUCTIONS
    """Instructions stated while plan mode is on: stated when it's loaded and withdrawn when it's unloaded."""

    on_approve: Callable[[RunContext[AgentDepsT]], None | Awaitable[None]] | None = None
    """Optional sync or async callback run when `exit_plan_mode` is approved."""

    # Narrower than `AbstractCapability.id`: the guard is deferred, so it can't go without one.
    id: str = 'plan_mode'  # pyright: ignore[reportIncompatibleVariableOverride]
    """Stable capability ID, which history records the loads and unloads of plan mode under. Can't be `None`."""

    defer_loading: bool = field(default=True, init=False)
    model_loadable: bool = field(default=False, init=False)
    _toolset: FunctionToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)
    _started: bool = field(default=False, init=False, repr=False, compare=False)
    """Whether a `_PlanModeStart` loads this guard as a run starts, as in `PlanMode`."""

    def __post_init__(self) -> None:
        # Untyped code and specs can still pass `id=None`, which core would refuse with a message about
        # `defer_loading`, an argument the user never passed.
        if not isinstance(self.id, str):
            raise UserError(
                'Plan mode needs an `id` to record its loads and unloads in message history under: '
                "pass a string `id`, or leave it at its default `'plan_mode'`, instead of `id=None`."
            )

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None

    def get_ordering(self) -> CapabilityOrdering:
        """Run outside `Permissions` so plan-mode denials happen before permission prompts."""
        return CapabilityOrdering(wraps=[Permissions])

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        """Warn when `active` asks for plan mode but nothing loads this guard, as it's bound without `PlanMode`."""
        if self.active and not self._started:
            # TODO(harness 2.0): raise a UserError instead of warning
            warnings.warn(
                '`PlanModeGuard` on its own does nothing until application code loads it with '
                '`AgentRun.load_capability` (or `ctx.load_capability()` from a hook), so its `active` is never read. '
                'Use `PlanMode` to start plan mode as `active` says, or pass `PlanModeGuard(active=False)` if your '
                'code loads it. This will raise an error in the next major version of Pydantic AI Harness.',
                category=HarnessDeprecationWarning,
                # `for_run` is called from the run's setup, so no caller frame is the user's binding.
                stacklevel=1,
            )
        return self

    @deprecated(
        '`PlanModeGuard.is_active(ctx)` is deprecated; plan mode is on while the guard is loaded, so check '
        "`'plan_mode' in ctx.active_capability_ids` (with the guard's `id`) instead.",
        category=HarnessDeprecationWarning,
    )
    def is_active(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Deprecated: whether plan mode is on for `ctx`, which is whether this capability is active in it."""
        return plan_mode_loaded(self, ctx)

    def requires_read_only_mounts(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Downgrade writable `CodeMode` mounts while plan mode is on."""
        return plan_mode_loaded(self, ctx)

    def _is_exit_plan_mode(self, tool_def: ToolDefinition) -> bool:
        return tool_def.tool_kind == EXIT_PLAN_MODE_KIND.id or tool_def.capability_id == self.id

    def get_instructions(self) -> str:
        """State `instructions` while plan mode is on."""
        return self.instructions

    def get_toolset(self) -> AgentToolset[AgentDepsT]:
        """Provide the `exit_plan_mode` tool on a stable toolset matching `self.id`."""
        if self._toolset is None:
            toolset = FunctionToolset[AgentDepsT](id=self.id)
            toolset.add_function(
                self._exit_plan_mode,
                name=EXIT_PLAN_MODE_TOOL_NAME,
                tool_kind=EXIT_PLAN_MODE_KIND,
                sequential=True,
            )
            self._toolset = toolset
        return self._toolset

    async def _exit_plan_mode(self, ctx: RunContext[AgentDepsT], summary: str = '') -> str:
        """Request user approval to leave plan mode and begin implementing the plan.

        Args:
            ctx: The run context.
            summary: Concise summary of the proposed plan for the user to review.
        """
        del ctx, summary
        # Only reached once approved: `after_tool_validate` holds the call until then.
        return 'Plan approved. Plan mode is now off and normal permissions apply. Proceed with implementing the plan.'

    async def after_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        """Hold `exit_plan_mode` for user approval before any execute hooks run."""
        del call
        if self._is_exit_plan_mode(tool_def) and not ctx.tool_call_approved:
            raise _plan_approval_required(args)
        return args

    async def _approve_exit(self, ctx: RunContext[AgentDepsT]) -> None:
        _trace(ctx, decision='approve', action='exit')
        if self.on_approve is not None:
            result = self.on_approve(ctx)
            if inspect.isawaitable(result):
                await result
        capability_id = _registered_id(self, ctx)
        if callable(self.active) and self.active(ctx):
            # `PlanMode` would load plan mode again before the next request, so the approval keeps it off for the rest
            # of the run, recorded in history so a compaction in the run keeps it.
            ctx.enqueue(
                _PlanApprovedForRunPart(
                    content='The user approved the plan, so plan mode stays off for the rest of this run.',
                    source=OperatorSource(),
                    plan_mode_id=capability_id,
                    run_id=ctx.run_id,
                )
            )
        # From a tool hook, which runs outside durable units, so the unload is recorded on the next request, or at the
        # end of the history if the run ends first. The calls of this response that run after this one still run under
        # plan mode: the model made them before it knew the plan was approved.
        ctx.unload_capability(capability_id)

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        """Deny writes, commands, IPython cells, and writable delegations; leave plan mode on approval."""
        del call
        if self._is_exit_plan_mode(tool_def):
            # Only reached once approved: `after_tool_validate` holds the call until then, and a call the guard was
            # loaded too late to validate isn't run, as the run refuses the calls a load reaches before they start.
            await self._approve_exit(ctx)
            return args
        _deny_as_plan_mode(ctx, tool_def, args)
        return args


@dataclass
class _PlanModeStart(AbstractCapability[AgentDepsT]):
    """Load `guard` as a run starts, following its `active`, and keep it in step with an `active` function.

    `PlanModeGuard` is deferred, so its own hooks don't run until it's loaded: this always-on part of `PlanMode` loads
    it, and denies what it would for a call made while an `active` function wants it but it isn't loaded yet.
    Everything it decides is read from the run: which capabilities are active, which the application unloaded, and
    the approvals in history. It follows the guard the run registers under `guard`'s id, which is another one when a
    run-level `PlanMode` replaces an agent-level one's guard: this starter, having no `id`, isn't replaced with it.
    """

    guard: PlanModeGuard[AgentDepsT]

    telemetry_namespace = 'plan_mode'

    def __post_init__(self) -> None:
        self.guard._started = True  # pyright: ignore[reportPrivateUsage]

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None

    def get_ordering(self) -> CapabilityOrdering:
        """Run outside `Permissions`, as the guard does, so its denials happen before permission prompts."""
        return CapabilityOrdering(wraps=[Permissions])

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        """Load plan mode for a new conversation, or as `active` says."""
        guard = _run_guard(self.guard, ctx)
        if guard is None:
            return
        active = guard.active
        if callable(active):
            self._follow(ctx, guard, active(ctx), ctx.messages)
        elif not plan_mode_loaded(guard, ctx) and _stays_on(guard, ctx):
            ctx.load_capability(guard)

    async def before_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Follow an `active` function before each model request, or load plan mode again if it's on but not loaded.

        A history processor that drops the request holding the load leaves plan mode on but its guard unloaded, so
        it's loaded again. The guard counts as loaded until the step that dropped its load ends, so this reloads it
        on the next request, and `before_tool_execute` denies the calls in between.
        """
        guard = _run_guard(self.guard, ctx)
        if guard is None:
            return request_context
        active = guard.active
        if callable(active):
            self._follow(ctx, guard, active(ctx), request_context.messages)
        elif not plan_mode_loaded(guard, ctx) and _stays_on(guard, ctx):
            ctx.load_capability(guard)
        return request_context

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        """Deny what plan mode would for a call made while plan mode is on but `guard` isn't loaded yet.

        `guard` loads before the next model request, so the calls of the response an `active` function started
        returning `True` during, or of one whose history a processor dropped the load from, would otherwise run
        unguarded. `exit_plan_mode` is `guard`'s own tool, which can't be called while it isn't loaded.
        """
        del call
        guard = _run_guard(self.guard, ctx)
        if guard is None or plan_mode_loaded(guard, ctx):
            return args
        active = guard.active
        if (active(ctx) and not _approval_latched(guard, ctx)) if callable(active) else _stays_on(guard, ctx):
            _deny_as_plan_mode(ctx, tool_def, args)
        return args

    def _follow(
        self,
        ctx: RunContext[AgentDepsT],
        guard: PlanModeGuard[AgentDepsT],
        wanted: bool,
        messages: Sequence[ModelMessage],
    ) -> None:
        """Load or unload `guard` as `wanted` says, with `messages` the history the next model request is made from."""
        loaded = plan_mode_loaded(guard, ctx)
        if wanted and not loaded and not _approval_latched(guard, ctx):
            ctx.load_capability(guard)
        elif not wanted and loaded and not _continues_suspended(messages):
            # An unload can't reach the calls of a suspended response being continued, so it waits for the next request.
            ctx.unload_capability(guard)


@dataclass(init=False)
class PlanMode(CombinedCapability[AgentDepsT]):
    """Planning mode that bundles `Planning`, filters mutating built-in tools while active, and exits in-run on approval.

    While active, `PlanMode` denies `FileSystem` writes (`write_file`, `edit_file`, `create_directory`) and the ACP editor's `write_file`,
    shell commands (tools with `code_arg_language='shell'` and `code_arg_name`), `IPythonCodeMode` cells,
    `DynamicWorkflow` workflows, `CapabilityCreation`'s `author_capability` and `disable_authored_capability`,
    `LocalStack`'s `aws_cli` commands,
    and `SubAgents` delegations (plus `message_task`/`answer_task` calls) whose target delegate is not marked
    `read_only=True`. `CodeMode` `'read-write'` mounts are downgraded to `'read-only'` while active. Other
    custom tools, MCP tools, and custom `CodeMode` `os_access` or `external_modules` handlers are not
    classified automatically. Read-only tools, planning tools, and read-only delegates remain available.

    When the model finishes exploring and planning, it calls `exit_plan_mode`, which raises
    [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] so a
    [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] handler built with
    `plan_approval_ask(approver)` (or a caller resuming with `DeferredToolResults`) can approve it in-run.
    On approval, the same run continues under normal permissions from its next model request.

    Plan mode is on while its `PlanModeGuard` is loaded. `PlanMode` loads the guard as a run starts and unloads it on
    approval, recording both in message history, so plan mode stays off for the rest of the conversation, compaction
    included. `Planning` stays on throughout. Your code switches plan mode back on, or off, with
    [`AgentRun.load_capability`][pydantic_ai.run.AgentRun.load_capability] and
    [`AgentRun.unload_capability`][pydantic_ai.run.AgentRun.unload_capability], passing the guard's `id`.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import HandleDeferredToolCalls, LocalWorkspace
    from pydantic_ai_harness import FileSystem, PlanMode, Shell
    from pydantic_ai_harness.plan_mode import PlanApprovalDecision, plan_approval_ask

    async def approve(request):
        return PlanApprovalDecision(approved=True)

    agent = Agent(
        'anthropic:claude-sonnet-4-6',
        capabilities=[
            LocalWorkspace('.'),
            FileSystem(),
            Shell(),
            PlanMode(),
            HandleDeferredToolCalls(plan_approval_ask(approve)),
        ],
    )
    ```
    """

    def __init__(
        self,
        active: bool | Callable[[RunContext[AgentDepsT]], bool] = True,
        *,
        planning: bool | Planning[AgentDepsT] = True,
        instructions: str = DEFAULT_PLAN_MODE_INSTRUCTIONS,
        on_approve: Callable[[RunContext[AgentDepsT]], None | Awaitable[None]] | None = None,
        id: str = 'plan_mode',
    ) -> None:
        """Build `PlanMode`, optionally bundling `Planning` alongside the read-only guard.

        Args:
            active: Whether plan mode starts on in a new conversation, or a function read as each run starts and
                before each model request, which plan mode follows. See `PlanModeGuard.active`.
            planning: Include `Planning()`, which a configured `Planning` elsewhere on the agent or run overrides.
                Pass a configured `Planning(...)` to share a store, or `False` when planning is bound separately
                or omitted.
            instructions: Guidance stated while plan mode is active.
            on_approve: Optional sync or async callback invoked when the user approves `exit_plan_mode`.
            id: Stable capability ID for the guard and its `exit_plan_mode` toolset, which history records the
                loads and unloads of plan mode under. Can't be `None`.
        """
        guard = PlanModeGuard[AgentDepsT](active, instructions=instructions, on_approve=on_approve, id=id)
        capabilities: list[AbstractCapability[AgentDepsT]] = [guard, _PlanModeStart[AgentDepsT](guard)]
        if isinstance(planning, Planning):
            capabilities.append(planning)
        elif planning:
            capabilities.append(Planning[AgentDepsT]._bundled())  # pyright: ignore[reportPrivateUsage]
        super().__init__(capabilities)

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Return the stable name used in agent specs."""
        return 'PlanMode'

    @classmethod
    def from_spec(
        cls,
        active: bool = True,
        *,
        planning: bool = True,
        instructions: str = DEFAULT_PLAN_MODE_INSTRUCTIONS,
        id: str = 'plan_mode',
    ) -> PlanMode[AgentDepsT]:
        """Build the serializable configuration of `PlanMode`."""
        return cls(active, planning=planning, instructions=instructions, id=id)


def _plan_approval_required(args: dict[str, Any]) -> ApprovalRequired:
    summary = args.get('summary')
    asked = _PlanAsked(summary=summary.strip() if isinstance(summary, str) else '')
    return ApprovalRequired(metadata=_PlanAskedMetadata(plan_mode=asked).model_dump())


def _tasks_of(ctx: RunContext[Any], owner: SubAgents[Any]) -> DelegationTasks | None:
    """The task owner `owner`'s delegate tool uses in this run, such as the one a `SubAgents` loaded mid-run opened."""
    return owner._tasks_of(ctx)  # pyright: ignore[reportPrivateUsage]


def _is_read_only_delegate(owner: SubAgents[Any], tasks: DelegationTasks | None, agent_name: str) -> bool:
    """Whether `agent_name` resolves to a delegate marked `read_only=True`, with `tasks` the run's task owner."""
    target = tasks.aliases.get(agent_name, agent_name) if tasks is not None else agent_name
    if owner.include_self and target == SELF_AGENT_NAME:
        return False
    if tasks is not None and (task_agent := tasks.agents.get(target)) is not None:
        return task_agent.read_only
    return any(sub_agent.resolved_name == target and sub_agent.read_only for sub_agent in owner.agents)


def _denied_delegation(
    ctx: RunContext[Any], owner: SubAgents[Any], tool_def: ToolDefinition, args: dict[str, Any]
) -> tuple[_PlanAction, str] | None:
    if tool_name_exposes(tool_def.name, owner.tool_name):
        agent_name = args.get('agent_name')
        if isinstance(agent_name, str) and not _is_read_only_delegate(owner, _tasks_of(ctx, owner), agent_name):
            return (
                'delegate',
                f'Plan mode is active: delegating to {agent_name!r} is disabled because it is not read-only. '
                'Use a read-only delegate or explore directly until the user approves the plan.',
            )
    if tool_name_exposes(tool_def.name, MESSAGE_TASK_TOOL_NAME) or tool_name_exposes(
        tool_def.name, ANSWER_TASK_TOOL_NAME
    ):
        task_id = args.get('task_id')
        tasks = _tasks_of(ctx, owner)
        if (
            isinstance(task_id, str)
            and tasks is not None
            and (record := tasks.records.get(task_id)) is not None
            and not _is_read_only_delegate(owner, tasks, record.agent_name)
        ):
            verb = 'answering' if tool_name_exposes(tool_def.name, ANSWER_TASK_TOOL_NAME) else 'messaging'
            return (
                'delegate',
                f'Plan mode is active: {verb} task {task_id!r} ({record.agent_name}) is disabled because it '
                'is not read-only. Wait until the user approves the plan.',
            )
    return None


def _denied_harness_tool(tool_def: ToolDefinition) -> tuple[_PlanAction, str] | None:
    """Deny the harness tools marked for plan mode, `DynamicWorkflow`'s workflows and `CapabilityCreation`'s writes."""
    metadata = tool_def.metadata or {}
    if isinstance(denied := metadata.get(DENIED_IN_PLAN_MODE_METADATA_KEY), str):
        return (
            'command',
            f'Plan mode is active: {denied} are disabled until the user approves the plan. '
            'Explore with read-only tools, update the plan, and call `exit_plan_mode` when ready.',
        )
    if metadata.get(RUN_WORKFLOW_METADATA_KEY):
        # A workflow agent may have write tools, and nothing marks one read-only, so every workflow is denied.
        return (
            'delegate',
            'Plan mode is active: running workflows is disabled until the user approves the plan. Explore with '
            'read-only tools or read-only delegates, update the plan, and call `exit_plan_mode` when ready.',
        )
    if metadata.get(AUTHORING_TOOL_METADATA_KEY) and any(
        tool_name_exposes(tool_def.name, name) for name in WRITING_AUTHORING_TOOL_NAMES
    ):
        return (
            'write',
            'Plan mode is active: authoring and disabling capabilities is disabled until the user approves the plan. '
            'Explore with read-only tools, update the plan, and call `exit_plan_mode` when ready.',
        )
    return None


def _denied_action(
    ctx: RunContext[Any], tool_def: ToolDefinition, args: dict[str, Any]
) -> tuple[_PlanAction, str] | None:
    """Return `(action, message)` when plan mode denies this tool call, or `None` when allowed."""
    if tool_def.tool_kind in WRITE_TOOL_KINDS:
        return (
            'write',
            'Plan mode is active: file writes are disabled until the user approves the plan. '
            'Explore with read-only tools, update the plan, and call `exit_plan_mode` when ready.',
        )
    if shell_command(tool_def, args) is not None:
        return (
            'command',
            'Plan mode is active: shell commands are disabled until the user approves the plan. '
            'Explore with read-only file tools, update the plan, and call `exit_plan_mode` when ready.',
        )
    if tool_def.tool_kind == IPYTHON_RUN_CODE_KIND.id:
        return (
            'command',
            'Plan mode is active: IPython code execution is disabled until the user approves the plan. '
            'Explore with read-only tools, update the plan, and call `exit_plan_mode` when ready.',
        )
    if (denied := _denied_harness_tool(tool_def)) is not None:
        return denied
    owner = ctx.capabilities.get(tool_def.capability_id or '')
    if owner is not None:
        for sub_agents in capabilities_of_type((owner,), SubAgents):
            if (denied := _denied_delegation(ctx, sub_agents, tool_def, args)) is not None:
                return denied
    return None


def _deny_as_plan_mode(ctx: RunContext[Any], tool_def: ToolDefinition, args: dict[str, Any]) -> None:
    """Skip this tool call with plan mode's denial, when plan mode denies it."""
    denied = _denied_action(ctx, tool_def, args)
    if denied is not None:
        action, message = denied
        _trace(ctx, decision='deny', action=action)
        raise SkipToolExecution(ToolDenied(message))


def plan_mode_loaded(guard: PlanModeGuard[Any], ctx: RunContext[Any]) -> bool:
    """Whether `guard` is active in `ctx`, which is whether plan mode is on."""
    return _registered_id(guard, ctx) in ctx.active_capability_ids


def plan_mode_started(guard: PlanModeGuard[Any]) -> bool:
    """Whether `guard` is bound with what loads it as a run starts, as in `PlanMode`, rather than on its own."""
    return guard._started  # pyright: ignore[reportPrivateUsage]


def _registered_id(guard: PlanModeGuard[Any], ctx: RunContext[Any]) -> str:
    """The id `guard` is registered under in `ctx`: that of a wrapper standing in for it, or its own.

    A wrapper such as `PrefixTools` given an `id` of its own is registered in place of the deferred guard, so it's what
    loads and unloads.
    """
    for capability_id, capability in ctx.capabilities.items():
        while isinstance(capability, WrapperCapability):
            capability = capability.wrapped
            if capability is guard:
                return capability_id
    return guard.id


def _run_guard(guard: PlanModeGuard[AgentDepsT], ctx: RunContext[AgentDepsT]) -> PlanModeGuard[AgentDepsT] | None:
    """The guard `ctx` registers in `guard`'s place: a run-level namesake that replaced it, else `guard` itself.

    `None` when the namesake is a `PlanModeGuard` no `PlanMode` starts: the run has no `PlanMode` for this id, and
    only application code loads that guard, as its own warning says.

    A run-level capability replaces an agent-level one with the same `id`, so a run-level `PlanMode` replaces an
    agent-level one's guard, but not its `_PlanModeStart`, which has no `id`. Following its own guard's `active`, that
    starter would load or unload the guard that replaced it against the run's configuration.
    """
    registered = ctx.capabilities.get(_registered_id(guard, ctx))
    found = plan_mode_guards((registered,)) if registered is not None else ()
    run_guard = found[0] if found else guard
    # This starter's own `guard` is started, and so is a copy of it, such as `with_authority` makes, which keeps it.
    return run_guard if plan_mode_started(run_guard) else None


def _stays_on(guard: PlanModeGuard[Any], ctx: RunContext[Any]) -> bool:
    """Whether plan mode is on for a `guard` whose `active` isn't a function: `True`, and not switched off since.

    Neither the application unloaded it nor history holds an approval an earlier version recorded. An approval
    unloads the guard without letting the model load it again, and such an unload is recorded again when compaction or
    a history processor drops its record. An earlier version's marker isn't, so plan mode comes back on once a
    processor drops it, which errs on the side of plan mode.
    """
    return (
        bool(guard.active)
        and _registered_id(guard, ctx) not in ctx.unloaded_capability_ids
        and not _approved_in(ctx.messages)
    )


def _approval_latched(guard: PlanModeGuard[Any], ctx: RunContext[Any]) -> bool:
    """Whether an approval in this run keeps `guard` unloaded for the rest of it: see `_PlanApprovedForRunPart`.

    A marker an earlier version recorded for an approval in this run does too, as it did then.
    """
    run_id = ctx.run_id
    capability_id = _registered_id(guard, ctx)
    return run_id is not None and (
        _approved_in(ctx.messages, run_id=run_id)
        or any(
            isinstance(part, _PlanApprovedForRunPart) and part.plan_mode_id == capability_id and part.run_id == run_id
            for message in ctx.messages
            for part in message.parts
        )
    )


def _continues_suspended(messages: Sequence[ModelMessage]) -> bool:
    """Whether the request `messages` are for only continues a suspended response, which then ends them."""
    last = messages[-1] if messages else None
    return isinstance(last, ModelResponse) and last.state == 'suspended'


def _approval_from(message: ModelMessage) -> _PlanApproved | None:
    if not isinstance(message, ModelRequest) or not message.metadata:
        return None
    framework: Any = message.metadata.get(_PYDANTIC_AI_METADATA_KEY)
    if not is_str_dict(framework) or _APPROVED_KEY not in framework:
        return None
    try:
        return _PlanApproved.model_validate(framework[_APPROVED_KEY])
    except ValidationError:
        return None


def _approved_in(messages: Sequence[ModelMessage], *, run_id: str | None = None) -> bool:
    """Whether `messages` hold an approval an earlier version recorded as a marker, in run `run_id` when given."""
    return any(
        (approval := _approval_from(message)) is not None and (run_id is None or approval.run_id == run_id)
        for message in messages
    )


def _trace(
    ctx: RunContext[Any],
    *,
    decision: Literal['deny', 'approve'],
    action: _PlanAction,
) -> None:
    """Record the plan-mode decision on the call's `execute_tool` span."""
    ctx.instrumentation.annotate_tool_call(
        {'pydantic_ai.plan_mode.decision': decision, 'pydantic_ai.plan_mode.action': action}
    )


def plan_mode_guards(capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> tuple[PlanModeGuard[AgentDepsT], ...]:
    """Every `PlanModeGuard` inside `capabilities`, walking `CombinedCapability` and `WrapperCapability` layers."""
    return tuple(capabilities_of_type(capabilities, PlanModeGuard))


def plan_approval_requests(requests: DeferredToolRequests) -> list[PlanApprovalRequest]:
    """The `exit_plan_mode` approvals in `requests` that `PlanMode` holds, in order; others are left out."""
    found: list[PlanApprovalRequest] = []
    for call in requests.approvals:
        try:
            asked = _PlanAskedMetadata.model_validate(requests.metadata.get(call.tool_call_id)).plan_mode
        except ValidationError:
            continue
        found.append(PlanApprovalRequest(call=call, summary=asked.summary))
    return found


async def ask_plan_approval(requests: DeferredToolRequests, approver: PlanApprover) -> DeferredToolResults | None:
    """Put each `exit_plan_mode` call `PlanMode` holds in `requests` to `approver`; `None` when none are held.

    Call it from a [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] handler,
    or pass `plan_approval_ask(approver)` as its handler. Other approvals are left for the next handler.
    """
    asked = plan_approval_requests(requests)
    if not asked:
        return None
    approvals: dict[str, bool | DeferredToolApprovalResult] = {}
    for request in asked:
        decision = await approver(request)
        call_id = request.call.tool_call_id
        if decision.approved:
            approvals[call_id] = ToolApproved()
        else:
            approvals[call_id] = ToolDenied(_plan_denial_message(feedback=decision.feedback))
    return DeferredToolResults(approvals=approvals)


def plan_approval_ask(
    approver: PlanApprover,
) -> Callable[[RunContext[AgentDepsT], DeferredToolRequests, str], Awaitable[DeferredToolResults]]:
    """A [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] handler that asks `approver`.

    Answers `PlanMode`'s `exit_plan_mode` approval calls in place and leaves other deferred calls pending
    for later handlers or the run's `DeferredToolRequests` output.
    """

    async def ask(ctx: RunContext[AgentDepsT], requests: DeferredToolRequests, token: str) -> DeferredToolResults:
        del ctx, token
        return await ask_plan_approval(requests, approver) or requests.build_results()

    return ask


def _plan_denial_message(*, feedback: str | None = None) -> str:
    """What the model is told when the user declines a plan, with their `feedback` when given."""
    message = 'The user did not approve the plan yet; stay in plan mode and revise it.'
    return f'{message} Their feedback: {feedback}' if feedback else message


__all__ = (
    'DEFAULT_PLAN_MODE_INSTRUCTIONS',
    'EXIT_PLAN_MODE_KIND',
    'EXIT_PLAN_MODE_TOOL_NAME',
    'ExitPlanModeArgs',
    'ExitPlanModeCallPart',
    'PlanApprovalDecision',
    'PlanApprovalRequest',
    'PlanApprover',
    'PlanMode',
    'PlanModeGuard',
    'ask_plan_approval',
    'plan_approval_ask',
    'plan_approval_requests',
    'plan_mode_guards',
)
