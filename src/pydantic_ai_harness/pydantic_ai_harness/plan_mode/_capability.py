"""Plan mode: explore and plan with read-only tools until the user approves implementing the plan."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from copy import copy
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ValidationError

from pydantic_ai import ModelRequestNode
from pydantic_ai._utils import is_str_dict
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, CombinedCapability
from pydantic_ai.capabilities.abstract import (
    _EXECUTED_ARGS_HOOKS,  # pyright: ignore[reportPrivateUsage]
    _VALIDATED_ARGS_HOOKS,  # pyright: ignore[reportPrivateUsage]
    _overrides_any,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.exceptions import ApprovalRequired, SkipToolExecution
from pydantic_ai.messages import (
    _PYDANTIC_AI_METADATA_KEY,  # pyright: ignore[reportPrivateUsage]
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ToolCallPart,
)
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
from pydantic_ai_harness.capability_creation._toolset import AUTHORING_TOOL_METADATA_KEY, WRITING_AUTHORING_TOOL_NAMES
from pydantic_ai_harness.file_system._tool_kinds import WRITE_TOOL_KINDS
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_harness.planning import Planning
from pydantic_ai_harness.sub_agents import SELF_AGENT_NAME, DelegationTasks, SubAgents
from pydantic_ai_harness.sub_agents._toolset import ANSWER_TASK_TOOL_NAME, MESSAGE_TASK_TOOL_NAME

if TYPE_CHECKING:
    from pydantic_ai.capabilities import AgentNode, NodeResult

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


class _AnyRun:
    pass


_ANY_RUN = _AnyRun()


class _PlanAsked(BaseModel):
    summary: str


class _PlanAskedMetadata(BaseModel):
    """What `PlanMode` attaches to a held `exit_plan_mode` call, read back by `plan_approval_requests`."""

    plan_mode: _PlanAsked


class _PlanApproved(BaseModel):
    """What `PlanMode` records under `ModelRequest.metadata['__pydantic_ai__']['plan_mode_approved']`."""

    run_id: str | None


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
    """Filter write, shell, IPython, and non-read-only delegation tools, state plan-mode guidance, and expose `exit_plan_mode`."""

    telemetry_namespace = 'plan_mode'

    active: bool | Callable[[RunContext[AgentDepsT]], bool] = True
    """Whether plan mode is active, or a function reading that state on each request and tool call."""

    _: KW_ONLY

    instructions: str = DEFAULT_PLAN_MODE_INSTRUCTIONS
    """Instructions stated while plan mode is active, appended and withdrawn without rewriting earlier history."""

    on_approve: Callable[[RunContext[AgentDepsT]], None | Awaitable[None]] | None = None
    """Optional sync or async callback run when `exit_plan_mode` is approved."""

    id: str | None = 'plan_mode'
    """Stable capability ID so the `mode` instruction block supports `on_change='append'` and merging."""

    _approved: bool = field(default=False, init=False, repr=False, compare=False)
    _pending_approval_record: bool = field(default=False, init=False, repr=False, compare=False)
    _approved_conversations: set[str] = field(default_factory=set[str], init=False, repr=False, compare=False)
    _toolset: FunctionToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None

    def get_ordering(self) -> CapabilityOrdering:
        """Run outside `Permissions` so plan-mode denials happen before permission prompts."""
        return CapabilityOrdering(wraps=[Permissions])

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> PlanModeGuard[AgentDepsT]:
        """Return a per-run clone sharing this capability's single toolset."""
        # Build the toolset first so durable execution sees the leaf registered on the original capability.
        self.get_toolset()
        clone = copy(self)
        clone._approved = False
        clone._pending_approval_record = False
        return clone

    def is_active(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether plan mode is active for `ctx` right now."""
        if not self.active or self._is_approved(ctx):
            return False
        return self.active(ctx) if callable(self.active) else True

    def requires_read_only_mounts(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Downgrade writable `CodeMode` mounts while plan mode is active."""
        return self.is_active(ctx)

    def _is_approved(self, ctx: RunContext[AgentDepsT]) -> bool:
        if self._approved:
            return True
        if callable(self.active):
            return _approved_in(ctx.messages, run_id=ctx.run_id)
        if (
            ctx.conversation_id is not None
            and not ctx.durability.active
            and ctx.conversation_id in self._approved_conversations
        ):
            return True
        return _approved_in(ctx.messages)

    def _is_exit_plan_mode(self, tool_def: ToolDefinition) -> bool:
        return tool_def.tool_kind == EXIT_PLAN_MODE_KIND.id or (
            self.id is not None and tool_def.capability_id == self.id
        )

    def get_instructions(self) -> Callable[[RunContext[AgentDepsT]], InstructionPart]:
        """State `instructions` while active, and withdraw them with an append-only delta once off."""

        def _instructions(ctx: RunContext[AgentDepsT]) -> InstructionPart:
            text = self.instructions if self.is_active(ctx) else ''
            return InstructionPart(text, dynamic=True, name='mode', on_change='append')

        return _instructions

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
        del summary
        if not ctx.tool_call_approved:
            return 'Plan mode is already off; normal permissions apply.'
        return 'Plan approved. Plan mode is now off and normal permissions apply. Proceed with implementing the plan.'

    @property
    def _can_change_executed_args(self) -> bool:
        # These execute hooks hand the arguments on unchanged.
        return _overrides_any(self, PlanModeGuard, _EXECUTED_ARGS_HOOKS)

    @property
    def _can_change_validated_args(self) -> bool:
        # This validation hook hands the arguments on unchanged.
        return _overrides_any(self, PlanModeGuard, _VALIDATED_ARGS_HOOKS)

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
        if self._is_exit_plan_mode(tool_def) and self.is_active(ctx) and not ctx.tool_call_approved:
            raise _plan_approval_required(args)
        return args

    async def _approve_exit(self, ctx: RunContext[AgentDepsT]) -> None:
        _trace(ctx, decision='approve', action='exit')
        if self.on_approve is not None:
            result = self.on_approve(ctx)
            if inspect.isawaitable(result):
                await result
        if not callable(self.active) and ctx.conversation_id is not None and not ctx.durability.active:
            self._approved_conversations.add(ctx.conversation_id)
        # If the caller's `on_approve` already switched a dynamic `active` flag off, leave `_approved`
        # unset so re-entering plan mode later in the same run takes effect immediately.
        if not callable(self.active) or self.active(ctx):
            self._approved = True
            self._pending_approval_record = True

    async def after_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: AgentNode[AgentDepsT],
        result: NodeResult[AgentDepsT],
    ) -> NodeResult[AgentDepsT]:
        """Record the approval marker under `ModelRequest.metadata['__pydantic_ai__']` for history and durable replay."""
        del node
        if not self._pending_approval_record:
            return result
        self._pending_approval_record = False
        if isinstance(result, ModelRequestNode):
            result.request = _with_approval(result.request, ctx.run_id)
        else:
            _record_approval(ctx.messages, ctx.run_id)
        return result

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        """Deny writes, commands, IPython cells, and writable delegations while active; exit on approval."""
        del call
        if not self.is_active(ctx):
            return args
        if self._is_exit_plan_mode(tool_def):
            if not ctx.tool_call_approved:
                raise _plan_approval_required(args)
            await self._approve_exit(ctx)
            return args
        denied = _denied_action(ctx, tool_def, args)
        if denied is not None:
            action, message = denied
            _trace(ctx, decision='deny', action=action)
            raise SkipToolExecution(ToolDenied(message))
        return args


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
    On approval, plan mode turns off for the rest of the conversation (or via `on_approve` for dynamic
    `active` callbacks) and the same run continues immediately under normal permissions.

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
        id: str | None = 'plan_mode',
    ) -> None:
        """Build `PlanMode`, optionally bundling `Planning` alongside the read-only guard.

        Args:
            active: Whether plan mode starts active, or a callable queried on every request and tool call.
            planning: Include `Planning()`, which a configured `Planning` elsewhere on the agent or run overrides.
                Pass a configured `Planning(...)` to share a store, or `False` when planning is bound separately
                or omitted.
            instructions: Guidance stated while plan mode is active.
            on_approve: Optional sync or async callback invoked when the user approves `exit_plan_mode`.
            id: Stable capability ID for the guard and its `exit_plan_mode` toolset.
        """
        capabilities: list[AbstractCapability[AgentDepsT]] = [
            PlanModeGuard[AgentDepsT](active, instructions=instructions, on_approve=on_approve, id=id)
        ]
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
        id: str | None = 'plan_mode',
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


def _with_approval(message: ModelRequest, run_id: str | None) -> ModelRequest:
    """Return `message` with `plan_mode_approved` stamped under `metadata['__pydantic_ai__']`."""
    metadata = message.metadata or {}
    existing: Any = metadata.get(_PYDANTIC_AI_METADATA_KEY)
    framework: dict[str, Any] = dict(existing) if is_str_dict(existing) else {}
    framework[_APPROVED_KEY] = _PlanApproved(run_id=run_id).model_dump()
    return replace(message, metadata={**metadata, _PYDANTIC_AI_METADATA_KEY: framework})


def _record_approval(history: list[ModelMessage], run_id: str | None) -> None:
    """Stamp `plan_mode_approved` into `__pydantic_ai__` on the latest `ModelRequest` in `history`."""
    requests = [i for i, message in enumerate(history) if isinstance(message, ModelRequest)]
    index = requests[-1]
    message = history[index]
    assert isinstance(message, ModelRequest)
    history[index] = _with_approval(message, run_id)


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


def _approved_in(messages: Sequence[ModelMessage], *, run_id: str | None | _AnyRun = _ANY_RUN) -> bool:
    for message in messages:
        approved = _approval_from(message)
        if approved is not None and (isinstance(run_id, _AnyRun) or approved.run_id == run_id):
            return True
    return False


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
