"""Plan mode: explore and plan with read-only tools until the user approves implementing the plan."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from copy import copy
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Literal

from opentelemetry.trace import NoOpTracer, get_current_span
from pydantic import BaseModel, ValidationError
from typing_extensions import TypedDict

from pydantic_ai import ToolKind
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, CombinedCapability, WrapperCapability
from pydantic_ai.exceptions import ApprovalRequired, SkipToolExecution
from pydantic_ai.messages import InstructionPart, ModelMessage, ToolCallPart, ToolReturn, ToolReturnPart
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
from pydantic_ai_harness._shell_command import shell_command
from pydantic_ai_harness.file_system._tool_kinds import CREATE_DIRECTORY_KIND, EDIT_FILE_KIND, WRITE_FILE_KIND
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_harness.planning import Planning
from pydantic_ai_harness.sub_agents import SELF_AGENT_NAME, DelegationTasks, SubAgents

EXIT_PLAN_MODE_TOOL_NAME = 'exit_plan_mode'
"""The tool an agent calls when its plan is ready for user approval."""

DEFAULT_PLAN_MODE_INSTRUCTIONS = (
    'Plan mode is active. Explore the codebase with read-only tools, clarify requirements when a choice '
    'materially affects the design, and write a concrete implementation plan using your planning tools '
    '(or present the plan clearly if no planning tools are attached). Do not modify files, run shell commands, '
    'or delegate to writable sub-agents while in plan mode. When the plan is ready, call `exit_plan_mode` '
    'with a concise summary to ask the user to approve it before implementing.'
)
"""Default instructions stated while plan mode is active."""

PlanAction = Literal['write', 'command', 'delegate', 'exit']
"""What a call `PlanMode` acted on would do: write a file, run a command, delegate, or exit plan mode."""

_WRITE_KINDS = frozenset({WRITE_FILE_KIND.id, EDIT_FILE_KIND.id, CREATE_DIRECTORY_KIND.id})
_MESSAGE_TASK_TOOL = 'message_task'
_PLAN_APPROVAL_REASON = 'Approve this plan to leave plan mode and begin implementing it.'


class ExitPlanModeArgs(TypedDict, total=False):
    """Arguments of an `exit_plan_mode` call."""

    summary: str
    """Concise summary of the proposed plan for the user to review."""


EXIT_PLAN_MODE_KIND = ToolKind('plan_mode', EXIT_PLAN_MODE_TOOL_NAME, args=ExitPlanModeArgs)
"""The kind of `PlanMode`'s `exit_plan_mode` tool, whatever it is named."""


class ExitPlanModeCallPart(ToolCallPart[ExitPlanModeArgs], kind=EXIT_PLAN_MODE_KIND):
    """A call to `PlanMode`'s `exit_plan_mode` tool, under whatever name it was offered."""


class _PlanAsked(BaseModel):
    summary: str
    reason: str


class _PlanAskedMetadata(BaseModel):
    """What `PlanMode` attaches to a held `exit_plan_mode` call, read back by `plan_approval_requests`."""

    plan_mode: _PlanAsked


class _PlanApproved(BaseModel):
    run_id: str | None


class _PlanApprovedMetadata(BaseModel):
    """What `PlanMode` attaches to an approved `exit_plan_mode` return, read back on durable replay."""

    plan_mode_approved: _PlanApproved


@dataclass(frozen=True, kw_only=True)
class PlanApprovalRequest:
    """An `exit_plan_mode` call held until a person approves or asks to revise the plan."""

    call: ToolCallPart
    """The held `exit_plan_mode` call."""

    summary: str
    """The plan summary the model passed to `exit_plan_mode`, empty when omitted."""

    reason: str
    """Short prompt explaining what approving does."""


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
class _PlanModeGuard(AbstractCapability[AgentDepsT]):
    """Enforce read-only tool access, state plan-mode instructions, and expose `exit_plan_mode`."""

    active: bool | Callable[[RunContext[AgentDepsT]], bool] = True
    """Whether plan mode is active, or a function reading that state on each request and tool call."""

    _: KW_ONLY

    instructions: str = DEFAULT_PLAN_MODE_INSTRUCTIONS
    """Instructions stated while plan mode is active, appended and withdrawn without rewriting earlier history."""

    on_approve: Callable[[RunContext[AgentDepsT]], object] | None = None
    """Optional sync or async callback run when `exit_plan_mode` is approved."""

    id: str | None = 'plan_mode'
    """Stable capability ID so the `mode` instruction block supports `on_change='append'` and merging."""

    _approved: bool = field(default=False, init=False, repr=False, compare=False)
    _toolset: FunctionToolset[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None

    def get_ordering(self) -> CapabilityOrdering:
        """Run outside `Permissions` so plan-mode denials happen before permission prompts."""
        return CapabilityOrdering(wraps=[Permissions])

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> _PlanModeGuard[AgentDepsT]:
        """Return a per-run clone sharing this capability's single toolset."""
        # Build the toolset first so durable execution sees the leaf registered on the original capability.
        self.get_toolset()
        clone = copy(self)
        clone._approved = False
        return clone

    def is_active(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether plan mode is active for `ctx` right now."""
        if self._is_approved(ctx):
            return False
        return self.active(ctx) if callable(self.active) else self.active

    def _is_approved(self, ctx: RunContext[AgentDepsT]) -> bool:
        return self._approved or _approved_in(ctx.messages, run_id=ctx.run_id)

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

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        result: Any,
    ) -> Any:
        """Record the approval marker on `exit_plan_mode`'s return in workflow code for durable replay."""
        del call, args
        if tool_def.tool_kind == EXIT_PLAN_MODE_KIND.id and ctx.tool_call_approved and self._approved:
            return ToolReturn(
                result,
                metadata=_PlanApprovedMetadata(plan_mode_approved=_PlanApproved(run_id=ctx.run_id)).model_dump(),
            )
        return result

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        """Deny writes, shell commands, and non-read-only delegations while active; gate `exit_plan_mode`."""
        if not self.is_active(ctx):
            return args
        if tool_def.tool_kind == EXIT_PLAN_MODE_KIND.id:
            if not ctx.tool_call_approved:
                _trace(ctx, active=True, decision='ask', action='exit')
                summary = args.get('summary')
                asked = _PlanAsked(
                    summary=summary.strip() if isinstance(summary, str) else '',
                    reason=_PLAN_APPROVAL_REASON,
                )
                raise ApprovalRequired(metadata=_PlanAskedMetadata(plan_mode=asked).model_dump())
            _trace(ctx, active=True, decision='approve', action='exit')
            if self.on_approve is not None:
                result = self.on_approve(ctx)
                if inspect.isawaitable(result):
                    await result
            # If the caller's `on_approve` already switched a dynamic `active` flag off, leave `_approved`
            # unset so re-entering plan mode later in the same run takes effect immediately.
            if not callable(self.active) or self.active(ctx):
                self._approved = True
            return args
        denied = _denied_action(ctx, tool_def, args)
        if denied is not None:
            action, message = denied
            _trace(ctx, active=True, decision='deny', action=action)
            raise SkipToolExecution(ToolDenied(message))
        return args


@dataclass(init=False)
class PlanMode(CombinedCapability[AgentDepsT]):
    """Read-only planning mode that bundles `Planning` and exits in-run once the user approves the plan.

    While active, `PlanMode` denies `FileSystem` writes (`write_file`, `edit_file`, `create_directory`),
    shell commands (tools with `code_arg_language='shell'` and `code_arg_name`), and `SubAgents` delegations
    whose target delegate is not marked `read_only=True`. Read-only tools, planning tools, and read-only
    delegates remain available.

    When the model finishes exploring and planning, it calls `exit_plan_mode`, which raises
    [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] so a
    [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] handler built with
    `plan_approval_ask(approver)` (or a caller resuming with `DeferredToolResults`) can approve it in-run.
    On approval, plan mode turns off and the same run continues immediately under normal permissions.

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
        on_approve: Callable[[RunContext[AgentDepsT]], object] | None = None,
        id: str | None = 'plan_mode',
    ) -> None:
        """Build `PlanMode`, optionally bundling `Planning` alongside the read-only guard.

        Args:
            active: Whether plan mode starts active, or a callable queried on every request and tool call.
            planning: Include `Planning()`. Pass a configured `Planning(...)` to share a store, or `False`
                when planning is bound separately or omitted.
            instructions: Guidance stated while plan mode is active.
            on_approve: Optional sync or async callback invoked when the user approves `exit_plan_mode`.
            id: Stable capability ID for the guard and its `exit_plan_mode` toolset.
        """
        capabilities: list[AbstractCapability[AgentDepsT]] = [
            _PlanModeGuard[AgentDepsT](active, instructions=instructions, on_approve=on_approve, id=id)
        ]
        if isinstance(planning, Planning):
            capabilities.append(planning)
        elif planning:
            capabilities.append(Planning[AgentDepsT]())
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


def _unwrap_capability(capability: AbstractCapability[Any] | None) -> AbstractCapability[Any] | None:
    while isinstance(capability, WrapperCapability):
        capability = capability.wrapped
    return capability


def _exposes(name: str, original: str) -> bool:
    """Whether `name` is `original`, or `original` with a prefix a wrapper added."""
    return name == original or name.endswith(f'_{original}')


def _is_read_only_delegate(owner: SubAgents[Any], agent_name: str) -> bool:
    """Whether `agent_name` resolves to a delegate marked `read_only=True`."""
    tasks = DelegationTasks.current()
    target = tasks.aliases.get(agent_name, agent_name) if tasks is not None else agent_name
    if owner.include_self and target == SELF_AGENT_NAME:
        return False
    if tasks is not None and (task_agent := tasks.agents.get(target)) is not None:
        return task_agent.read_only
    return any(sub_agent.resolved_name == target and sub_agent.read_only for sub_agent in owner.agents)


def _denied_action(
    ctx: RunContext[Any], tool_def: ToolDefinition, args: dict[str, Any]
) -> tuple[PlanAction, str] | None:
    """Return `(action, message)` when plan mode denies this tool call, or `None` when allowed."""
    if tool_def.tool_kind in _WRITE_KINDS:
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
    owner = _unwrap_capability(ctx.capabilities.get(tool_def.capability_id or ''))
    if isinstance(owner, SubAgents):
        if _exposes(tool_def.name, owner.tool_name):
            agent_name = args.get('agent_name')
            if isinstance(agent_name, str) and not _is_read_only_delegate(owner, agent_name):
                return (
                    'delegate',
                    f'Plan mode is active: delegating to {agent_name!r} is disabled because it is not read-only. '
                    'Use a read-only delegate or explore directly until the user approves the plan.',
                )
        elif _exposes(tool_def.name, _MESSAGE_TASK_TOOL):
            task_id = args.get('task_id')
            tasks = DelegationTasks.current()
            if (
                isinstance(task_id, str)
                and tasks is not None
                and (record := tasks.records.get(task_id)) is not None
                and not _is_read_only_delegate(owner, record.agent_name)
            ):
                return (
                    'delegate',
                    f'Plan mode is active: messaging task {task_id!r} ({record.agent_name}) is disabled because it '
                    'is not read-only. Wait until the user approves the plan.',
                )
    return None


def _approved_in(messages: Sequence[ModelMessage], *, run_id: str | None) -> bool:
    for message in messages:
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and part.tool_kind == EXIT_PLAN_MODE_KIND.id:
                try:
                    approved = _PlanApprovedMetadata.model_validate(part.metadata).plan_mode_approved
                except ValidationError:
                    continue
                if approved.run_id == run_id:
                    return True
    return False


def _trace(
    ctx: RunContext[Any],
    *,
    active: bool,
    decision: Literal['deny', 'ask', 'approve'],
    action: PlanAction,
) -> None:
    """Record the plan-mode decision on the open `execute_tool` span."""
    span = get_current_span()
    if isinstance(ctx.tracer, NoOpTracer) or not span.is_recording():
        return
    span.set_attributes({'plan_mode.active': active, 'plan_mode.decision': decision, 'plan_mode.action': action})


def is_plan_mode_active(capabilities: Sequence[AbstractCapability[AgentDepsT]], ctx: RunContext[AgentDepsT]) -> bool:
    """Whether any `PlanMode` guard in `capabilities` (including nested wrappers) is active for `ctx`."""
    leaves: list[AbstractCapability[AgentDepsT]] = []

    def visit(capability: AbstractCapability[AgentDepsT]) -> None:
        leaves.append(capability)
        if isinstance(capability, WrapperCapability):
            capability.wrapped.apply(visit)

    for capability in capabilities:
        capability.apply(visit)
    return any(isinstance(leaf, _PlanModeGuard) and leaf.is_active(ctx) for leaf in leaves)


def plan_approval_requests(requests: DeferredToolRequests) -> list[PlanApprovalRequest]:
    """The `exit_plan_mode` approvals in `requests` that `PlanMode` holds, in order; others are left out."""
    found: list[PlanApprovalRequest] = []
    for call in requests.approvals:
        try:
            asked = _PlanAskedMetadata.model_validate(requests.metadata.get(call.tool_call_id)).plan_mode
        except ValidationError:
            continue
        found.append(PlanApprovalRequest(call=call, summary=asked.summary, reason=asked.reason))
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
            approvals[call_id] = ToolDenied(plan_denial_message(request, feedback=decision.feedback))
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


def plan_denial_message(request: PlanApprovalRequest, *, feedback: str | None = None) -> str:
    """What the model is told when the user declines `request`, with their `feedback` when given."""
    del request
    message = 'The user did not approve the plan yet; stay in plan mode and revise it.'
    return f'{message} Their feedback: {feedback}' if feedback else message
