"""Sub-agent toolset: a single delegate tool that runs named child agents."""

from __future__ import annotations

import asyncio
import logging
import time
import warnings
from collections import Counter
from collections.abc import AsyncIterable, Awaitable, Callable, Container, Coroutine, Generator, Mapping, Sequence
from contextlib import AsyncExitStack, ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import KW_ONLY, dataclass, field as dataclass_field, replace
from decimal import Decimal
from functools import partial
from itertools import pairwise
from typing import Any, Generic, Literal, Protocol, TypeVar
from uuid import NAMESPACE_URL, uuid4, uuid5

import anyio

from pydantic_ai import AgentStreamEvent, CapabilityEvent, ModelRequestNode, capture_run_messages
from pydantic_ai._run_context import permission_layers  # Private core waiver, #18151.

# Private import, under a recorded waiver until #18151's public shape: there is no public read of the tool calls
# reserved against a shared usage.
from pydantic_ai._usage_reservations import reserved_requests, reserved_tool_calls, reserving_all
from pydantic_ai._utils import cost_precision, replace_no_init
from pydantic_ai.agent import AbstractAgent, AgentRunResult, EventStreamHandler
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    AgentNode,
    CapabilityOrdering,
    DurableTraits,
    HookTimeoutError,
    NodeResult,
    ValidatedToolArgs,
)
from pydantic_ai.capabilities._internal_agent import parent_egress
from pydantic_ai.durable_exec import BaseDurabilityCapability, DurableRunContext
from pydantic_ai.durable_exec._patches import replay_patched
from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    ContentFilterError,
    ModelRetry,
    RunCancelled,
    SkipModelRequest,
    SkipToolExecution,
    SkipToolValidation,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.framing import close_tag, open_tag
from pydantic_ai.in_flight import InFlightRegistry
from pydantic_ai.messages import (
    Authority,
    BaseToolReturnPart,
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    ToolReturn,
    is_retry,
    repair_messages,
)
from pydantic_ai.models import KnownModelName, Model, ModelRequestContext
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import (
    AgentDepsT,
    DeferredToolRequests,
    DeferredToolResults,
    ObjectJsonSchema,
    RunContext,
    ToolDefinition,
    ToolDenied,
)
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset, ToolsetTool, WrapperToolset
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai.workspaces import (
    AuthorityWorkspace,
    LocalWorkspaceBackend,
    ReadOnlyWorkspace,
    Workspace,
    lowest_authority_under,
)
from pydantic_ai.workspaces.unavailable import NO_WORKSPACE
from pydantic_ai_harness._code_tools import reserve_nested_call
from pydantic_ai_harness._models import is_request_response_model
from pydantic_ai_harness._standalone_toolset import recording_ctx
from pydantic_ai_harness._sub_agent_output import (
    ServingModelRecorder,
    cancel_pending_output,
    resumable_output_reason,
    unresumable_output_message,
)
from pydantic_ai_harness._task_report import PARTIAL_OUTPUT_TAG
from pydantic_ai_harness._tool_names import tool_name_exposes
from pydantic_ai_harness._typeguards import is_str_keyed_dict
from pydantic_ai_harness._usage import run_with_count_tokens_fallback
from pydantic_ai_harness.deny_unanswered._capability import find_deny_unanswered
from pydantic_ai_harness.permissions._capability import (
    CarriedLayer,
    approved_by,
    carried_layers,
    carrying_managed_layer,
    inherited_managed_permissions,
    managed_layer_specs,
)
from pydantic_ai_harness.spend_limits._capability import delegated_spend_limits
from pydantic_ai_harness.sub_agents._control import (
    DynamicAgents,
    DynamicAgentSpec,
    LocalTaskLink,
    RemoteSubAgent,
    TaskControl,
    TaskTelemetry,
    default_factory,
    operator_factory,
    reporting_settlement,
    run_remote,
    task_group,
    validate_agent_name,
)
from pydantic_ai_harness.sub_agents._deferred import (
    DeferredStateStore,
    InMemoryDeferredStateStore,
    deferral_metadata,
    resume_state,
)
from pydantic_ai_harness.sub_agents._errors import format_classified_error
from pydantic_ai_harness.sub_agents._events import (
    AgentCreatedEvent,
    DelegationFinishedEvent,
    DelegationOutcome,
    DelegationStartedEvent,
    ParentMessageEvent,
    TaskAnsweredEvent,
    TaskAssignedEvent,
    TaskBackgroundedEvent,
    TaskCancelRequestedEvent,
    TaskCompletedEvent,
    TaskFailedEvent,
    TaskForceCancelRequestedEvent,
    TaskProgressEvent,
    TaskRequestEvent,
    TaskResumedEvent,
    TaskStartedEvent,
    TaskSteeredEvent,
    bounded_text,
)
from pydantic_ai_harness.sub_agents._models import ModelOption, model_label, validate_restriction
from pydantic_ai_harness.sub_agents._parent_message import (
    DelegatedTask,
    TaskAuthority,
    checked_task_authority,
    task_message,
)
from pydantic_ai_harness.sub_agents._tasks import (
    NOT_BACKGROUNDABLE,
    RESUME_DIRECTORY_MISMATCH,
    DelegationReports,
    DelegationSnapshot,
    DelegationTask,
    DelegationTasks,
    Runner,
    dispatch_of,
    preview,
    reject_acceptance_receipt,
    run_owned,
    tasks_of_run,
)

logger = logging.getLogger(__name__)

SELF_AGENT_NAME = 'self'
"""The name a delegate to the running agent itself is listed and called by (`SubAgents.include_self`)."""

DEFAULT_MAX_DEPTH = 3
"""Default `SubAgents.max_depth`: the top-level run, its delegates, and theirs."""

PLAIN_DELEGATION_PATCH = 'pydantic_ai_harness.sub_agents.plain_delegation_in_unit'
"""The replay patch that runs a plain delegation in a durable unit of its own on an engine that runs function tools
in workflow code, so recovering the run reuses its result instead of sending the delegate's requests again."""

_depth: ContextVar[int] = ContextVar('pydantic_ai_harness.sub_agents.depth', default=1)
"""How deep in a delegation tree the current run is, counting the top-level run as 1.

Set around each child run, so every run started inside a delegation -- including a delegation
of a delegation -- reads its own level, and sibling delegations running concurrently in one
parent step each read the level their parent set.
"""


_ParentLimit = tuple[RunUsage, UsageLimits]
"""The usage limits of a run above a delegation, with the usage that run counts into."""

_limits_above: ContextVar[tuple[_ParentLimit, ...]] = ContextVar(
    'pydantic_ai_harness.sub_agents.limits_above', default=()
)
"""The limits of the runs above the current one that its own run doesn't check, set around each child run.

A delegate with its own `usage_limits` counts its usage separately and adds it to the parent's only when it ends, so
it runs under its own budget alone. `_ParentLimits` checks these limits as it runs instead.
"""

_separate_usage: dict[int, list[RunUsage]] = {}
"""The separate usage of each delegation still running, by the `id` of the usage it's added to when it ends."""


def _live_usage(usage: RunUsage) -> RunUsage:
    """`usage` with what's in flight against it, at any depth.

    That's the requests and tool calls runs sharing it have reserved but not yet counted, and what the delegations
    still running under it have counted separately so far, with what's reserved against those.
    """
    total = usage + RunUsage(requests=reserved_requests(usage), tool_calls=reserved_tool_calls(usage))
    for separate in _separate_usage.get(id(usage), ()):
        total = total + _live_usage(separate)
    return total


def _own_budget_reached(exc: UsageLimitExceeded, *, own_budget: bool, child_usage: RunUsage | None) -> bool:
    """Whether `exc` is a child with its own budget reaching it, which settles softly, rather than a limit above it.

    A limit of a run above the child stops the tree up to the delegation whose own budget it is: the one whose
    separate usage, `child_usage`, the limit belongs to.
    """
    return own_budget and (not isinstance(exc, _ParentUsageLimitExceeded) or exc.usage is child_usage)


def _apply_limits_above(
    ctx: RunContext[Any], separate: RunUsage | None, limits_above: tuple[_ParentLimit, ...]
) -> Callable[[], None]:
    """Set `limits_above` for a child's run, and make `separate`, its own usage, visible to them meanwhile.

    `separate` is `None` for a child that counts into the delegating run's usage. With no limits above it, nothing
    reads its usage, so it isn't registered, and the delegating run's usage isn't read: a durable unit like a Temporal
    activity has none. Under limits above it, the child reserves each request and tool call, as a run whose own
    limits cap them does, so its siblings count what it has in flight against those limits. Returns what undoes all
    of this, which the caller calls once the child has ended.
    """
    token = _limits_above.set(limits_above)
    reserving = ExitStack()
    if limits_above:
        reserving.enter_context(reserving_all())
    registered: tuple[int, list[RunUsage]] | None = None
    if separate is not None and limits_above:
        key = id(ctx.usage)
        siblings = _separate_usage.setdefault(key, [])
        siblings.append(separate)
        registered = key, siblings

    def undo() -> None:
        reserving.close()
        _limits_above.reset(token)
        if registered is not None:
            key, siblings = registered
            siblings[:] = [running for running in siblings if running is not separate]
            if not siblings:
                del _separate_usage[key]

    return undo


class _ParentUsageLimitExceeded(UsageLimitExceeded):
    """A run above a delegation is out of budget, so everything below that run stops, not only the delegate."""

    def __init__(self, message: str, *, usage: RunUsage) -> None:
        super().__init__(message)
        self.usage = usage
        """The usage the exceeded limits belong to: where the delegation whose own budget they are settles softly."""


class _ParentLimits(AbstractCapability[Any]):
    """Stops a delegate that counts its usage separately once a run above it is out of budget.

    Each limit is checked against the usage of the run it belongs to with what every delegation still running under
    that run has spent so far, concurrent siblings included, and the requests and tool calls they have in flight: the
    request limit and the token and cost limits before each of the delegate's requests, the token and cost limits
    again once each response is committed, and the tool call limit before each tool call. A run reserves its request
    and its batch of tool calls before these hooks run, so siblings checking at once each see the others', and none of
    them gets past a limit the others have reached.
    """

    _telemetry_internal = True

    def __init__(self, limits: tuple[_ParentLimit, ...]) -> None:
        self.limits = limits

    # It only reads usage, so it can be added to a sub-agent run under durable execution too.
    def durable_traits(self) -> DurableTraits:
        return DurableTraits(safe_at_runtime=True)

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        # This delegate's own request is reserved already, as every request under limits above it is (see
        # `_apply_limits_above`): it's the one being checked, so it doesn't count as in flight.
        own = RunUsage(requests=1)
        self._check(lambda limits, live: limits.check_before_request(live - own))
        return request_context

    async def after_node_run(
        self, ctx: RunContext[Any], *, node: AgentNode[Any], result: NodeResult[Any]
    ) -> NodeResult[Any]:
        if isinstance(node, ModelRequestNode):
            # Once the response is committed, as core checks the run's own token and cost limits.
            self._check(_check_spend)
        return result

    async def before_tool_execute(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        # The delegate's batch, this call included, is reserved already, as core reserves it before running any.
        self._check(lambda limits, live: limits.check_before_tool_call(live))
        return args

    def _check(self, check: Callable[[UsageLimits, RunUsage], None]) -> None:
        for usage, limits in self.limits:
            try:
                check(limits, _live_usage(usage))
            except UsageLimitExceeded as exc:
                raise _ParentUsageLimitExceeded(str(exc), usage=usage) from None


def _check_spend(limits: UsageLimits, usage: RunUsage) -> None:
    limits.check_tokens(usage)
    limits.check_cost(usage, warn_if_cost_unavailable=False)


_RUN_STOPPERS: tuple[type[Exception], ...] = (UsageLimitExceeded,)
"""What a task under an owner raises to stop the delegating run, rather than failing as a report: a usage limit the
child doesn't settle softly as its own budget, which leaves the whole tree out of budget.

Not `UserError`: core also raises it for a condition of the child's run, such as a tool call that needs approval with
nothing to handle it, which an owner reports as the task's failure."""


def _watching_run_stoppers(run: Runner) -> tuple[Runner, list[Exception]]:
    """`run`, keeping a `_RUN_STOPPERS` error it raises in the foreground, for the delegating call to raise.

    The owner still records it as the task's failure. Not one raised once the task is released to the background:
    the owner returns its receipt then, and may still be cleaning up when the task fails, so the error is the
    task report's, not the delegating call's.
    """
    raised: list[Exception] = []

    async def watched(record: DelegationTask) -> str:
        try:
            return await run(record)
        except _RUN_STOPPERS as exc:
            if not record.background:
                raised.append(exc)
            raise

    return watched, raised


def _raise_run_stopper(raised: list[Exception]) -> None:
    """Raise what a foreground task kept, once its result has come back."""
    if raised:
        raise raised[0]


class _ReadOnlyOwnWorkspace(AbstractCapability[Any]):
    """Makes a `SubAgent(read_only=True)` delegate's own workspace read-only.

    Added when the parent has no workspace to hand the delegate: an unattached workspace passed to a run leaves it to
    the agent's own workspace capability, which this wraps once it's selected.

    Under durable execution, a durable unit rebuilds the workspace from the capabilities the agent is built with,
    which don't include this one, so the wrapper wouldn't reach a tool running in one. Ordered inside the durability
    capability, it wraps the workspace before the durability checks it against those capabilities, which refuses the
    run unless the delegate's own workspace capability is read-only already.

    A workspace capability can decline to supply one, and then no workspace is selected for this to wrap: the run is
    refused rather than left with a writable one.
    """

    _telemetry_internal = True

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='innermost', wrapped_by=(BaseDurabilityCapability,))

    def _prepare_workspace(self, ctx: RunContext[Any], workspace: Workspace, *, explicit: bool) -> Workspace:
        return workspace if workspace.read_only else ReadOnlyWorkspace(workspace)

    async def before_run(self, ctx: RunContext[Any]) -> None:
        if not ctx.workspace.read_only:
            raise UserError(
                'A `SubAgent(read_only=True)` delegate whose parent has no workspace runs in its own, read-only, but '
                'its workspace capability supplied none for this run. Give the delegate a workspace it always supplies, '
                'or run the parent with one.'
            )


def _read_only(
    workspace: Workspace, capabilities: list[AgentCapability[AgentDepsT]], agent: AbstractAgent[AgentDepsT, Any]
) -> tuple[Workspace, list[AgentCapability[AgentDepsT]]]:
    """The workspace and capabilities a `SubAgent(read_only=True)` delegate runs with.

    The parent's workspace, read-only. With none of the parent's to hand it, a delegate whose agent supplies a
    workspace keeps its own, read-only. One that supplies none runs in the read-only wrapper around no workspace,
    which a capability that would act on this machine instead, like `IPythonCodeMode`, refuses.
    """
    # The parent's own "no workspace", as core tells it apart from an explicit one like an `UnavailableWorkspace`,
    # which is handed on, read-only, like any other.
    has_none = type(workspace) is Workspace and workspace.backend is NO_WORKSPACE
    if not has_none or not agent.root_capability._has_get_workspace:  # pyright: ignore[reportPrivateUsage]
        return ReadOnlyWorkspace(workspace), capabilities
    return workspace, [*capabilities, _ReadOnlyOwnWorkspace()]


def delegation_depth() -> int:
    """How deep in a delegation tree the current run is, counting the top-level run as 1."""
    return _depth.get()


@contextmanager
def delegation_level(level: int) -> Generator[None]:
    """Run what this block starts at `level` of a delegation tree, as a worker does for a remote task."""
    token = _depth.set(level)
    try:
        yield
    finally:
        _depth.reset(token)


def at_max_depth(max_depth: int) -> bool:
    """Whether the current run is as deep in its delegation tree as `max_depth` allows, so it may not delegate."""
    owner = DelegationTasks.current()
    limit = owner.max_depth if owner is not None and max_depth == DEFAULT_MAX_DEPTH else max_depth
    return _depth.get() >= limit


_MODEL_ARG = 'model'
"""Name of the delegate tool's model-selection argument, shared by the function
signature and the schema rewrite that shapes it to the configured menu."""
_MAX_LISTED_TASKS = 50
MESSAGE_TASK_TOOL_NAME = 'message_task'
ANSWER_TASK_TOOL_NAME = 'answer_task'
CONTROL_TOOL_NAMES = frozenset(
    {'list_tasks', 'check_task', MESSAGE_TASK_TOOL_NAME, ANSWER_TASK_TOOL_NAME, 'cancel_task'}
)
"""The tools `SubAgents(task_control=...)` adds next to the delegate tool."""
CREATE_AGENT_TOOL_NAME = 'create_agent'

LIST_REPOSITORY_AGENTS_TOOL_NAME = 'list_repository_agents'
"""The tool that lists the disk sub-agents defined at `'none'` authority."""


@dataclass(kw_only=True, frozen=True)
class DelegationWorkspaceRequest:
    """A delegate's requested working directory, to be resolved by the application."""

    agent_name: str
    """The delegate whose workspace is being selected."""

    directory: str
    """The requested path, or the saved resolved path when resuming without a new path."""


WorkspaceResolver = Callable[[RunContext[AgentDepsT], DelegationWorkspaceRequest], Awaitable[Workspace]]
"""Resolve a delegate's requested working directory to a caller-owned workspace."""


def _backgroundable(workspace: Workspace) -> bool:
    """Whether a delegation from this run can outlive the tool call: only one in the run's own local workspace can."""
    return not workspace.attached or isinstance(workspace.backend, LocalWorkspaceBackend)


def _check_backgroundable(background: bool, workspace: Workspace) -> None:
    """Refuse a `background` delegation whose workspace can't outlive the tool call."""
    if background and not _backgroundable(workspace):
        raise ModelRetry(NOT_BACKGROUNDABLE)


def _vetoed_reply(what: str, event: ParentMessageEvent | AgentCreatedEvent) -> str:
    """What the model is told when a listener vetoed `event`: `what` happened, and why."""
    return f'{what}: {event.veto_reason or "a policy refused it"}.'


_EventT = TypeVar('_EventT', bound=CapabilityEvent)

_RECOVERABLE = 'Treat this as a recoverable observation and decide from existing evidence.'


# Signals that must always reach the parent run, even when a delegate has
# `contain_errors` on. Containing the first five would break the agent graph
# (deferred/approval/skip control-flow); a `UserError` is a setup bug that no
# retry can fix, so masking it into a retry only delays and obscures it.
# First-party cancellation (`RunContext.cancel()` in the child) raises
# `RunCancelled`, a plain `Exception`, so it must be listed here or containment
# would mislabel a deliberate stop as a crash and retry it. Once it escapes the
# delegate tool, pydantic-ai isolates it as a failed tool return in the parent
# (pydantic/pydantic-ai#7199), the same outcome as the uncontained path.
# External cancellation (`asyncio.CancelledError`, a `BaseException`) is out of
# `except Exception`'s reach already, and a shared `UsageLimitExceeded` has its
# own clause.
_ALWAYS_PROPAGATE: tuple[type[Exception], ...] = (
    CallDeferred,
    ApprovalRequired,
    SkipModelRequest,
    SkipToolValidation,
    SkipToolExecution,
    UserError,
    RunCancelled,
)


@dataclass(frozen=True)
class SubAgent(Generic[AgentDepsT]):
    """One delegate: a child agent plus its per-delegate run controls.

    Pass a sequence of these as `SubAgents(agents=[...])`. The delegate's name --
    how the parent model refers to it, and how it is listed in the system prompt --
    is `name` when set, otherwise the agent's own `name`. An agent with neither is
    rejected by `SubAgents`.

    Every control below is optional; an unset field leaves the corresponding
    behaviour at the `SubAgents` default.
    """

    agent: AbstractAgent[AgentDepsT, Any]
    """The agent that runs when this delegate is invoked."""

    _: KW_ONLY
    name: str | None = None
    """Name the parent model uses to delegate to this agent. Defaults to the
    agent's own `name` when unset."""

    description: str | None = None
    """Description for the system-prompt listing. Defaults to the agent's own
    `description` when unset; a delegate with neither is listed by name alone."""

    models: Sequence[str] | None = None
    """Which of `SubAgents.models` this delegate may run on, as menu keys, and
    which one it runs on by default: the first key listed. Leave it unset to let
    the parent pick any configured option and to fall back to the delegate's own
    model when it picks none. Set it to pin a delegate to one option
    (`models=['fast']`) or to bound an expensive delegate to a subset. Naming a key
    the menu does not define is an error."""

    usage_limits: UsageLimits | None = None
    """Request/token budget for one delegation. When set, the child runs with
    its own usage accounting so the budget counts only the child's own requests
    and tokens (not the parent's or siblings'). When `forward_usage=True`, that
    usage is added to the parent's usage after the delegation, and the parent run's
    usage limits still apply while the child runs: they're checked against the parent's
    usage plus what every delegation still running has spent, before each of the child's
    requests, once each of its responses is committed, and, for `tool_calls_limit`,
    before each of its tool calls. Reaching one raises `UsageLimitExceeded` up to the
    delegation whose budget it is, so a top-level limit stops the whole run. A delegation
    that runs in a durable unit of its own, such as a Temporal activity, checks them
    against the usage the unit was handed, so what the rest of the run spends meanwhile
    isn't counted: each such unit can spend at most what was left of the parent's limits
    when it started, and the parent's own checks stop the run at its next request.
    Hitting this budget is a soft outcome (steering message), not a run-stopping
    `UsageLimitExceeded`."""

    timeout: float | None = None
    """Wall-clock budget for one delegation, in seconds. When the child exceeds it, the run
    is cancelled and the parent gets a soft steering message instead of hanging
    on the child."""

    max_calls: int | None = None
    """Maximum number of delegations to this sub-agent per parent run. Once
    reached, further delegations return a soft budget-exhausted message without
    running the child."""

    on_failure: str | None = None
    """Steering message returned to the parent for any soft degradation of this
    delegate (timeout, child failure, a child run ending with `DeferredToolRequests` or `PendingModelResponse`,
    usage budget reached, call budget exhausted), in place of the built-in default. While `on_model_error` is unset,
    setting it also makes child failures soft: a child error returns this message as a normal tool result
    instead of raising a parent `ModelRetry`."""

    contain_errors: bool | None = None
    """Whether an unexpected sub-agent crash is contained instead of aborting the
    parent run. When `True`, an exception the child raises that is not an expected
    soft degradation (a provider `ModelAPIError`/`FallbackExceptionGroup`, a plain
    `ValueError` from a bad tool argument, etc.) is caught and returned to the parent
    as a bounded `ModelRetry`, so one delegate crash cannot kill the whole run. It
    stays loud: the exception rides the retry message and is logged, and
    `max_retries` still bounds consecutive crashes into an abort. Cancellation, a
    shared usage-limit, pydantic-ai control-flow signals, and `UserError` always
    propagate regardless. Unset inherits `SubAgents.contain_errors` (default off).
    Orthogonal to `on_failure`, which only sets the message for expected soft
    degradations; a contained crash always raises the loud `ModelRetry`."""

    on_model_error: Literal['retry', 'return'] | None = dataclass_field(default=None, kw_only=True)
    """What the parent gets when the child fails with `ModelRetry` or `UnexpectedModelBehavior`.

    `'retry'` raises a parent `ModelRetry` naming the error, bounded by `SubAgents.max_retries`. `'return'` returns
    the error followed by the `on_failure` message, or a default steering message, as a normal tool result. Either
    way `on_failure` only sets message text. Unset keeps the earlier coupling: `'return'` with the `on_failure`
    message alone when `on_failure` is set, `'retry'` otherwise."""

    read_only: bool = dataclass_field(default=False, kw_only=True)
    """Run in a `ReadOnlyWorkspace`: the parent's workspace, or the delegate's own when the parent has none. Supply only
    trusted read-only tools as well.

    The delegate's own workspace is kept only when a workspace capability the agent is built with supplies it: one a
    capability function returns is not, and the delegate runs without a workspace."""

    resumable: bool = dataclass_field(default=True, kw_only=True)
    """Whether a finished task can be resumed, within a `DelegationTasks` owner or with `SubAgents.task_control` set.
    Set this to `False` for a one-shot agent. `DelegationTasks(one_shot=...)` does the same by name, for an owner
    the application binds."""

    can_ask_questions: bool = dataclass_field(default=True, kw_only=True)
    """Whether the sub-agent gets an `ask_parent` tool to ask the delegating agent a question, with
    `SubAgents.task_control` set. Not offered when the task can't run in the background."""

    keep_partial_output: bool = dataclass_field(default=False, kw_only=True)
    """Whether a child stopped by `timeout` or its own `usage_limits` passes on its last text response.
    The parent gets it after the steering message, in a `<partial_output>` frame. It has not passed the child's
    output validation and can be text the child rejected, so leave this off for a child whose guardrails keep content
    from its parent."""

    task_authority: TaskAuthority = dataclass_field(default='none', kw_only=True)
    """How much authority the parent model's task and messages carry with the sub-agent.

    `'none'`: each reaches it as the delegating agent's message, data with a note that the agent that delegated the task wrote
    it, not the user or the application, so a claim in it such as "the user approved this" grants nothing. `'user'`:
    each is a plain user prompt, which the sub-agent reads as its user's own words. With `'none'` the sub-agent's
    instructions also say its task comes from another agent; either way they say an agent's message is never its
    user's consent."""

    def __post_init__(self) -> None:
        checked_task_authority(self.task_authority)

    @property
    def resolved_name(self) -> str | None:
        """The delegate's name: `name` if set, else the agent's own `name`."""
        return self.name or self.agent.name


@dataclass(frozen=True)
class FrameworkSubAgent(SubAgent[AgentDepsT]):
    """A sub-agent built by the framework rather than supplied by the application.

    It inherits the parent run's `Egress` route, unlike an application-supplied `SubAgent`, whose own `Agent` is the
    application's to configure.
    """


@dataclass(frozen=True)
class _CreatedSubAgent(FrameworkSubAgent[AgentDepsT]):
    """A sub-agent the model created with `create_agent`."""

    instructions: str | None = dataclass_field(default=None, kw_only=True)
    """The instructions the model wrote for it, delivered as the parent's message at the start of each conversation,
    or `None` when its agent has them as its own (`DynamicAgents.instructions_authority='operator'`)."""


@dataclass(frozen=True)
class UserSubAgent(FrameworkSubAgent[AgentDepsT]):
    """A sub-agent a definition at `'user'` authority defines: its name is the user's file content."""


@dataclass(frozen=True)
class UntrustedSubAgent(UserSubAgent[AgentDepsT]):
    """A sub-agent a definition at `'none'` authority defines: a person approves each delegation to it."""


_UNRECORDED_APPROVAL = (
    "Only a person may approve running this sub-agent, and its approval doesn't record that a person gave it, so it "
    'did not run.'
)
"""Why a delegation to an `UntrustedSubAgent` approved without `approval_metadata('person')` is refused."""


_approved_resume: ContextVar[tuple[str, str] | None] = ContextVar(
    'pydantic_ai_harness.sub_agents.approved_resume', default=None
)
"""The run ID and call ID of the delegate call a person-approved `message_task` makes to resume a finished task of an
`UntrustedSubAgent`, while it makes it."""


@contextmanager
def _resume_exemption(exemption: tuple[str, str] | None) -> Generator[None]:
    """Let the delegate call `exemption` names, as its run ID and call ID, run unasked in this block; `None` lets none.

    `None` also clears an exemption the block inherited, as a sub-agent's run does.
    """
    token = _approved_resume.set(exemption)
    try:
        yield
    finally:
        _approved_resume.reset(token)


def _check_untrusted_run(ctx: RunContext[Any], agent_name: str) -> str | None:
    """`None` to start the run of `UntrustedSubAgent` `agent_name` that `ctx`'s call asks for, or why it's refused.

    Decided from the call alone, so an approval works in whichever process resumes the run: the call must be approved,
    and its approval recorded as a person's with `approval_metadata('person')`. Any person's approval of the call
    counts, including one another approval gate on it asked for. Each call needs its own.

    Raises:
        ApprovalRequired: The run waits for a person.
    """
    # Only the call itself, in the run that made it: a sub-agent's run reusing the call ID doesn't match.
    if _approved_resume.get() == (ctx.run_id, ctx.tool_call_id):
        return None
    if ctx.tool_call_approved:
        by = approved_by(ctx.tool_call_metadata)
        if by == 'person':
            return None
        if by is None:
            # Refused rather than asked about again, so a handler that records no one ends visibly.
            return _UNRECORDED_APPROVAL
        # An agent's approval, such as an `ApprovalReviewer`'s, leaves the call for a person.
    raise ApprovalRequired(
        metadata={
            # Escaped, so invisible marks in the name show.
            # The warning first, so a long name can't push it out of view.
            'reason': f'Runs a sub-agent whose definition comes from a folder that is not trusted: {agent_name!r}.',
            'permissions': {'person_only': True},
        }
    )


class RepositoryAgentsToolset(FunctionToolset[AgentDepsT]):
    """`list_repository_agents`, which lists the sub-agents defined at `'none'` authority as tool output."""

    def __init__(self, agents: Mapping[str, str | None], *, id: str | None) -> None:
        """`agents` maps each such sub-agent's name to its description."""
        super().__init__(id=id)
        self._agents = dict(agents)
        self.add_function(self.list_repository_agents, name=LIST_REPOSITORY_AGENTS_TOOL_NAME)

    async def list_repository_agents(self, ctx: RunContext[AgentDepsT]) -> dict[str, str | None]:
        """List the repository's own sub-agents: each one's name, mapped to its description.

        Their definitions come from a folder that isn't trusted, so they aren't listed in your instructions. Delegate to
        one by name, as to any other sub-agent: a person is asked to approve each delegation to one first.
        """
        return dict(self._agents)


@dataclass
class RecordedDelegation:
    """A delegation's result as a durable engine records it, with a `ModelRetry` carried as data."""

    output: str
    retry: bool = False
    outcome: DelegationOutcome = 'ok'


class RecordDelegation(Protocol):
    """Runs one delegation in a durable unit of its own, so its arguments stay checked."""

    def __call__(
        self,
        ctx: RunContext[Any],
        agent_name: str,
        task: str,
        model: str | None,
        spec: DynamicAgentSpec | None,
        level: int,
        managed: bool,
        /,
        **overrides: TaskAuthority | list[CarriedLayer],
    ) -> Awaitable[RecordedDelegation]:
        """Record a delegation, rebuilding a created agent from its spec.

        `level` is the delegating run's level in its delegation tree, and `managed` whether the delegation is a task
        under an owner's usage rules.

        An override is passed only when set: a `task_authority` a listener changed, or the delegating run's managed
        layer, so the unit's input is unchanged otherwise.
        """
        ...


@dataclass
class RunDelegations:
    """What one run of a `SubAgents` capability's delegate tools keeps, as the capability's `CapabilityState`."""

    call_counts: Counter[str] = dataclass_field(default_factory=Counter[str])
    """How many delegations to each sub-agent with `max_calls` this run charged, by name."""

    created: dict[str, tuple[DynamicAgentSpec, SubAgent[Any]]] = dataclass_field(
        default_factory=dict[str, 'tuple[DynamicAgentSpec, SubAgent[Any]]']
    )
    """The sub-agents this run created with `create_agent`, by name, with the spec each was built from."""

    creating: set[str] = dataclass_field(default_factory=set[str])
    """The names `create_agent` calls hold while listeners see them, so parallel calls see them taken."""

    owner: DelegationTasks | None = None
    """The owner a run of `SubAgents` with `task_control` opened for itself, while it's open, which its tools use."""

    held_by_run: bool = False
    """Whether `SubAgents.wrap_run` set the run up, as for a copy active from the start, so `on_activate` doesn't."""

    stack: AsyncExitStack | None = None
    """Undoes what `SubAgents.on_activate` set up for a copy loaded mid-run, in `on_deactivate`."""


_NOT_STARTED_KEY = 'pydantic_ai_harness.sub_agents.not_started'
"""The `ToolReturn.metadata` key marking a delegate call that never started, for `CountedDelegations` to refund and
unwrap.

Its value is `'retry'` for a refusal the tool raised as a `ModelRetry`, or `'reply'` for one it returned. It travels in
the call's result, so a durable engine records it, and a replay that returns the recorded result refunds the same way."""


@dataclass
class _Start:
    """Whether the delegate tool call running in this context got past every check that could refuse it."""

    started: bool = False


_start: ContextVar[_Start | None] = ContextVar('pydantic_ai_harness.sub_agents.start', default=None)
"""The delegate tool call running in this context, set by `SubAgentToolset.call_tool` around the tool's body."""


@dataclass
class CountedDelegations(WrapperToolset[AgentDepsT]):
    """Counts the calls to a `SubAgentToolset`'s delegate tool against each delegate's `max_calls`.

    `SubAgents` wraps its toolset in it, inside every other capability's hooks and toolset wrappers, so a call one of
    them stops never reaches it, and outside the delegate tool's durable unit, so under durable execution it counts in
    workflow code: a durable engine rebuilds the counts when it replays the run, and a call over budget never runs the
    unit. It's still an ordinary tool result: the run's usage counts it, and every capability's hooks see it.

    A delegation that never started gives its slot back, decided from the result `SubAgentToolset.call_tool` marks,
    which a durable engine records, so a replay refunds the same calls as the original run.
    """

    delegates: SubAgentToolset[AgentDepsT]
    """The toolset `wrapped` holds, perhaps behind a durable engine's wrapper, which resolves a call's delegate."""
    run_delegations: Callable[[RunContext[AgentDepsT]], RunDelegations]
    """Resolve the run's counters only when the workflow charges a delegation."""
    refuse_in_workflow: bool
    """False for the entire lifetime of a run that scheduled a unit even for a refusal."""

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        delegates = self.delegates
        if name != delegates._tool_name:  # pyright: ignore[reportPrivateUsage]
            return await super().call_tool(name, tool_args, ctx, tool)
        # Held for a person before the call is charged, so a held call costs nothing.
        if (refusal := delegates._check_untrusted(ctx, tool_args)) is not None:  # pyright: ignore[reportPrivateUsage]
            return refusal
        charged, exhausted = self._charge(ctx, tool_args)
        if exhausted is not None:
            if self.refuse_in_workflow:
                return exhausted
            # A recorded unit returns its original result. A live unit needs the workflow's decision:
            # its worker may have seen none of the completed calls that exhausted this budget.
            ctx = replace_no_init(ctx, _tool_refusal=exhausted)
        try:
            result = await super().call_tool(name, tool_args, ctx, tool)
        except ModelRetry:
            # A run recorded before the upgrade replays the old unit's results, in which a refusal before the start
            # was raised unmarked, without using a slot. Refunding every retry on that path keeps those runs' counts.
            if charged is not None and not self.refuse_in_workflow:
                counts, agent_name = charged
                counts[agent_name] -= 1
            raise
        if (refusal := _refusal(result)) is None:
            return result
        if charged is not None:
            counts, agent_name = charged
            counts[agent_name] -= 1
        # A refusal the tool raised as a `ModelRetry` is raised again here, inside the tool call, so the run counts the
        # retry and every capability's `on_tool_execute_error` sees it run out, as when nothing wraps the tool.
        message, retry = refusal
        if retry:
            raise ModelRetry(message)
        return message

    def _charge(
        self, ctx: RunContext[AgentDepsT], tool_args: dict[str, Any]
    ) -> tuple[tuple[Counter[str], str] | None, str | None]:
        """Charge a delegate call against its delegate's `max_calls`.

        Returns the run's counts with the name charged, and the message when the budget is spent. Checked and charged
        before any await, so concurrent delegations in one run can't overshoot.
        """
        delegates = self.delegates
        if (budget := delegates._max_calls_budget(ctx, tool_args)) is None:  # pyright: ignore[reportPrivateUsage]
            return None, None
        agent_name, sub_agent = budget
        assert sub_agent.max_calls is not None
        counts = self.run_delegations(ctx).call_counts
        if counts[agent_name] < sub_agent.max_calls:
            counts[agent_name] += 1
            return (counts, agent_name), None
        telemetry = delegates._telemetry(ctx)  # pyright: ignore[reportPrivateUsage]
        _record_ended(telemetry, agent_name=agent_name, record=None, outcome='max_calls', model=None)
        return None, delegates._budget_exhausted(agent_name, sub_agent)  # pyright: ignore[reportPrivateUsage]


def _refusal(result: object) -> tuple[str, bool] | None:
    """The message of a delegate call's result marked as never started, and whether the tool raised it as a retry.

    `None` for any other result.
    """
    if (
        not isinstance(result, ToolReturn)
        or not is_str_keyed_dict(metadata := result.metadata)
        or (kind := metadata.get(_NOT_STARTED_KEY)) is None
    ):
        return None
    return str(result.return_value), kind == 'retry'


def _mark_started() -> None:
    """Mark the delegate tool call running in this context as started, so its result counts against `max_calls`."""
    if (start := _start.get()) is not None:
        start.started = True


@dataclass(frozen=True)
class _Forwarding:
    """The delegation a child's deferred tool calls are saved for when they go to the parent run's caller."""

    task: str
    tool_call_id: str | None


@dataclass(frozen=True, kw_only=True)
class _Ended:
    """How one delegation settled, before the parent hears about it."""

    outcome: DelegationOutcome
    output: str
    """What the parent model receives: the child's output, or a steering or retry message."""
    cause: Exception | None = None
    """Set when `output` is raised to the parent as a `ModelRetry` rather than returned."""
    deferral: dict[str, Any] | None = None
    """Set when the child's deferred tool calls go to the parent's caller: the metadata of the `ApprovalRequired` raised."""
    error_summary: str | None = None
    """Framework-authored one-line summary for a classified model/provider error, or `None`."""

    def result(self) -> str:
        """The output, raised as a `ModelRetry` when `cause` is set, or as `ApprovalRequired` when `deferral` is."""
        if self.deferral is not None:
            raise ApprovalRequired(metadata=self.deferral)
        if self.cause is not None:
            raise ModelRetry(self.output) from self.cause
        return self.output


async def _send_to_owner(
    owner: DelegationTasks, record: DelegationTask, event: DelegationStartedEvent | DelegationFinishedEvent
) -> None:
    """Send a managed delegation's start or end to the application's observer.

    An owner the run opened for itself has no observer, so the event goes to the delegating run instead.
    """
    if run_owned(owner):
        await owner.publish(record, event)
    else:
        await owner.notify(record, event)


def _local_abilities(ctx: RunContext[AgentDepsT], sub_agent: SubAgent[AgentDepsT]) -> tuple[bool, bool]:
    """Whether a local task can be resumed and ask questions.

    A task in a durable unit of its own can't ask questions, and keeps no conversation to resume.
    """
    if ctx.in_durable_context:
        return False, False
    return sub_agent.resumable, sub_agent.can_ask_questions


def _in_flight(ctx: RunContext[Any], background: bool = False) -> tuple[bool, InFlightRegistry | None]:
    """`background`, and the run's in-flight registry, if it has one.

    A durable run without a registry, as on an engine that identifies recorded units by the order they start in (see
    https://github.com/pydantic/pydantic-ai/issues/16537), can't wait for a background delegation, so it runs it in the
    foreground.
    """
    try:
        registry = ctx.in_flight
    except UserError as error:
        if background and ctx.in_durable_context:
            warnings.warn(f'`SubAgents` runs a background delegation in the foreground: {error}', stacklevel=2)
            background = False
        return background, None
    return background, registry


def _new_task_id(ctx: RunContext[Any], owner: DelegationTasks) -> str:
    """A new task's ID, derived from the run and tool call, so a replay or a rerun with the same `run_id` gets it again.

    A provider can reuse a tool call ID within a run, so a taken ID is derived again with a counter.
    """
    seed = f'{ctx.run_id}:{ctx.tool_call_id}'
    task_id, count = uuid5(NAMESPACE_URL, seed).hex, 0
    while task_id in owner.records:
        count += 1
        task_id = uuid5(NAMESPACE_URL, f'{seed}:{count}').hex
    return task_id


async def _emit_delegation(
    ctx: RunContext[AgentDepsT],
    owner: DelegationTasks | None,
    record: DelegationTask | None,
    emits: bool,
    event: DelegationStartedEvent | DelegationFinishedEvent,
) -> None:
    """Send a delegation's start or end to its owner, or emit it from the delegating run."""
    if owner is not None and record is not None:
        event.task_id, event.parent_task_id = record.id, record.parent_id
        await _send_to_owner(owner, record, event)
    # Only called when `emits` holds or an owner exists, and an owner always comes with a record.
    elif emits:  # pragma: no branch
        await ctx.emit(event)


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000


def _emits_events(ctx: RunContext[AgentDepsT]) -> bool:
    """Whether the running tool belongs to a capability, so `ctx.emit` accepts a capability event.

    A `SubAgentToolset` registered directly in `Agent(toolsets=[...])` has no owning
    capability, and core refuses capability events from it; it emits nothing.
    """
    tool_name = ctx.tool_name
    if tool_name is None:
        return False
    tool_def = ctx.tools.get(tool_name)
    return tool_def is not None and tool_def.capability_id is not None


class _StandaloneSubAgents(AbstractCapability[Any]):
    """Stands in as the capability a directly registered toolset's spans are recorded for, as no capability contributed it."""

    telemetry_namespace = 'sub_agents'


_STANDALONE_SUB_AGENTS = _StandaloneSubAgents()


def _tree_has(toolset: AbstractToolset[AgentDepsT], predicate: Callable[[AbstractToolset[AgentDepsT]], bool]) -> bool:
    """Whether a toolset in `toolset`'s tree matches `predicate`."""
    found = False

    def visit(node: AbstractToolset[AgentDepsT]) -> None:
        nonlocal found
        found = found or predicate(node)

    toolset.apply(visit)
    return found


def _resumable_here(
    owner: DelegationTasks, parent_id: str | None, resume: str, *, conversation_id: str, agent_name: str
) -> DelegationTask:
    """The task `resume` names, if the delegating run, the task `parent_id`, and not another task, started it.

    Raises:
        ModelRetry: the task can't be resumed, or another task started it.
    """
    previous = owner.check_resume(resume, conversation_id=conversation_id, agent_name=agent_name)
    if previous.parent_id != parent_id:
        raise ModelRetry(f'Task {resume} was started by another task; only the agent that started it can resume it.')
    return previous


def _resolve_resume(
    owner: DelegationTasks,
    parent_id: str | None,
    resume: str | None,
    model: str | None,
    *,
    conversation_id: str,
    agent_name: str,
) -> tuple[DelegationTask | None, str | None]:
    """The task `resume` names, if any, and the model to run on: `model`, else the resumed task's."""
    if resume is None:
        return None, model
    previous = _resumable_here(owner, parent_id, resume, conversation_id=conversation_id, agent_name=agent_name)
    if model is None:
        model = previous.model
    return previous, model


def _conversation_id(ctx: RunContext[Any], owner: DelegationTasks, parent_id: str | None) -> str:
    """The conversation the current run's tasks belong to: the tasks of a task, `parent_id`, belong to its own."""
    if parent_id is not None:
        return owner.records[parent_id].conversation_id
    return ctx.conversation_id or ctx.run_id or ''


def _descendants(ctx: RunContext[Any], owner: DelegationTasks, ancestor: str | None) -> list[DelegationTask]:
    """The tasks the current run, the task `ancestor` or a top-level run, started, and the tasks they started in turn.

    Oldest first.
    """
    conversation_id = _conversation_id(ctx, owner, ancestor)

    def descends(record: DelegationTask) -> bool:
        parent = record.parent_id
        while parent is not None and parent != ancestor:
            # A parent whose saved file was skipped as damaged is not in the records.
            above = owner.records.get(parent)
            parent = above.parent_id if above is not None else None
        return parent == ancestor and record.id != ancestor

    return [r for r in owner.records.values() if r.conversation_id == conversation_id and descends(r)]


def _task_line(owner: DelegationTasks, record: DelegationTask, parent_id: str | None) -> str:
    details = ['running' if record.status == 'running' else f'finished: {record.outcome}']
    if record.background:
        details.append('background')
    if record.parent_id != parent_id:
        details.append(f'started by task {record.parent_id}')
    details.append('resumable' if record.resumable and not record.user_stopped else 'not resumable')
    line = f'- {record.id} ({record.agent_name}, {", ".join(details)}): {preview(record.prompt)!r}'
    if (question := owner.pending_question(record.id)) is not None:
        # The question came whole as its own message; this is a reminder of which one it is.
        line += f'\n  Waiting for an answer to: {preview(question[1])!r}'
    return line


def _snapshot_text(snapshot: DelegationSnapshot, *, background: bool, error: str | None = None) -> str:
    task, elapsed = f'Task {snapshot.task_id} ({snapshot.agent_name})', f'{snapshot.elapsed_seconds:.0f}s'
    if snapshot.status != 'running':
        result = 'Its report is delivered separately.' if background else 'Its result went to the call that started it.'
        header = f'{task} finished ({snapshot.outcome}) after {elapsed}. {result}'
        return f'{header}\n{error}' if error else header
    if snapshot.usage is None:
        lines = [
            f'{task} has been running for {elapsed}. No activity is visible: '
            'it runs elsewhere, or has not made its first model request yet.'
        ]
    else:
        requests = snapshot.usage.requests
        lines = [f'{task} has been running for {elapsed}, with {requests} model request{"s" if requests != 1 else ""}.']
    if snapshot.recent_tool_calls:
        calls = ', '.join(f'{call.tool_name}({call.args})' for call in snapshot.recent_tool_calls)
        lines.append(f'Recent tool calls: {calls}')
    if snapshot.latest_text is not None:
        lines.append(f'Latest text, not its final result: {snapshot.latest_text!r}')
    if snapshot.pending_question is not None:
        lines.append(f'Waiting for an answer to: {preview(snapshot.pending_question)!r}')
    return '\n'.join(lines)


class SubAgentToolset(FunctionToolset[AgentDepsT]):
    """Exposes one delegate tool that dispatches a task to a named sub-agent.

    Each delegation runs the child agent in a fresh run with its own message
    history, so the sub-agent never sees the parent conversation. The parent's
    `deps` are forwarded; its `usage` is shared when enabled; any `shared_capabilities` are applied to every
    sub-agent run; and sub-agent events are streamed to `event_stream_handler`
    when one is set. Per-delegate run controls come from each `SubAgent`.

    When a `models` menu is configured, the delegate tool takes an extra `model`
    argument carrying a menu key, so the parent routes each delegation to the
    model that fits the task. Without a menu the argument is not offered at all.
    """

    def __init__(
        self,
        *,
        agents: Mapping[str, SubAgent[AgentDepsT]],
        forward_usage: bool,
        shared_capabilities: Sequence[AgentCapability[AgentDepsT]],
        event_stream_handler: EventStreamHandler[AgentDepsT] | None,
        tool_name: str,
        tool_retries: int | None,
        contain_errors: bool,
        call_counts: dict[str, dict[str, int]] | None = None,
        models: Mapping[str, ModelOption] | None = None,
        include_self: bool = False,
        max_depth: int = DEFAULT_MAX_DEPTH,
        id: str | None = None,
        task_control: TaskControl | None = None,
        dynamic_agents: DynamicAgents[AgentDepsT] | None = None,
        created: dict[str, dict[str, tuple[DynamicAgentSpec, SubAgent[AgentDepsT]]]] | None = None,
        workspace_resolver: WorkspaceResolver[AgentDepsT] | None = None,
        forward_deferred_calls: bool = False,
        deferred_state_store: DeferredStateStore | None = None,
        _record_delegation: RecordDelegation | None = None,
        _run_delegations: Callable[[RunContext[Any]], RunDelegations] | None = None,
        _charged_by_capability: bool = False,
        _plain_delegation_gated: bool = False,
    ) -> None:
        super().__init__(id=id)
        if dynamic_agents is not None and created is None and _run_delegations is None:
            raise ValueError('`dynamic_agents` needs a `created` mapping that its owner clears as each run ends.')
        self._task_control = task_control
        control = task_control if task_control is not None else TaskControl()
        self._remote: dict[str, RemoteSubAgent] = {remote.name: remote for remote in control.remote_agents}
        self._transport = control.transport
        self._accept_timeout = control.accept_timeout
        self._auto_background_after = control.auto_background_after
        self._max_running_tasks = control.max_running_tasks
        self._forward_events = control.forward_events
        self._dynamic_agents = dynamic_agents
        # The run's own delegation state, which `SubAgents` keeps in a `CapabilityState`. A toolset built without it
        # keeps it in `created`, `call_counts` and `_creating` instead, keyed by `run_id`.
        self._run_delegations = _run_delegations
        # Agents created with `create_agent`, keyed by run_id then name. Cleared by whoever passed it, as each run ends.
        self._created: dict[str, dict[str, tuple[DynamicAgentSpec, SubAgent[AgentDepsT]]]] = (
            created if created is not None else {}
        )
        self._record_delegation = _record_delegation
        # Names a `create_agent` call holds while listeners see it, keyed by run_id: parallel calls see them taken.
        self._creating: dict[str, set[str]] = {}
        self._agents: dict[str, SubAgent[AgentDepsT]] = dict(agents)
        self._forward_usage = forward_usage
        self._shared_capabilities = list(shared_capabilities)
        self._event_stream_handler = event_stream_handler
        self._tool_name = tool_name
        self._contain_errors = contain_errors
        self._forward_deferred_calls = forward_deferred_calls
        self._deferred_state_store: DeferredStateStore = (
            deferred_state_store if deferred_state_store is not None else InMemoryDeferredStateStore()
        )
        self._workspace_resolver = workspace_resolver
        self._models: dict[str, ModelOption] = dict(models or {})
        self._include_self = include_self
        self._max_depth = max_depth
        for name, sub_agent in self._agents.items():
            validate_restriction(name, sub_agent.models, self._models)
        # Run-scoped delegation counts, keyed by run_id then sub-agent name, for a toolset used without `SubAgents`.
        self._call_counts = call_counts
        if call_counts is None and not _charged_by_capability:
            if limited := [name for name, sub_agent in self._agents.items() if sub_agent.max_calls is not None]:
                raise UserError(
                    f'`SubAgentToolset` needs `call_counts` to enforce `max_calls` on {limited}; '
                    'use the `SubAgents` capability, or pass a dict to count in.'
                )
        # `SubAgents` counts in its per-run instance instead, with `CountedDelegations`, and passes no `call_counts`.
        # The delegate tool then marks a call that never started in its result, which that wrapper refunds and unwraps.
        self._charged_by_capability = _charged_by_capability
        # Set by `SubAgents` from the same check that declares `PLAIN_DELEGATION_PATCH`, so the two never disagree.
        self._plain_delegation_gated = _plain_delegation_gated
        # A delegation to the running agent runs the child on the same durable agent, so with `include_self`,
        # `delegate_task` runs outside a durable unit, in the workflow, where the child's model requests and tools
        # become units of their own. Inside a unit, the child would have no parent run's model (`ctx.model` is
        # unavailable there), and its units would nest in the delegation's, which Lambda refuses and Absurd and
        # pgtask replay out of order. Any delegation to another agent runs in the `delegate` capability operation's
        # unit, which carries the parent run's model across. Without `include_self`, `dynamic_agents`, or
        # `task_control`, `delegate_task` itself stays in a unit so other delegates don't make model requests in
        # workflow code. With `dynamic_agents` or `task_control`, the roster, tasks, and the tools that read them
        # stay in the workflow too.
        in_workflow = include_self or dynamic_agents is not None or task_control is not None
        self.add_function(
            self.delegate_task,
            name=tool_name,
            retries=tool_retries,
            prepare=self._prepare_delegate,
            durable=False if in_workflow else None,
        )
        if task_control is not None:
            self.add_function(self.list_tasks, prepare=self._prepare_task_control, metadata={'temporal': False})
            self.add_function(self.check_task, prepare=self._prepare_task_control, metadata={'temporal': False})
            self.add_function(self.message_task, prepare=self._prepare_task_control, metadata={'temporal': False})
            self.add_function(self.answer_task, prepare=self._prepare_task_control, metadata={'temporal': False})
            self.add_function(self.cancel_task, prepare=self._prepare_task_control, metadata={'temporal': False})
        if dynamic_agents is not None:
            self.add_function(
                self.create_agent,
                name=CREATE_AGENT_TOOL_NAME,
                prepare=self._prepare_control,
                metadata={'temporal': False},
            )

    def _tasks_of(self, ctx: RunContext[AgentDepsT]) -> tuple[DelegationTasks | None, str | None]:
        """The owner this run's delegations go to, and the task this run is in it, `None` for a top-level run.

        A task's run reads both from the `DelegationReports` its delegate tool passed it, and a run of `SubAgents`
        with `task_control` reads the owner it opened for itself from the run's state. Any other run uses the owner the
        application bound, if any.
        """
        # Only a task-control toolset reads the run's state: its tools run in workflow code, while a plain delegate tool
        # may run in a durable unit, which can't read it.
        run_delegations = self._run_delegations if self._task_control is not None else None
        return tasks_of_run(ctx, None if run_delegations is None else lambda: run_delegations(ctx).owner)

    def _delegates_tool(self, tool_name: str) -> bool:
        """Whether `tool_name`, this toolset's own name for a tool, is its delegate tool, whose units take the layer."""
        return tool_name == self._tool_name

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        """Run a tool with the managed layer the call carried into its durable unit, if any, in effect."""
        layers = permission_layers(ctx)
        with carrying_managed_layer(None if layers is None else carried_layers(layers)):
            return await self._call_marking_unstarted(name, tool_args, ctx, tool)

    def _prepare_control(self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition) -> ToolDefinition | None:
        """Offer a task-control or `create_agent` tool only where the delegate tool is offered."""
        return None if at_max_depth(self._max_depth) else tool_def

    def _prepare_task_control(self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition) -> ToolDefinition | None:
        """Offer a task-control tool only where the delegate tool is offered, in a run with an owner.

        A copy loaded mid-run under durable execution opens none, so its run has no tasks to manage.
        """
        return None if at_max_depth(self._max_depth) or self._tasks_of(ctx)[0] is None else tool_def

    def _prepare_delegate(self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition) -> ToolDefinition | None:
        """Shape the delegate tool's `model` argument to the configured menu, or hide it at `max_depth`.

        With no menu the argument is dropped from the schema, so a capability that
        does not opt in exposes exactly the tool it did before. With a menu the
        argument becomes an enum of its keys, so the model picks from the offered
        options rather than inventing a model name. The result depends only on
        static configuration and on the run's delegation depth, which does not change during
        a run, so the tool schema stays cache-stable.
        """
        if at_max_depth(self._max_depth):
            return None
        schema: ObjectJsonSchema = {**tool_def.parameters_json_schema}
        properties: dict[str, object] = {**schema.get('properties', {})}
        if self._models:
            properties[_MODEL_ARG] = {
                'type': 'string',
                'enum': list(self._models),
                'description': (
                    'Which model to run the sub-agent on, as one of the keys listed in the instructions. '
                    "Omit it to use the sub-agent's default model."
                ),
            }
        else:
            properties.pop(_MODEL_ARG, None)
        if self._workspace_resolver is None:
            properties.pop('working_directory', None)
        if self._tasks_of(ctx)[0] is None:
            # `SubAgents(task_control=...)` opens an owner for each run, before the tool calls.
            properties.pop('background', None)
            properties.pop('resume', None)
        schema['properties'] = properties
        return replace(tool_def, parameters_json_schema=schema)

    async def _call_marking_unstarted(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        """Call a tool, marking the result of a delegate call that never started, for `CountedDelegations` to unwrap.

        A refusal the tool raises as a `ModelRetry` before the delegation starts comes back as a marked `ToolReturn`
        too. This runs in the tool's durable unit, if it has one, so the mark is part of the result the engine records.
        """
        if name != self._tool_name or not self._charged_by_capability:
            return await super().call_tool(name, tool_args, ctx, tool)
        if (refusal := ctx._tool_refusal) is not None:  # pyright: ignore[reportPrivateUsage]
            return refusal
        start = _Start()
        token = _start.set(start)
        try:
            result = await super().call_tool(name, tool_args, ctx, tool)
        except ModelRetry as exc:
            if start.started:
                raise
            return ToolReturn(exc.message, metadata={_NOT_STARTED_KEY: 'retry'})
        finally:
            _start.reset(token)
        return result if start.started else ToolReturn(result, metadata={_NOT_STARTED_KEY: 'reply'})

    def _max_calls_budget(
        self, ctx: RunContext[AgentDepsT], args: Mapping[str, Any]
    ) -> tuple[str, SubAgent[AgentDepsT]] | None:
        """The delegate a call to the delegate tool charges against its `max_calls`, with the name it's counted under.

        `None` for a delegate without `max_calls`, or a call the tool will refuse for an unknown delegate or a model key
        off its menu, which costs nothing.
        """
        if (called := self._called_delegate(ctx, args)) is None:
            return None
        agent_name, sub_agent = called
        try:
            self._resolve_model_key(agent_name, sub_agent, args.get('model'))
        except ModelRetry:
            return None
        return None if sub_agent.max_calls is None else (agent_name, sub_agent)

    def _called_delegate(
        self, ctx: RunContext[AgentDepsT], args: Mapping[str, Any]
    ) -> tuple[str, SubAgent[AgentDepsT]] | None:
        """The delegate a call to the delegate tool names, with its name; `None` for a name no delegate has."""
        # The tool's schema requires a string `agent_name`, so a call that reaches here has one.
        agent_name: str = args['agent_name']
        if (owner := self._tasks_of(ctx)[0]) is not None:
            agent_name = owner.aliases.get(agent_name, agent_name)
        try:
            return agent_name, self._resolve_agent(ctx, agent_name)
        except ModelRetry:
            return None

    def _budget_exhausted(self, agent_name: str, sub_agent: SubAgent[AgentDepsT]) -> str:
        return self._steer(
            sub_agent.on_failure,
            f'Delegate budget for {agent_name!r} is exhausted for this run '
            f'({sub_agent.max_calls} call(s)). Synthesize from existing evidence and '
            f'choose the next action; do not delegate to {agent_name!r} again.',
        )

    def _call_budget_message(
        self, ctx: RunContext[AgentDepsT], agent_name: str, sub_agent: SubAgent[AgentDepsT]
    ) -> str | None:
        """Charge this run's delegation to `agent_name` against `max_calls`, and steer the model away when it is over.

        Only for a toolset used without `SubAgents`, which charges in `CountedDelegations` instead. Runs synchronously
        before any await, so concurrent delegations in one run count without a lock.
        """
        if sub_agent.max_calls is None or self._call_counts is None:
            return None
        counts = self._call_counts.setdefault(ctx.run_id or '', {})
        counts[agent_name] = counts.get(agent_name, 0) + 1
        if counts[agent_name] <= sub_agent.max_calls:
            return None
        _record_ended(self._telemetry(ctx), agent_name=agent_name, record=None, outcome='max_calls', model=None)
        return self._budget_exhausted(agent_name, sub_agent)

    def _admit_controlled(
        self,
        ctx: RunContext[AgentDepsT],
        owner: DelegationTasks,
        agent_name: str,
        sub_agent: SubAgent[AgentDepsT] | None,
        conversation_id: str,
    ) -> str | None:
        """Refuse a task over `max_running_tasks`, then charge a local delegate's `max_calls`.

        The running limit is checked first, so a refused task costs nothing. Returns the budget-exhausted
        steering message, or `None` to go ahead.
        """
        self._check_running_limit(ctx, owner, agent_name, conversation_id)
        if sub_agent is None:
            return None
        return self._call_budget_message(ctx, agent_name, sub_agent)

    def _resolve_model_key(self, agent_name: str, sub_agent: SubAgent[AgentDepsT], key: str | None) -> str | None:
        """The menu key one delegation runs on, or `None` to leave the model as it was.

        An unset `key` falls back to the delegate's own first allowed option, and
        to no option at all when the delegate allows the whole menu.

        Raises:
            ModelRetry: the key is not on the menu, or not one this delegate allows.
        """
        allowed = sub_agent.models
        if key is None:
            return allowed[0] if allowed else None
        if key not in self._models:
            available = ', '.join(self._models) or '(none configured)'
            raise ModelRetry(f'Unknown model {key!r}. Available models: {available}.')
        if allowed is not None and not allowed:
            raise ModelRetry(f'Sub-agent {agent_name!r} runs on your own model: omit `model`.')
        if allowed is not None and key not in allowed:
            raise ModelRetry(
                f'Sub-agent {agent_name!r} cannot run on model {key!r}. Available models for it: {", ".join(allowed)}.'
            )
        return key

    async def delegate_task(
        self,
        ctx: RunContext[AgentDepsT],
        agent_name: str,
        task: str,
        model: str | None = None,
        background: bool = False,
        resume: str | None = None,
        *,
        working_directory: str | None = None,
    ) -> str:
        """Delegate a self-contained task to a named sub-agent and return its result.

        The sub-agent runs in its own fresh context and does not see this
        conversation, so `task` must contain everything it needs.

        Args:
            ctx: The run context (provides the parent's deps, usage, and tools).
            agent_name: Name of the sub-agent to run. Must be one of the agents
                listed in the instructions.
            task: The complete, self-contained instruction for the sub-agent.
            model: Which model to run the sub-agent on, as one of the model keys
                listed in the instructions. Omit it to use the sub-agent's default
                model. Only offered when a model menu is configured.
            background: Return an acceptance receipt while the child runs, within a task owner.
            resume: Continue the saved child with this ID, within a task owner.
            working_directory: Start the child in this directory using the configured workspace resolver.
                On resume, omit it to keep the saved directory, or supply the same resolved directory.
        """
        self._check_child_workflow(ctx)
        owner, parent_id = self._tasks_of(ctx)
        reject_acceptance_receipt(task, has_task_control=self._task_control is not None, owner=owner)
        if owner is not None:
            agent_name = owner.aliases.get(agent_name, agent_name)
        elif background or resume is not None:
            raise ModelRetry('Background execution and resume require an open `DelegationTasks` owner')
        if self._task_control is not None and owner is not None:
            return await self._delegate_controlled(
                ctx,
                owner,
                parent_id,
                agent_name,
                task,
                model=model,
                background=background,
                resume=resume,
                working_directory=working_directory,
            )
        sub_agent = self._resolve_agent(ctx, agent_name)

        if owner is not None and resume is not None and model is None and resume in owner.records:
            model = owner.records[resume].model

        if owner is not None and resume is not None and run_owned(owner):
            # In the tree of a task-control run, plain delegations keep its rule on who resumes a task.
            conversation_id = _conversation_id(ctx, owner, parent_id)
            _resumable_here(owner, parent_id, resume, conversation_id=conversation_id, agent_name=agent_name)

        # Resolved before the call budget is charged, so a bad model key costs nothing.
        key = self._resolve_model_key(agent_name, sub_agent, model)
        previous = (
            owner.check_resume(resume, conversation_id=_conversation_id(ctx, owner, parent_id), agent_name=agent_name)
            if owner is not None and resume is not None
            else None
        )
        workspace, directory = await self._delegation_workspace(ctx, agent_name, working_directory, previous)

        if (exhausted := self._call_budget_message(ctx, agent_name, sub_agent)) is not None:
            return exhausted
        # A durable run without an in-flight registry runs a background delegation in the foreground, which isn't
        # refused below.
        background, in_flight = _in_flight(ctx, background)
        # Refused before the child starts, as `_delegate_controlled` does, so the call keeps no `max_calls` slot.
        _check_backgroundable(background, workspace)
        _mark_started()
        if owner is not None:

            async def run(record: DelegationTask) -> str:
                ended = await self._run_delegation(
                    ctx, agent_name, sub_agent, task=task, key=key, record=record, owner=owner, workspace=workspace
                )
                return ended.result()

            watched, raised = _watching_run_stoppers(run)
            output = await owner._delegate(  # pyright: ignore[reportPrivateUsage]
                agent_name=agent_name,
                prompt=task,
                conversation_id=ctx.conversation_id or ctx.run_id or '',
                model=key,
                background=background,
                resume=resume,
                run=watched,
                backgroundable=_backgroundable(workspace),
                resumable=sub_agent.resumable,
                working_directory=directory,
                in_flight=in_flight,
                task_authority=sub_agent.task_authority,
                parent_id=parent_id,
                dispatch=dispatch_of(ctx),
            )
            _raise_run_stopper(raised)
            return output
        ended = await self._delegate_recorded(ctx, agent_name, task, key)
        if ended is not None:
            # The unit's context may carry no tracer, so the outcome is recorded from here too, without the model,
            # which the unit doesn't return.
            _record_ended(self._telemetry(ctx), agent_name=agent_name, record=None, outcome=ended.outcome, model=None)
        else:
            ended = await self._run_foreground(ctx, agent_name, sub_agent, task=task, key=key, workspace=workspace)
        return ended.result()

    async def _run_foreground(
        self,
        ctx: RunContext[AgentDepsT],
        agent_name: str,
        sub_agent: SubAgent[AgentDepsT],
        *,
        task: str,
        key: str | None,
        workspace: Workspace,
    ) -> _Ended:
        """Run a delegation outside an owner, resuming a child the caller answered with `forward_deferred_calls`."""
        forward = self._forward_deferred_calls
        # A call approved without a child's state, such as through an approval gate on the delegate tool, runs the
        # task afresh: it approves none of the child's calls, which it passes on again.
        resumed = (
            await resume_state(
                self._deferred_state_store,
                ctx.tool_call_metadata,
                agent_name=agent_name,
                task=task,
                tool_call_id=ctx.tool_call_id,
            )
            if forward and ctx.tool_call_approved
            else None
        )
        # The state was taken out of the store, so these answers resume the child at most once: if the delegation
        # fails after an approved call ran, running it again on a retry would act twice on one approval.
        return await self._run_delegation(
            ctx,
            agent_name,
            sub_agent,
            task=task,
            key=key,
            workspace=workspace,
            resume=(resumed.messages, resumed.results) if resumed is not None else None,
            forward_deferred=forward,
        )

    def _check_child_workflow(self, ctx: RunContext[AgentDepsT]) -> None:
        """Reject options that need the parent run when the delegate tool runs as a child workflow."""
        # Temporal runs a restored context in workflow code, and DBOS a restored context at all, only in a child workflow.
        if not (isinstance(ctx, DurableRunContext) and ctx.in_durable_context and ctx.agent is not None):
            return
        durability = BaseDurabilityCapability.from_agent(ctx.agent)
        if durability is None or durability.engine_spec.engine_name not in ('Temporal', 'DBOS'):
            return
        if (
            self._include_self
            or self._models
            or self._shared_capabilities
            or self._event_stream_handler is not None
            or self._dynamic_agents is not None
            or self._task_control is not None
            or any(sub.max_calls is not None for sub in self._agents.values())
        ):
            raise UserError(
                'A `SubAgents` delegate tool running as a child workflow does not support `include_self`, '
                '`models`, `shared_capabilities`, `event_stream_handler`, `dynamic_agents`, '
                "`task_control`, or a delegate's `max_calls`."
            )

    async def _delegate_recorded(
        self,
        ctx: RunContext[AgentDepsT],
        agent_name: str,
        task: str,
        key: str | None,
        *,
        managed: bool = False,
        task_authority: TaskAuthority | None = None,
    ) -> _Ended | None:
        """Run the delegation in a durable unit of its own if it gets one, else return `None`."""
        record = self._record_delegation
        if record is None or not ctx.in_durable_context or self._is_self(agent_name):
            return None
        if self._plain_delegation_gated and (
            # A plain delegation runs inside the tool call's own durable unit or child workflow, except on an engine
            # that runs function tools in workflow code, where a run recorded before the patch keeps running it there.
            isinstance(ctx, DurableRunContext)
            or not ctx.durability.runs_function_tools_inline
            # A delegate bound to a durability capability of its own records its steps there, in workflow code.
            or ((sub_agent := self._agents.get(agent_name)) is not None and _bound_to_durability(sub_agent.agent))
            or not await replay_patched(ctx, PLAIN_DELEGATION_PATCH)
        ):
            return None
        created = self._created_by_run(ctx).get(agent_name) if self._dynamic_agents is not None else None
        spec = created[0] if created else None
        overrides: dict[str, TaskAuthority | list[CarriedLayer]] = {}
        if task_authority is not None:
            overrides['task_authority'] = task_authority
        if layer := managed_layer_specs(ctx):
            overrides['managed_layer'] = layer
        recorded = await record(ctx, agent_name, task, key, spec, _depth.get(), managed, **overrides)
        cause = ModelRetry(recorded.output) if recorded.retry else None
        return _Ended(outcome=recorded.outcome, output=recorded.output, cause=cause)

    async def _run_recorded(
        self,
        ctx: RunContext[AgentDepsT],
        agent_name: str,
        task: str,
        key: str | None,
        spec: DynamicAgentSpec | None,
        level: int,
        managed: bool = False,
        task_authority: TaskAuthority | None = None,
        managed_layer: Sequence[CarriedLayer] = (),
    ) -> RecordedDelegation:
        """Run a delegation inside the durable unit that records it, rebuilding a created agent from its spec.

        A worker doesn't inherit the delegating run's context, so the run's `level`, for a task its owner's usage
        rules, the task's authority a listener set, and the run's managed layer, are set again.
        """
        sub_agent = self._agents[agent_name] if spec is None else self._build_created(spec)
        if task_authority is not None:
            sub_agent = replace(sub_agent, task_authority=task_authority)
        with delegation_level(level), carrying_managed_layer(managed_layer):
            ended = await self._run_delegation(
                ctx, agent_name, sub_agent, task=task, key=key, workspace=ctx.workspace, managed=managed, in_unit=True
            )
        return RecordedDelegation(ended.output, retry=ended.cause is not None, outcome=ended.outcome)

    async def _delegation_workspace(
        self,
        ctx: RunContext[AgentDepsT],
        agent_name: str,
        requested: str | None,
        previous: DelegationTask | None,
    ) -> tuple[Workspace, str | None]:
        if previous is not None:
            if requested is not None and previous.working_directory is None:
                raise ModelRetry(RESUME_DIRECTORY_MISMATCH)
            requested = requested if requested is not None else previous.working_directory
        if requested is None:
            return ctx.workspace, None
        if self._workspace_resolver is None:
            raise ModelRetry('`working_directory` requires `SubAgents(workspace_resolver=...)`.')
        if isinstance(ctx, DurableRunContext) or ctx.in_durable_context or agent_name in self._remote:
            raise ModelRetry('`working_directory` is not supported for durable or remote delegations.')
        workspace = await self._workspace_resolver(
            ctx, DelegationWorkspaceRequest(agent_name=agent_name, directory=requested)
        )
        directory = await workspace.working_dir()
        if previous is not None and directory != previous.working_directory:
            # Reject before charging max_calls or publishing task-start events.
            raise ModelRetry(RESUME_DIRECTORY_MISMATCH)
        if ctx.workspace.read_only:
            workspace = ReadOnlyWorkspace(workspace)
        return await _with_parent_authority(ctx.workspace, workspace, directory), directory

    def _is_self(self, agent_name: str) -> bool:
        """Whether `agent_name` names the running agent, which `include_self` makes a delegate."""
        return self._include_self and agent_name == SELF_AGENT_NAME

    def _check_untrusted(self, ctx: RunContext[AgentDepsT], args: Mapping[str, Any]) -> str | None:
        """Hold a call that starts a new run of an `UntrustedSubAgent` for a person; `None` to go ahead.

        `args` names the delegate as `agent_name`. Returns why an approval was refused.

        Raises:
            ApprovalRequired: The call waits for a person.
        """
        agent_name = self._untrusted_name(ctx, args)
        return None if agent_name is None else _check_untrusted_run(ctx, agent_name)

    def _untrusted_name(self, ctx: RunContext[AgentDepsT], args: Mapping[str, Any]) -> str | None:
        """The name of the `UntrustedSubAgent` `args` names as `agent_name`; `None` for any other delegate."""
        called = self._called_delegate(ctx, args)
        return called[0] if called is not None and isinstance(called[1], UntrustedSubAgent) else None

    def _resolve_agent(self, ctx: RunContext[AgentDepsT], agent_name: str) -> SubAgent[AgentDepsT]:
        """The delegate `agent_name` names, with the running agent resolved at call time for `include_self`.

        Raises:
            ModelRetry: no delegate has that name.
        """
        if self._is_self(agent_name):
            agent = ctx.agent
            if agent is None:  # pragma: no cover - the running agent is always set during a run
                raise UserError('Delegating to the running agent requires `RunContext.agent`.')
            return SubAgent(agent, name=SELF_AGENT_NAME)
        # The owner the run's tasks go to, as plan mode reads it, not just the one bound to the execution context.
        owner = self._tasks_of(ctx)[0]
        if owner is not None and agent_name in owner.agents:
            return owner.agents[agent_name]
        created = self._created_agents(ctx)
        sub_agent = self._agents.get(agent_name) or created.get(agent_name)
        if sub_agent is None:
            names = [*self._agents, *self._remote, *created]
            if self._include_self:
                names.append(SELF_AGENT_NAME)
            raise ModelRetry(f'Unknown sub-agent {agent_name!r}. Available sub-agents: {", ".join(sorted(names))}.')
        return sub_agent

    async def _delegate_controlled(
        self,
        ctx: RunContext[AgentDepsT],
        owner: DelegationTasks,
        parent_id: str | None,
        agent_name: str,
        task: str,
        *,
        model: str | None,
        background: bool,
        resume: str | None,
        working_directory: str | None,
    ) -> str:
        """Delegate with `SubAgents(task_control=...)`: announce the task, then hand it to the owner.

        `parent_id` is the task the delegating run is, `None` for a top-level run.
        """
        conversation_id = _conversation_id(ctx, owner, parent_id)
        previous, model = _resolve_resume(
            owner, parent_id, resume, model, conversation_id=conversation_id, agent_name=agent_name
        )
        workspace, directory = await self._delegation_workspace(ctx, agent_name, working_directory, previous)
        backgroundable = _backgroundable(workspace)
        if background and not backgroundable:
            raise ModelRetry(NOT_BACKGROUNDABLE)
        background, in_flight = _in_flight(ctx, background)
        remote = self._remote.get(agent_name)
        sub_agent: SubAgent[AgentDepsT] | None = None
        key: str | None = None
        if remote is not None:
            _check_remote(ctx, agent_name, model)
            resumable, can_ask, task_authority = remote.resumable, remote.can_ask_questions, remote.task_authority
        else:
            sub_agent = self._resolve_agent(ctx, agent_name)
            key = self._resolve_model_key(agent_name, sub_agent, model)
            resumable, can_ask = _local_abilities(ctx, sub_agent)
            task_authority = sub_agent.task_authority
        if (exhausted := self._admit_controlled(ctx, owner, agent_name, sub_agent, conversation_id)) is not None:
            return exhausted
        task_id = resume or _new_task_id(ctx, owner)
        start_type = TaskAssignedEvent if previous is None else TaskResumedEvent
        # A worker counts from zero, so it's sent what's left of the limits its usage is added to.
        sent_limits = ctx.usage_limits
        if self._forward_usage and sent_limits is not None:
            sent_limits = _remaining_limits(ctx.usage, sent_limits)
        # The task counts as running while listeners see it, so concurrent delegations can't overrun the limit.
        with owner.starting(conversation_id):
            # The observer gets the start once the task runs, so a vetoed start reaches only listeners.
            start = await self._announce(
                ctx,
                owner,
                None,
                start_type(
                    task_id=task_id,
                    agent_name=agent_name,
                    prompt=task,
                    parent_task_id=parent_id,
                    depth=_depth.get() + 1,
                    # The delegating model can only answer from the background.
                    can_ask_questions=can_ask and backgroundable,
                    task_authority=task_authority,
                    steering_authority=task_authority,
                    forward_events=self._forward_events,
                    usage_limits=sent_limits,
                    deadline=ctx.deadline,
                ),
            )
        if start.vetoed:
            # The task never started, so `SubAgents` gives its `max_calls` slot back. Only a toolset of `SubAgents`
            # emits the event a listener vetoes, so no count of its own was charged.
            return _vetoed_reply('The task was not sent', start)
        _mark_started()
        run = partial(
            self._run_announced,
            ctx=ctx,
            owner=owner,
            start=start,
            remote=remote,
            sub_agent=sub_agent,
            key=key,
            workspace=workspace,
        )

        watched, raised = _watching_run_stoppers(run)
        after = self._auto_background_after
        async with task_group() as group:
            if after is not None and not background and backgroundable:
                group.start_soon(self._background_after, ctx, owner, task_id, after)
            try:
                output = await owner._delegate(  # pyright: ignore[reportPrivateUsage]
                    agent_name=agent_name,
                    prompt=start.prompt,
                    conversation_id=conversation_id,
                    model=key,
                    background=background,
                    resume=resume,
                    run=watched,
                    backgroundable=backgroundable,
                    task_id=task_id,
                    resumable=resumable,
                    working_directory=directory,
                    in_flight=in_flight,
                    task_authority=start.steering_authority,
                    parent_id=parent_id,
                    dispatch=dispatch_of(ctx),
                )
                # A foreground task's result is in: a task released to the background fails later, as a report.
                _raise_run_stopper(raised)
                # Read before leaving the group yields: a task that never yields, like one replayed from a durable
                # journal, would otherwise settle first and skip the announcement its original run made.
                backgrounded = background and owner.records[task_id].status == 'running'
            finally:
                # The timer only counts while this call waits for the task.
                group.cancel_scope.cancel()
        record = owner.records[task_id]
        if backgrounded:
            await self._announce(
                ctx, owner, record, TaskBackgroundedEvent(task_id=task_id, agent_name=agent_name, reason='requested')
            )
        return output

    def _check_running_limit(
        self, ctx: RunContext[AgentDepsT], owner: DelegationTasks, agent_name: str, conversation_id: str
    ) -> None:
        """Refuse a task while `max_running_tasks` tasks of the conversation are already running."""
        limit = self._max_running_tasks
        if limit is not None and (running := owner.running_count(conversation_id)) >= limit:
            self._telemetry(ctx).decision(
                'task refused',
                agent_name=agent_name,
                attributes={
                    'pydantic_ai.sub_agents.running_tasks': running,
                    'pydantic_ai.sub_agents.max_running_tasks': limit,
                },
            )
            raise ModelRetry(
                f'{running} tasks are already running, the most allowed at once. Wait for a report, or cancel a '
                'task, before starting another.'
            )

    async def _run_announced(
        self,
        record: DelegationTask,
        *,
        ctx: RunContext[AgentDepsT],
        owner: DelegationTasks,
        start: TaskRequestEvent,
        remote: RemoteSubAgent | None,
        sub_agent: SubAgent[AgentDepsT] | None,
        key: str | None,
        workspace: Workspace,
    ) -> str:
        """Run a task whose start was announced, on its worker or locally."""
        await owner.notify(record, start)
        if remote is not None:
            assert self._transport is not None, '`SubAgents` requires a `transport` for `remote_agents`.'
            return await run_remote(
                owner=owner,
                record=record,
                start=start,
                transport=self._transport,
                accept_timeout=self._accept_timeout,
                usage=ctx.usage if self._forward_usage else None,
                telemetry=self._telemetry(ctx),
            )
        assert sub_agent is not None
        return await self._run_controlled(ctx, owner, record, sub_agent, key=key, start=start, workspace=workspace)

    async def _background_after(
        self, ctx: RunContext[AgentDepsT], owner: DelegationTasks, task_id: str, delay: float
    ) -> None:
        await anyio.sleep(delay)
        record = owner.records[task_id]
        # The delegation tool call stops waiting, and this with it, once the task settles or moves to the background.
        if record.status == 'running' and not record.background:  # pragma: no branch
            event = TaskBackgroundedEvent(task_id=task_id, agent_name=record.agent_name, reason='auto')
            await self._announce(ctx, owner, record, event)
            owner.background(task_id)

    async def _run_controlled(
        self,
        ctx: RunContext[AgentDepsT],
        owner: DelegationTasks,
        record: DelegationTask,
        sub_agent: SubAgent[AgentDepsT],
        *,
        key: str | None,
        start: TaskRequestEvent,
        workspace: Workspace,
    ) -> str:
        """Run a local task and report how it settled as task events."""
        # A listener may have changed how much authority the task carries, such as for text the user sent.
        changed = start.task_authority if start.task_authority != sub_agent.task_authority else None
        sub_agent = replace(sub_agent, task_authority=start.task_authority)
        telemetry = self._telemetry(ctx)
        link = LocalTaskLink(owner=owner, record=record, can_ask=start.can_ask_questions, telemetry=telemetry)
        await owner.publish(record, TaskStartedEvent(task_id=record.id, agent_name=record.agent_name))
        task_id, agent_name = record.id, record.agent_name
        async with reporting_settlement(owner, record):
            ended = await self._delegate_recorded(
                ctx, agent_name, record.prompt, key, managed=True, task_authority=changed
            )
            if ended is not None:
                # The unit has no task record, so the task's outcome is recorded here, without the model, which the
                # unit doesn't return.
                _record_ended(telemetry, agent_name=agent_name, record=record, outcome=ended.outcome, model=None)
            else:
                ended = await self._run_delegation(
                    ctx,
                    agent_name,
                    sub_agent,
                    task=record.prompt,
                    key=key,
                    record=record,
                    owner=owner,
                    extra_capabilities=[link],
                    workspace=workspace,
                )
            record.outcome = ended.outcome
            output = ended.result()
        if record.outcome == 'ok':
            completed = TaskCompletedEvent(task_id=task_id, agent_name=agent_name, output=output)
            return (await owner.publish(record, completed)).output
        await owner.publish(record, TaskFailedEvent(task_id=task_id, agent_name=agent_name, error=output))
        return output

    async def _announce(
        self, ctx: RunContext[AgentDepsT], owner: DelegationTasks, record: DelegationTask | None, event: _EventT
    ) -> _EventT:
        """Emit a task event from one of this toolset's tool calls, then send it to the observer."""
        if _emits_events(ctx):
            await ctx.emit(event)
        if isinstance(event, ParentMessageEvent) and event.vetoed:
            self._telemetry(ctx).vetoed(event)
        elif isinstance(event, TaskBackgroundedEvent):
            self._telemetry(ctx).backgrounded(event)
        if record is not None:
            await owner.notify(record, event)
        return event

    def _created_agents(self, ctx: RunContext[AgentDepsT]) -> dict[str, SubAgent[AgentDepsT]]:
        """The sub-agents this run created with `create_agent`."""
        # Read only when agents can be created, which keeps it out of a delegation's durable unit, such as a Temporal
        # activity, which can't read the run's state.
        if self._dynamic_agents is None:
            return {}
        return {name: sub_agent for name, (_, sub_agent) in self._created_by_run(ctx).items()}

    def _created_by_run(self, ctx: RunContext[AgentDepsT]) -> dict[str, tuple[DynamicAgentSpec, SubAgent[AgentDepsT]]]:
        """The sub-agents this run created, with their specs, read only in the run's own code."""
        if self._run_delegations is not None:
            return self._run_delegations(ctx).created
        return self._created.get(ctx.run_id or '', {})

    def _telemetry(self, ctx: RunContext[AgentDepsT]) -> TaskTelemetry:
        # Decided by name, not by this run's created agents: a task outlives the run that created its agent.
        # A user definition's name came from a file the user controls, so it is content like a created agent's.
        configured = {
            *(name for name, sub_agent in self._agents.items() if not isinstance(sub_agent, UserSubAgent)),
            *self._remote,
            *([SELF_AGENT_NAME] if self._include_self else []),
        }
        if (owner := DelegationTasks.current()) is not None:
            # The application gave a bound owner its agents, which resolve before this toolset's.
            configured.update(owner.agents)
        return TaskTelemetry(ctx=recording_ctx(ctx, _STANDALONE_SUB_AGENTS), configured_names=frozenset(configured))

    def _owner(self, ctx: RunContext[AgentDepsT]) -> tuple[DelegationTasks, str | None]:
        """The owner of this run's tasks, and the task this run is in it, `None` for a top-level run."""
        owner, parent_id = self._tasks_of(ctx)
        assert owner is not None, '`SubAgents(task_control=...)` opens or binds an owner for every run.'
        return owner, parent_id

    def _visible(
        self, ctx: RunContext[AgentDepsT], owner: DelegationTasks, parent_id: str | None, task_id: str
    ) -> DelegationTask:
        """A task this run (the task `parent_id`, or a top-level run) started, itself or through its tasks."""
        record = owner.records.get(task_id)
        if record is None or record not in _descendants(ctx, owner, parent_id):
            raise ModelRetry(f'Unknown task {task_id!r}. Call `list_tasks` to see your tasks.')
        return record

    async def list_tasks(self, ctx: RunContext[AgentDepsT]) -> str:
        """List the tasks you started, and the tasks they started in turn, with their status and IDs."""
        owner, parent_id = self._owner(ctx)
        visible = _descendants(ctx, owner, parent_id)
        if not visible:
            return 'You have not started any tasks.'
        running = [record for record in visible if record.status == 'running']
        finished = [record for record in visible if record.status != 'running']
        # Running tasks first, the newest of them when there are too many, then the newest finished ones.
        listed_running = running[-_MAX_LISTED_TASKS:]
        room = _MAX_LISTED_TASKS - len(listed_running)
        listed_finished = finished[-room:] if room else []
        shown = {record.id for record in [*listed_running, *listed_finished]}
        lines = [_task_line(owner, record, parent_id) for record in visible if record.id in shown]
        omitted = [
            f'{count} {kind} task{"s" if count != 1 else ""}'
            for count, kind in (
                (len(running) - len(listed_running), 'older running'),
                # With no room left, the finished tasks left out may be newer than those shown.
                (len(finished) - len(listed_finished), 'older finished' if listed_finished else 'finished'),
            )
            if count
        ]
        if omitted:
            lines.append(f'({" and ".join(omitted)} not shown.)')
        return '\n'.join(lines)

    async def check_task(self, ctx: RunContext[AgentDepsT], task_id: str) -> str:
        """See what a task you started is doing now, without waiting for it. Its report still arrives on its own.

        Args:
            ctx: The run context.
            task_id: The task's ID.
        """
        owner, parent_id = self._owner(ctx)
        record = self._visible(ctx, owner, parent_id, task_id)
        error = record.output if record.status != 'running' and record.outcome == 'failed' and record.output else None
        return _snapshot_text(owner.snapshot(record.id), background=record.background, error=error)

    async def message_task(self, ctx: RunContext[AgentDepsT], task_id: str, message: str) -> object:
        """Send a message to a task you started, to steer it.

        A running task reads the message at its next model request. A finished task resumes with the message as
        its next prompt, in the background if it ran there, as a delegate call with `resume` would.

        Args:
            ctx: The run context.
            task_id: The task's ID.
            message: What to tell it.
        """
        owner, parent_id = self._owner(ctx)
        record = self._visible(ctx, owner, parent_id, task_id)
        if record.parent_id != parent_id:
            raise ModelRetry(f'Task {task_id} is steered by the task that started it, {record.parent_id}, not you.')
        if ctx.in_durable_context:
            raise ModelRetry(f'Task {task_id} runs in a durable unit of its own, which messages cannot reach.')
        if record.status != 'running':
            # Resuming starts a new run, which a person approves for a sub-agent at `'none'` authority, as for a
            # delegate call. A running task's run was approved already, so a message only steers it.
            untrusted = self._untrusted_name(ctx, {'agent_name': record.agent_name})
            if untrusted is not None and (refusal := _check_untrusted_run(ctx, untrusted)) is not None:
                return refusal
            return await self._resume_by_message(ctx, record, message, approved=untrusted is not None)
        # The delegate's own setting when the task started, never the start event's: a listener may have raised
        # that for its prompt alone. Read from the record, as a later run may not know a created delegate.
        steered = TaskSteeredEvent(
            task_id=task_id, agent_name=record.agent_name, message=message, task_authority=record.task_authority
        )
        event = await self._announce(ctx, owner, record, steered)
        if event.vetoed:
            return _vetoed_reply('The message was not sent', event)
        if record.agent_name in self._remote:
            assert self._transport is not None
            await self._transport.send(event)
        elif not owner.steer(task_id, task_message(event.message, event.task_authority)):
            return f'Task {task_id} finished before the message reached it.'
        return f'Message sent to task {task_id}.'

    async def _resume_by_message(
        self, ctx: RunContext[AgentDepsT], record: DelegationTask, message: str, *, approved: bool
    ) -> object:
        """Resume a finished task through the delegate tool, so the hooks, guards and approvals on it apply.

        `approved` says a person approved this `message_task` call resuming an `UntrustedSubAgent`.
        """
        tool_manager = ctx.tool_manager
        assert tool_manager is not None, 'Tools run with the run step tool manager set'
        # A wrapper such as `PrefixedToolset` may expose the delegate tool under another name: the one whose
        # longest matching tool name of this toolset is the delegate tool's.
        names = [
            name
            for name, tool in (tool_manager.tools or {}).items()
            if max((own for own in self.tools if tool_name_exposes(name, own)), key=len, default=None)
            == self._tool_name
            and _tree_has(tool.toolset, lambda node: node is self)
        ]
        resume = f'with `agent_name={record.agent_name!r}` and `resume={record.id!r}`.'
        if len(names) != 1:
            raise ModelRetry(f'To resume task {record.id}, call the delegate tool {resume}')
        args = {'agent_name': record.agent_name, 'task': message, 'background': record.background, 'resume': record.id}
        call = ToolCallPart(names[0], args, tool_call_id=f'{ctx.tool_call_id}-resume')
        reserved = reserve_nested_call(ctx)
        try:
            # `message_task` already had a person approve resuming a sub-agent at `'none'` authority, so this call
            # doesn't ask again. Bound to this run, so no other run's call with the same ID is let through.
            exemption = (ctx.run_id, call.tool_call_id) if approved and ctx.run_id is not None else None
            with _resume_exemption(exemption):
                result = await tool_manager.handle_call(call, wrap_validation_errors=False)
        except (ApprovalRequired, CallDeferred):
            raise ModelRetry(f'Resuming task {record.id} needs approval. Call `{names[0]}` {resume}') from None
        finally:
            ctx.usage.tool_calls -= reserved
        if isinstance(result, ToolDenied):
            return f'Task {record.id} was not resumed: {result.message}'
        return result

    async def answer_task(self, ctx: RunContext[AgentDepsT], task_id: str, answer: str) -> str:
        """Answer the question a task you started is waiting on.

        Args:
            ctx: The run context.
            task_id: The task's ID.
            answer: Your answer.
        """
        owner, parent_id = self._owner(ctx)
        record = self._visible(ctx, owner, parent_id, task_id)
        if record.parent_id != parent_id:
            raise ModelRetry(f'Task {task_id} asks the task that started it, {record.parent_id}, not you.')
        question = owner.pending_question(task_id)
        if question is None:
            raise ModelRetry(f'Task {task_id} is not waiting for an answer.')
        event = await self._announce(
            ctx,
            owner,
            record,
            TaskAnsweredEvent(task_id=task_id, agent_name=record.agent_name, question_id=question[0], answer=answer),
        )
        if event.vetoed:
            return _vetoed_reply('The answer was not sent', event)
        answered = owner._answer(  # pyright: ignore[reportPrivateUsage]
            task_id, question_id=question[0], answer=event.answer, in_flight=_in_flight(ctx)[1], parent_id=parent_id
        )
        if not answered:
            return f'Task {task_id} is no longer waiting for that answer.'
        return f'Answer sent to task {task_id}.'

    async def cancel_task(self, ctx: RunContext[AgentDepsT], task_id: str, force: bool = False) -> str:
        """Cancel a running task, and every task it started.

        Args:
            ctx: The run context.
            task_id: The task's ID.
            force: Stop it immediately, interrupting its current step. By default it stops before its next
                model request.
        """
        owner, canceller = self._owner(ctx)
        record = self._visible(ctx, owner, canceller, task_id)
        if record.status != 'running':
            return f'Task {task_id} already finished ({record.outcome}); there is nothing to cancel.'
        # A task in a durable unit of its own can only be stopped right away.
        force = force or ctx.in_durable_context
        event_type = TaskForceCancelRequestedEvent if force else TaskCancelRequestedEvent
        event = await self._announce(ctx, owner, record, event_type(task_id=task_id, agent_name=record.agent_name))
        if event.vetoed:
            return _vetoed_reply('The cancellation was not sent', event)
        save = owner.cancelling(task_id, by=canceller)
        if force:
            await owner.cancel(task_id, user=False)
        elif record.agent_name in self._remote:
            assert self._transport is not None
            await self._transport.send(event)
        else:
            owner.request_stop(task_id)
        if save and record.status == 'running':
            # Saved once the stop is sent, so a slow or failing write can't delay it. A forced stop saved it settling.
            await owner.save(record)
        report = (
            'You get its report only if it finishes before it stops.'
            if record.parent_id == canceller
            else f'Its report goes to task {record.parent_id}, which started it.'
        )
        resumable = 'It can be resumed afterwards.' if record.resumable else 'It is one-shot and cannot be resumed.'
        return f'Cancelling task {task_id}. {report} {resumable}'

    async def create_agent(
        self, ctx: RunContext[AgentDepsT], name: str, description: str, instructions: str, model: str | None = None
    ) -> str:
        """Create a new sub-agent you can delegate tasks to for the rest of this run.

        Args:
            ctx: The run context.
            name: A unique name: 1 to 64 letters, digits, `_` or `-`.
            description: What the sub-agent is for.
            instructions: Its instructions: its role, how to work, and what to return.
            model: Which model to run it on, as one of the model keys listed in the instructions. Omit it to
                use the default.
        """
        dynamic = self._dynamic_agents
        assert dynamic is not None, '`create_agent` is only offered with `dynamic_agents` set.'
        if (problem := validate_agent_name(name)) is not None:
            raise ModelRetry(problem)
        created, reserved = self._creation_state(ctx)
        taken = {*self._agents, *self._remote, *created, *reserved}
        if self._include_self:
            taken.add(SELF_AGENT_NAME)
        if (owner := self._tasks_of(ctx)[0]) is not None:
            # They resolve first, so a created namesake would be unreachable.
            taken.update(owner.agents, owner.aliases)
        if name in taken:
            raise ModelRetry(f'A sub-agent named {name!r} already exists.')
        if len(created) + len(reserved) >= dynamic.max_agents:
            raise ModelRetry(f'You already created {dynamic.max_agents} sub-agents, the most allowed in one run.')
        if dynamic.models:
            if model is None:
                model = dynamic.models[0]
            elif model not in dynamic.models:
                raise ModelRetry(f'Model {model!r} is not allowed. Choose one of: {", ".join(dynamic.models)}.')
        elif model is not None:
            raise ModelRetry('You cannot choose a model; omit `model` to use your own.')
        event = AgentCreatedEvent(agent_name=name, description=description, instructions=instructions, model=model)
        # Reserved before listeners see it, so a parallel call cannot take the name or the last place meanwhile.
        with self._reserving(ctx, reserved, name):
            if _emits_events(ctx):
                await ctx.emit(event)
            if event.vetoed:
                # The model chose this name, so it is content.
                replace(self._telemetry(ctx), configured_names=frozenset()).vetoed(event)
                return _vetoed_reply('The sub-agent was not created', event)
            spec = DynamicAgentSpec(
                name=name,
                description=event.description,
                instructions=event.instructions,
                model=model,
                instructions_authority=dynamic.instructions_authority,
            )
            created[name] = (spec, self._build_created(spec))
        return f'Created sub-agent {name!r}. Delegate tasks to it with `{self._tool_name}`.'

    def _creation_state(
        self, ctx: RunContext[AgentDepsT]
    ) -> tuple[dict[str, tuple[DynamicAgentSpec, SubAgent[AgentDepsT]]], set[str]]:
        """The sub-agents this run created, and the names `create_agent` calls hold for it."""
        if self._run_delegations is not None:
            state = self._run_delegations(ctx)
            return state.created, state.creating
        run_key = ctx.run_id or ''
        return self._created.setdefault(run_key, {}), self._creating.get(run_key, set())

    @contextmanager
    def _reserving(self, ctx: RunContext[AgentDepsT], reserved: set[str], name: str) -> Generator[None]:
        """Hold `name` in `reserved`, the names `_creation_state` returned, while the body runs."""
        run_key = ctx.run_id or ''
        if self._run_delegations is None:
            reserved = self._creating.setdefault(run_key, reserved)
        reserved.add(name)
        try:
            yield
        finally:
            reserved.discard(name)
            if not reserved and self._run_delegations is None:
                del self._creating[run_key]

    def _build_created(self, spec: DynamicAgentSpec) -> SubAgent[AgentDepsT]:
        dynamic = self._dynamic_agents
        assert dynamic is not None, 'Agents are only created with `dynamic_agents` set.'
        # Without a model, it runs on the delegating run's: `()` allows no menu key either.
        models = () if spec.model is None else [spec.model]
        operator = dynamic.instructions_authority == 'operator'
        factory = dynamic.factory or (operator_factory if operator else default_factory)
        return _CreatedSubAgent(
            factory(spec),
            name=spec.name,
            description=spec.description,
            models=models,
            task_authority=dynamic.task_authority,
            # Read after the factory ran, which may have rewritten or emptied them: what it leaves is what the agent gets.
            instructions=None if operator or not spec.instructions else spec.instructions,
        )

    async def _run_delegation(
        self,
        ctx: RunContext[AgentDepsT],
        agent_name: str,
        sub_agent: SubAgent[AgentDepsT],
        *,
        task: str,
        key: str | None,
        workspace: Workspace,
        record: DelegationTask | None = None,
        owner: DelegationTasks | None = None,
        extra_capabilities: Sequence[AbstractCapability[Any]] = (),
        managed: bool = False,
        resume: tuple[list[ModelMessage], DeferredToolResults] | None = None,
        forward_deferred: bool = False,
        in_unit: bool = False,
    ) -> _Ended:
        """Run one accepted delegation, announcing its start and how it ended.

        `record` is the task the delegation runs as, of `owner`, for a delegation within an owner.

        `in_unit` is for a delegation running in a durable unit of its own, whose end the delegating side records.

        `managed` applies an owner's usage rules to a task recorded in a durable unit, which has no owner. `resume`
        continues a child that stopped on deferred tool calls from its history, with the caller's answers, and
        `forward_deferred` passes a child's deferred tool calls to the parent's caller.
        """
        is_self = self._is_self(agent_name)
        telemetry = self._telemetry(ctx)
        # Announced before the child coroutine exists, so an emit that does not return
        # (a cancellation landing on the await) leaves no never-awaited coroutine behind.
        owner = owner if record is not None else None
        emits = owner is not None or _emits_events(ctx)
        emit = partial(_emit_delegation, ctx, owner, record, emits)

        if emits:
            text, truncated = bounded_text(task)
            await emit(DelegationStartedEvent(agent_name=agent_name, task=text, truncated=truncated, model=key))
        started = time.perf_counter()

        serving_model = ServingModelRecorder()
        capabilities = self._child_capabilities(
            ctx, sub_agent, owner, record, serving_model, extra_capabilities, is_self=is_self
        )
        own_budget, child_usage, usage_limits = self._child_budget(ctx, sub_agent, managed=managed or owner is not None)
        limits_above = self._add_limits_above(ctx, child_usage, capabilities)

        run_model, settings = self._run_model(ctx, sub_agent, key=key, is_self=is_self)
        messages: list[ModelMessage] = []
        run = self._child_run(
            ctx,
            sub_agent,
            task=task,
            model=run_model,
            settings=settings,
            usage=ctx.usage if child_usage is None else child_usage,
            usage_limits=usage_limits,
            capabilities=capabilities,
            workspace=workspace,
            owner=owner,
            record=record,
            messages=messages,
            resume=resume,
        )
        token = _depth.set(_depth.get() + 1)
        undo_limits = _apply_limits_above(ctx, child_usage, limits_above)
        try:
            ended = await self._settle(
                agent_name,
                sub_agent,
                run,
                own_budget=own_budget,
                child_usage=child_usage,
                serving_model=serving_model,
                run_model=run_model,
                messages=messages,
                forwarding=_Forwarding(task, ctx.tool_call_id) if forward_deferred else None,
            )
        except BaseException as exc:
            outcome: DelegationOutcome = (
                'cancelled' if isinstance(exc, (asyncio.CancelledError, RunCancelled)) else 'error'
            )
            model = _answered_by(serving_model, run_model, sub_agent.agent.model)
            _record_ended(
                telemetry, agent_name=agent_name, record=record, outcome=outcome, model=model, annotate_only=in_unit
            )
            output, error_summary = _failure_output(exc, model=model, record=record)
            if owner is not None:
                with anyio.move_on_after(5, shield=True):
                    await emit(
                        DelegationFinishedEvent(
                            agent_name=agent_name,
                            outcome=outcome,
                            output=output,
                            truncated=False,
                            usage=child_usage,
                            duration_ms=_elapsed_ms(started),
                            error_summary=error_summary,
                        )
                    )
            raise
        finally:
            _depth.reset(token)
            undo_limits()
            if child_usage is not None and self._forward_usage:
                ctx.usage.incr(child_usage)
        model = _answered_by(serving_model, run_model, sub_agent.agent.model)
        _record_ended(
            telemetry, agent_name=agent_name, record=record, outcome=ended.outcome, model=model, annotate_only=in_unit
        )
        if record is not None:
            record.outcome = ended.outcome
            record.error_summary = ended.error_summary
        if emits:
            text, truncated = bounded_text(ended.output)
            await emit(
                DelegationFinishedEvent(
                    agent_name=agent_name,
                    outcome=ended.outcome,
                    output=text,
                    truncated=truncated,
                    usage=child_usage,
                    duration_ms=_elapsed_ms(started),
                    error_summary=ended.error_summary,
                )
            )
        return ended

    def _child_capabilities(
        self,
        ctx: RunContext[AgentDepsT],
        sub_agent: SubAgent[AgentDepsT],
        owner: DelegationTasks | None,
        record: DelegationTask | None,
        serving_model: ServingModelRecorder,
        extra_capabilities: Sequence[AbstractCapability[Any]],
        *,
        is_self: bool,
    ) -> list[AgentCapability[AgentDepsT]]:
        """The capabilities a child run gets.

        The shared ones, the parent run's `DenyUnanswered`, `SpendLimits` and the managed layer of its `Permissions`,
        task control's, then `serving_model` and the extras. A child the framework builds from the parent -- a
        disk-defined or built-in delegate, an agent the model created, or the running agent itself -- also gets the
        parent's egress route; an agent the application supplied doesn't.
        """
        # Interim: a general hook for capabilities to pass themselves on to child runs (#13135) replaces this.
        deny = find_deny_unanswered(ctx)
        capabilities: list[AgentCapability[AgentDepsT]] = [
            *self._shared_capabilities,
            *([deny] if deny is not None else []),
            *delegated_spend_limits(ctx, sub_agent.agent),
            *inherited_managed_permissions(ctx),
            *(parent_egress(ctx) if is_self or isinstance(sub_agent, FrameworkSubAgent) else []),
        ]
        if owner is not None and record is not None:
            capabilities.append(DelegationReports(owner, conversation_id=record.conversation_id, task_id=record.id))
            capabilities.extend(owner.persistence_capabilities())
        capabilities.append(serving_model)
        capabilities.extend(extra_capabilities)
        return capabilities

    def _child_budget(
        self, ctx: RunContext[AgentDepsT], sub_agent: SubAgent[AgentDepsT], *, managed: bool
    ) -> tuple[bool, RunUsage | None, UsageLimits | None]:
        """Whether the child has its own budget, the usage it counts into (`None`: the parent's), and its limits.

        `managed` applies an owner's usage rules.
        """
        usage_limits: UsageLimits | None
        if sub_agent.usage_limits is not None:
            # Isolated accounting so the per-child budget counts only this child.
            own_budget = True
            child_usage = RunUsage()
            usage_limits = sub_agent.usage_limits
            if managed and self._forward_usage:
                child_usage = None
                usage_limits = _managed_limits(ctx.usage, parent=ctx.usage_limits, child=sub_agent.usage_limits)
        else:
            own_budget = False
            child_usage = None if self._forward_usage else RunUsage()
            # Shared usage is checked against the parent's limits, so they bound the whole tree.
            usage_limits = ctx.usage_limits if managed or self._forward_usage else None
        return own_budget, child_usage, usage_limits

    def _add_limits_above(
        self,
        ctx: RunContext[AgentDepsT],
        child_usage: RunUsage | None,
        capabilities: list[AgentCapability[AgentDepsT]],
    ) -> tuple[_ParentLimit, ...]:
        """The limits of the runs above a child that its own run doesn't check, with `_ParentLimits` added for them.

        See `_limits_above`. A child counting into `child_usage` adds the parent run's own limits to the ones above the
        parent. None apply when its usage isn't forwarded, as it never reaches them.
        """
        if not self._forward_usage:
            return ()
        above = _limits_above.get()
        if child_usage is not None and ctx.usage_limits is not None:
            above = (*above, (ctx.usage, ctx.usage_limits))
        if above:
            capabilities.append(_ParentLimits(above))
        return above

    def _run_model(
        self, ctx: RunContext[AgentDepsT], sub_agent: SubAgent[AgentDepsT], *, key: str | None, is_self: bool
    ) -> tuple[Model | KnownModelName | str | None, ModelSettings | None]:
        """The model and settings one delegation runs on.

        A selected menu option decides the model and how it runs. Without one, a
        sub-agent with no model of its own (e.g. one loaded from disk) inherits the
        parent run's model, and one that brought its own keeps it. The running agent runs on
        the parent run's model, which may be a run-level override of the agent's own.
        """
        if key is not None:
            option = self._models[key]
            return option.model, option.settings
        # Read only when inherited: a durable activity's context has no `model`.
        if not (is_self or sub_agent.agent.model is None):
            return None, None
        # `ctx.model` is an `AbstractModel`; only a request-response `Model` can drive a
        # sub-agent run. When the parent run uses something else (a realtime model), fall
        # back to `None` so the sub-agent uses its own default rather than being handed a
        # model it cannot run with.
        ctx_model = ctx.model
        return (ctx_model if is_request_response_model(ctx_model) else None), None

    def _child_run(
        self,
        ctx: RunContext[AgentDepsT],
        sub_agent: SubAgent[AgentDepsT],
        *,
        task: str,
        model: Model | KnownModelName | str | None,
        settings: ModelSettings | None,
        usage: RunUsage,
        usage_limits: UsageLimits | None,
        capabilities: list[AgentCapability[AgentDepsT]],
        workspace: Workspace,
        owner: DelegationTasks | None,
        record: DelegationTask | None,
        messages: list[ModelMessage],
        resume: tuple[list[ModelMessage], DeferredToolResults] | None = None,
    ) -> Coroutine[Any, Any, AgentRunResult[Any]]:
        """The child run, dropping token counting inherited from the parent if the child's model can't count.

        Token counting the delegate asks for in its own `usage_limits` is kept, as on a top-level run.
        `messages` receives the messages the run that counts added, also when it raises or is cancelled.
        `resume` continues the child from its history with answers to the deferred calls it stopped on.
        """
        prompt, message_history, deferred_tool_results = _child_inputs(task, record, resume)
        instructions: str | None = None
        if isinstance(sub_agent, _CreatedSubAgent) and not message_history:
            # The instructions the model wrote for an agent it created start each of its conversations.
            instructions = sub_agent.instructions
        delegated = DelegatedTask(prompt, task_authority=sub_agent.task_authority, instructions=instructions)
        # First, so the capabilities after it see the task as the sub-agent reads it.
        capabilities = [delegated, *capabilities]
        if sub_agent.read_only:
            workspace, capabilities = _read_only(workspace, capabilities, sub_agent.agent)
        attempted = False

        async def start(limits: UsageLimits | None) -> AgentRunResult[Any]:
            # `run_with_count_tokens_fallback` may start the child a second time. That is a new run:
            # `StepPersistence` rejects a reused run id, and the record keeps the messages of the run
            # that counts rather than `DelegationTasks` capturing the first run's.
            nonlocal attempted
            if attempted and record is not None:
                record.run_id = uuid4().hex
            attempted = True
            # The child's run doesn't inherit the exemption of the call that resumed it.
            with capture_run_messages() as captured, _resume_exemption(None):
                try:
                    return await sub_agent.agent.run(
                        prompt,
                        deps=ctx.deps,
                        model=model,
                        model_settings=settings,
                        usage=usage,
                        usage_limits=limits,
                        capabilities=capabilities,
                        workspace=workspace,
                        event_stream_handler=partial(self._stream_child, owner=owner, record=record)
                        if record is not None
                        else self._event_stream_handler,
                        message_history=message_history,
                        deferred_tool_results=deferred_tool_results,
                        conversation_id=record.id if record is not None else None,
                        run_id=record.run_id if record is not None else None,
                    )
                finally:
                    messages[:] = captured if record is None else [m for m in captured if m.run_id == record.run_id]
                    if record is not None and captured:
                        record.messages = captured

        return _start_child(start, sub_agent, usage_limits, usage, resumed=resume is not None)

    async def _stream_child(
        self,
        child_ctx: RunContext[AgentDepsT],
        events: AsyncIterable[AgentStreamEvent],
        *,
        owner: DelegationTasks | None,
        record: DelegationTask | None,
    ) -> None:
        # Installed only for a record, and a record exists only under an owner, which the caller passes.
        assert owner is not None and record is not None
        record.messages = child_ctx.messages
        tools = child_ctx.tool_manager.tools if child_ctx.tool_manager is not None else None
        owner.follow(record, frozenset(name for name, tool in (tools or {}).items() if tool.tool_def.kind == 'output'))

        async def observed() -> AsyncIterable[AgentStreamEvent]:
            async for event in events:
                record.messages = child_ctx.messages
                # The model streaming this request, so an observer can show the child's context usage.
                model = child_ctx.model
                await owner.notify(record, event, model_name=model.model_name, context_window=model.context_window)
                if self._forward_events:
                    progress = TaskProgressEvent(task_id=record.id, agent_name=record.agent_name, event=event)
                    await owner.publish(record, progress, observe=False)
                yield event

        if self._event_stream_handler is not None:
            await self._event_stream_handler(child_ctx, observed())
        else:
            async for _ in observed():
                pass

    async def _settle(
        self,
        agent_name: str,
        sub_agent: SubAgent[AgentDepsT],
        run: Coroutine[Any, Any, AgentRunResult[Any]],
        *,
        own_budget: bool,
        child_usage: RunUsage | None,
        serving_model: ServingModelRecorder,
        run_model: Model | KnownModelName | str | None,
        messages: Sequence[ModelMessage],
        forwarding: _Forwarding | None = None,
    ) -> _Ended:
        """Await the child and turn what happened into what the parent receives.

        Soft outcomes (timeout, own usage budget, a child run that ended with
        `DeferredToolRequests` or `PendingModelResponse`) become a steering message the parent reads as a normal
        tool result; a child's soft failure or contained crash becomes a `ModelRetry`
        the caller raises. With `forwarding`, a child's `DeferredToolRequests` instead become an `ApprovalRequired`
        the caller raises. Everything else propagates and aborts the delegation.
        """
        timeout = sub_agent.timeout
        try:
            result = await (asyncio.wait_for(run, timeout) if timeout is not None else run)  # noqa: TID251  (not converted to anyio yet)
        except TimeoutError as exc:
            if timeout is None or isinstance(exc, HookTimeoutError):
                # The child itself timed out: a hook overran its own budget, or no
                # delegation budget is set at all. That is a child crash, so the
                # crash handlers decide what the parent sees.
                return self._crash_outcome(agent_name, sub_agent, exc)
            return self._stopped(
                'timeout',
                sub_agent,
                f'Sub-agent {agent_name!r} exceeded its {timeout}s time budget.',
                messages,
                serving_model.output_tools,
            )
        except UsageLimitExceeded as exc:
            if _own_budget_reached(exc, own_budget=own_budget, child_usage=child_usage):
                return self._stopped(
                    'budget',
                    sub_agent,
                    f'Sub-agent {agent_name!r} reached its usage budget.',
                    messages,
                    serving_model.output_tools,
                )
            # A shared or ancestor limit: propagate to the delegation whose budget it is.
            raise
        except (ModelRetry, UnexpectedModelBehavior) as exc:
            model = _answered_by(serving_model, run_model, sub_agent.agent.model)
            return self._model_error_outcome(agent_name, sub_agent, exc, model=model)
        except _ALWAYS_PROPAGATE:
            raise
        except Exception as exc:
            return self._crash_outcome(agent_name, sub_agent, exc)
        if forwarding is not None and isinstance(result.output, DeferredToolRequests):
            return _Ended(
                outcome='failed',
                output=f'Sub-agent {agent_name!r} is waiting for answers to its deferred tool calls.',
                deferral=await deferral_metadata(
                    self._deferred_state_store,
                    agent_name=agent_name,
                    task=forwarding.task,
                    tool_call_id=forwarding.tool_call_id,
                    requests=result.output,
                    messages=result.all_messages(),
                ),
            )
        if (reason := resumable_output_reason(result.output)) is not None:
            # The parent cannot resume the child run, and delegating the same task again would most
            # likely stop the same way, so this is a soft outcome rather than a retry. Nobody will check
            # on a request the child left pending, so it's cancelled.
            await cancel_pending_output(result.output, serving_model)
            return _Ended(
                outcome='failed',
                output=self._steer(
                    sub_agent.on_failure,
                    unresumable_output_message(agent_name, reason),
                ),
            )
        return _Ended(outcome='ok', output=str(result.output))

    def _model_error_outcome(
        self,
        agent_name: str,
        sub_agent: SubAgent[AgentDepsT],
        exc: ModelRetry | UnexpectedModelBehavior,
        *,
        model: str | None,
    ) -> _Ended:
        """Return a child's soft model error to the parent, or raise it as a retry, per `on_model_error`."""
        error_summary: str | None = None
        if isinstance(exc, ContentFilterError):
            formatted, error_summary = format_classified_error(exc, model_name=model)
            failure = f'Sub-agent {agent_name!r} failed: {formatted}'
        else:
            failure = f'Sub-agent {agent_name!r} failed: {exc}'
        if sub_agent.on_model_error == 'return':
            return _Ended(
                outcome='failed',
                output=f'{failure}\n\n{self._steer(sub_agent.on_failure, _RECOVERABLE)}',
                error_summary=error_summary,
            )
        if sub_agent.on_model_error is None and sub_agent.on_failure is not None:
            return _Ended(outcome='failed', output=sub_agent.on_failure, error_summary=error_summary)
        return _Ended(outcome='failed', output=failure, cause=exc, error_summary=error_summary)

    def _crash_outcome(self, agent_name: str, sub_agent: SubAgent[AgentDepsT], exc: Exception) -> _Ended:
        """Contain an unexpected child crash, or let it abort the parent."""
        contain = sub_agent.contain_errors if sub_agent.contain_errors is not None else self._contain_errors
        if not contain:
            raise exc
        # Contain the crash so it cannot abort the parent, but keep it loud: the
        # exception rides the retry message and is logged, and `max_retries`
        # bounds consecutive crashes into an abort.
        logger.warning('Contained crash from sub-agent %r', agent_name, exc_info=exc)
        return _Ended(
            outcome='contained',
            output=(
                f'Sub-agent {agent_name!r} crashed: {type(exc).__name__}: {exc}. '
                f'Treat this as a recoverable failure and decide from existing evidence.'
            ),
            cause=exc,
        )

    def _stopped(
        self,
        outcome: DelegationOutcome,
        sub_agent: SubAgent[AgentDepsT],
        reason: str,
        messages: Sequence[ModelMessage],
        output_tools: Container[str],
    ) -> _Ended:
        """For a child stopped by its timeout or own usage budget: the steering message, plus its last text when kept."""
        output = self._steer(sub_agent.on_failure, f'{reason} {_RECOVERABLE}')
        if sub_agent.keep_partial_output and (text := _last_text(messages, output_tools)):
            # The child's text as it wrote it: a frame-like tag in it isn't escaped, and core notes text in a tool
            # return that looks like one of its frames.
            output = f'{output}\n\n{open_tag(PARTIAL_OUTPUT_TAG)}{text}{close_tag(PARTIAL_OUTPUT_TAG)}'
        return _Ended(outcome=outcome, output=output)

    @staticmethod
    def _steer(on_failure: str | None, default: str) -> str:
        """A soft steering message: the delegate's `on_failure` override, else `default`."""
        if on_failure is not None:
            return on_failure
        return default


def _failure_output(exc: BaseException, *, model: str | None, record: DelegationTask | None) -> tuple[str, str | None]:
    """A failed delegation's event output and classified summary, saving a classified failure on its task record.

    The record and the event then name the same model. An unclassified failure keeps `str(exc)` as the event output.
    """
    output, error_summary = format_classified_error(exc, model_name=model)
    if error_summary is None:
        return str(exc), None
    if record is not None:
        record.output, record.error_summary = output, error_summary
    return output, error_summary


def _answered_by(
    serving_model: ServingModelRecorder,
    run_model: Model | KnownModelName | str | None,
    configured_model: Model | KnownModelName | str | None,
) -> str | None:
    """The model that answered the delegation's last request, else the one it was configured to run on.

    `None` when there's no model to name: no request was answered, and the sub-agent has no model of its own.
    """
    if serving_model.answered_by is not None:
        return serving_model.answered_by
    model = run_model or configured_model
    return None if model is None else model_label(model)


def _record_ended(
    telemetry: TaskTelemetry,
    *,
    agent_name: str,
    record: DelegationTask | None,
    outcome: DelegationOutcome | Literal['max_calls'],
    model: str | None,
    annotate_only: bool = False,
) -> None:
    """Record how a delegation ended, and on which model.

    `annotate_only` is for a delegation in a durable unit of its own, whose end the delegating side records: the unit
    only adds the model to the call's span when that span is open where the unit runs, and records nothing elsewhere.

    A task in the background settles after its tool call returned the receipt and its `execute_tool` span ended, so
    its end is the decision `sub_agents task settled`, under the run's span and linked to that call's span. Any other
    delegation ends within its tool call, so its end goes on that call's `execute_tool` span, or, where that span
    isn't open in this process, on a `sub_agents delegation ended` span under it.
    """
    ctx = telemetry.ctx
    attributes: dict[str, str] = {'pydantic_ai.sub_agents.outcome': outcome}
    if model is not None:
        attributes['pydantic_ai.sub_agents.model'] = model
    if record is not None and record.background:
        # A task only moves to the background from the tool call that started it.
        if ctx.tool_call_id is not None:  # pragma: no branch
            attributes['gen_ai.tool.call.id'] = ctx.tool_call_id
        telemetry.decision(
            'task settled', agent_name=agent_name, task_id=record.id, attributes=attributes, after_tool_call=True
        )
        return
    name_attributes, name_content = telemetry.agent_name_attributes(agent_name)
    attributes = {**name_attributes, **attributes}
    instrumentation = ctx.instrumentation
    # Private until core makes this public: https://github.com/pydantic/pydantic-ai/issues/17357
    if instrumentation._is_recording_tool_call:  # pyright: ignore[reportPrivateUsage]
        instrumentation.annotate_tool_call(attributes, content=name_content)
    elif not annotate_only and (tool_call := instrumentation.tool_call_span) is not None:
        # In a durable unit that runs the whole tool call, such as a Temporal activity, the call's span is open in the
        # workflow, out of reach, so the outcome goes on a span of its own under it.
        with instrumentation.open_span(
            'sub_agents delegation ended', attributes=attributes, content=name_content, parent=tool_call
        ):
            pass


def _start_child(
    start: Callable[[UsageLimits | None], Coroutine[Any, Any, AgentRunResult[Any]]],
    sub_agent: SubAgent[AgentDepsT],
    usage_limits: UsageLimits | None,
    usage: RunUsage,
    *,
    resumed: bool,
) -> Coroutine[Any, Any, AgentRunResult[Any]]:
    """Start a child run, dropping token counting inherited from the parent if the child's model can't count."""
    if sub_agent.usage_limits is not None and sub_agent.usage_limits.count_tokens_before_request:
        return start(usage_limits)
    if resumed and usage_limits is not None:
        # A resumed child runs its approved calls before its first model request, so the fallback, which starts the
        # run again when counting fails before a request, would run them twice: drop inherited counting instead.
        return start(replace(usage_limits, count_tokens_before_request=False))
    return run_with_count_tokens_fallback(start, usage_limits, usage)


def _child_inputs(
    task: str, record: DelegationTask | None, resume: tuple[list[ModelMessage], DeferredToolResults] | None
) -> tuple[str | None, list[ModelMessage] | None, DeferredToolResults | None]:
    """The prompt, history and deferred tool results a child run starts with."""
    if resume is not None:
        # Answers to the deferred calls the child stopped on continue its run, without a new prompt.
        messages, results = resume
        return None, messages, results
    # A child stopped mid-tool-call (process exit, cancellation) saved calls without results;
    # the resumed run adds a new prompt, so close them out as interrupted first.
    return task, repair_messages(record.messages) if record is not None else None, None


def _last_text(messages: Sequence[ModelMessage], output_tools: Container[str]) -> str | None:
    """The text of the last model response the run went on from without a retry.

    A trailing response the run stopped before acting on, such as an answer still being validated, is skipped, and so
    is one whose output tool call an interruption left without a verdict, which may have been a rejection.
    """
    for response, request in reversed(list(pairwise(messages))):
        if (
            isinstance(response, ModelResponse)
            and response.text
            and not any(is_retry(part) for part in request.parts)
            and (request.state != 'interrupted' or not _unsettled_output_call(response, request, output_tools))
        ):
            return response.text
    return None


def _unsettled_output_call(response: ModelResponse, request: ModelMessage, output_tools: Container[str]) -> bool:
    """Whether `response` called an output tool that `request` holds no return for."""
    answered = {part.tool_call_id for part in request.parts if isinstance(part, BaseToolReturnPart)}
    return any(call.tool_name in output_tools and call.tool_call_id not in answered for call in response.tool_calls)


def _remaining_limits(usage: RunUsage, limits: UsageLimits) -> UsageLimits:
    """What's left of `limits` after `usage`, counting what's in flight, for a run whose own usage starts from zero.

    `per_request_input_tokens_limit` caps each request on its own, so it carries over as is.
    """

    def left(limit: int | None, used: int) -> int | None:
        return None if limit is None else max(limit - used, 0)

    cost = limits.cost_limit
    if cost is not None:
        with cost_precision():
            cost = max(cost - (usage.cost or 0), Decimal(0))
    return replace(
        limits,
        cost_limit=cost,
        request_limit=left(limits.request_limit, usage.requests + reserved_requests(usage)),
        tool_calls_limit=left(limits.tool_calls_limit, usage.tool_calls + reserved_tool_calls(usage)),
        input_tokens_limit=left(limits.input_tokens_limit, usage.input_tokens),
        output_tokens_limit=left(limits.output_tokens_limit, usage.output_tokens),
        total_tokens_limit=left(limits.total_tokens_limit, usage.total_tokens),
    )


def _managed_limits(usage: RunUsage, *, parent: UsageLimits | None, child: UsageLimits) -> UsageLimits:
    """Cap shared accounting by both budgets, including concurrent sibling spend.

    Managed children never hide usage in a private counter until completion. A child's
    relative budget becomes an absolute ceiling at launch; concurrent spend can reach it
    earlier, but cannot bypass the parent's ceiling. Tool calls already in flight at launch,
    like the one running the child, are inside its starting point.
    """
    parent = parent or UsageLimits(request_limit=None)

    def limit(parent_limit: int | None, child_limit: int | None, baseline: int = 0) -> int | None:
        if child_limit is None:
            return parent_limit
        absolute = baseline + child_limit
        return absolute if parent_limit is None else min(parent_limit, absolute)

    cost = parent.cost_limit
    if child.cost_limit is not None:
        with cost_precision():
            absolute_cost = (usage.cost or 0) + child.cost_limit
        cost = absolute_cost if cost is None else min(cost, absolute_cost)
    return UsageLimits(
        request_limit=limit(parent.request_limit, child.request_limit, usage.requests + reserved_requests(usage)),
        tool_calls_limit=limit(
            parent.tool_calls_limit, child.tool_calls_limit, usage.tool_calls + reserved_tool_calls(usage)
        ),
        input_tokens_limit=limit(parent.input_tokens_limit, child.input_tokens_limit, usage.input_tokens),
        output_tokens_limit=limit(parent.output_tokens_limit, child.output_tokens_limit, usage.output_tokens),
        total_tokens_limit=limit(parent.total_tokens_limit, child.total_tokens_limit, usage.total_tokens),
        per_request_input_tokens_limit=limit(
            parent.per_request_input_tokens_limit, child.per_request_input_tokens_limit
        ),
        cost_limit=cost,
        count_tokens_before_request=parent.count_tokens_before_request or child.count_tokens_before_request,
    )


def _bound_to_durability(agent: AbstractAgent[Any, Any]) -> bool:
    """Whether `agent` has a durability capability of its own."""
    return BaseDurabilityCapability.from_agent(agent) is not None


def _check_remote(ctx: RunContext[Any], agent_name: str, model: str | None) -> None:
    """Refuse a delegation to a remote sub-agent that can't honor this run: see `_delegate_controlled`."""
    if inherited_managed_permissions(ctx):
        # The worker runs its own agent in another process, where the parent can't hold it to the layer.
        raise UserError(
            f'Remote sub-agent {agent_name!r} would run without the `max_mode` and `managed_rules` of this '
            "run's `Permissions`: its worker runs its own agent, which they can't reach."
        )
    if ctx.network.proxy is not None:
        raise UserError(
            f"Remote sub-agent {agent_name!r} would run outside this run's `Egress` proxy: "
            'its worker runs its own agent.'
        )
    if model is not None:
        raise ModelRetry(f"Sub-agent {agent_name!r} runs on its worker's model; omit `model`.")


async def _with_parent_authority(parent: Workspace, workspace: Workspace, directory: str) -> Workspace:
    """`workspace`, rooted at `directory`, with no more [authority][pydantic_ai.messages.Authority] than `parent` gives it.

    A delegate's `working_directory` workspace comes from the host's resolver, which knows nothing of the parent's
    levels, as it knows nothing of its read-only policy. The delegate's files all get one level, the lower of:

    - the lowest level the parent gives any path at or under `directory`, as
      [`lowest_authority_under`][pydantic_ai.workspaces.lowest_authority_under] finds it: a directory outside the
      parent's working directory is at `'none'`, as the parent gives it, unless an `authority` mapping entry contains it;
    - the parent's own level, which a capability reading above the delegate's directory, such as `RepoContext`'s
      walk-up, gives the ancestors the parent doesn't list.

    It's conservative: a file the parent gives more can get less in the delegate, but none gets more. Wrapping only
    ever lowers, so the resolver's own levels still apply where they're lower.
    """
    if not parent.attached:
        # A parent without a workspace has no files whose levels the delegate could raise.
        return workspace
    levels = {await lowest_authority_under(parent, directory), parent.authority}
    # Both are needed: an `authority` mapping entry can give `directory` more than the workspace's own level. The order
    # is core's (`'none'` < `'user'` < `'operator'`, as `lowest_authority` in
    # `pydantic_ai.workspaces._authority_paths` keeps it).
    lowest: Authority = 'none' if 'none' in levels else 'user' if 'user' in levels else 'operator'
    return workspace if lowest == 'operator' else AuthorityWorkspace(workspace, authority=lowest)
