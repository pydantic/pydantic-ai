"""Conversation state and run-scoped capability plugins."""

import logging
import os
import sqlite3
import subprocess
import sys
import threading
import weakref
from collections.abc import AsyncIterable, Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, AsyncExitStack, contextmanager, nullcontext, suppress
from contextvars import ContextVar
from copy import copy as shallow_copy
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from functools import partial
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar, cast
from uuid import uuid4

from anyio import Lock, get_cancelled_exc_class, move_on_after, to_thread

from pydantic_ai import (
    Agent,
    AgentModelSettings,
    AgentRunResult,
    AgentStreamEvent,
    CompactionRunResult,
    RunContext,
    capture_run_messages,
)
from pydantic_ai._context_size import context_tokens
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    Capability,
    CapabilityOrdering,
    CombinedCapability,
    DynamicCapability,
    LocalWorkspace,
    ModelFallback,
    ResolveModelId,
    ValidatedToolArgs,
    WindowsWorkspace,
    WrapperCapability,
    WrapToolExecuteHandler,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    Authority,
    BinaryContent,
    CompactionReason,
    DeferredToolRequestsEvent,
    DeferredToolResultsEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    UserContent,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestContext, ModelResolutionContext, infer_model
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.output import OutputSpec
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDefinition
from pydantic_ai.usage import UsageLimits
from pydantic_ai.workspaces import LocalWorkspaceBackend, WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness.shell import LLM_API_KEY_ENV_PATTERNS
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    RunRecord,
    SqliteStepStore,
    StepEvent,
    StepStore,
    ToolEffectRecord,
)
from pydantic_ai_harness.step_persistence.conversations import (
    ConversationSummary,
    SessionConflict,
    SqliteSessionStore,
    ensure_inactive,
)
from pydantic_ai_harness.sub_agents import DelegationReports, DelegationTasks
from pydantic_ai_harness.wrap_up_at_limits import WrapUpAtLimits
from pydantic_ai_pax.config import DEFAULT_UNTRUSTED_PATHS
from pydantic_ai_pax.models.context_window import ContextWindowModel
from pydantic_ai_pax.plugins import ConversationChanged, ConversationDeleted, ConversationDeletedReason
from pydantic_ai_pax.runtime.auxiliary_usage import (
    AuxiliaryUsage,
    AuxiliaryUsageStore,
    has_recorded_usage,
    is_lock_error,
    merge_auxiliary_usage,
    usage_from_messages,
)
from pydantic_ai_pax.runtime.capability_guard import CapabilitySetupError, raised_here, setup_errors
from pydantic_ai_pax.runtime.memory import release_freed_memory_soon
from pydantic_ai_pax.runtime.monty_cells import MONTY_CELL, MontyCell
from pydantic_ai_pax.runtime.pending_deferred import (
    PendingDeferred,
    PendingDeferredStore,
    pending_notice,
    unanswered_deferred_results,
)
from pydantic_ai_pax.runtime.processes import git_executable
from pydantic_ai_pax.runtime.project_identity import ProjectIdentity, git_checkout, project_identity
from pydantic_ai_pax.runtime.project_instructions import ProjectInstructions
from pydantic_ai_pax.runtime.repl_state import ReplStates
from pydantic_ai_pax.runtime.task_prompts import TASK_PROMPT, TaskPrompt
from pydantic_ai_pax.runtime.workspace_trust import (
    WorkspaceTrust,
    folder_pax_picked,
    local_workspace_roots,
    registered_capabilities,
    registered_local_workspaces,
    works_in,
)
from pydantic_ai_pax.ui import telemetry

DepsT = TypeVar('DepsT')
OutputT = TypeVar('OutputT')

STEERING = 'clai2_steering'
"""Request metadata marking the user's steering message, so a UI can tell it from input a capability enqueues."""
_CURRENT_SESSION_ID: ContextVar[str | None] = ContextVar('pax_session_id', default=None)


def current_session_id() -> str | None:
    """The saved conversation running in this task, including a background fork."""
    return _CURRENT_SESSION_ID.get()


@contextmanager
def session_context(session_id: str) -> Generator[None]:
    """Keep a saved conversation current through its run and shell lifecycle events."""
    token = _CURRENT_SESSION_ID.set(session_id)
    try:
        yield
    finally:
        _CURRENT_SESSION_ID.reset(token)


_FOLDER_AUTHORITY: ContextVar[tuple[str, Authority, dict[str, Authority]] | None] = ContextVar(
    'pax_folder_authority', default=None
)
"""The running session's folder (`Session.workspace`), the `authority` its `LocalWorkspace` gives its files, and the
absolute paths its `untrusted_paths_authority` lowers."""
_TASK_MODELS: ContextVar[AsyncExitStack | None] = ContextVar('pax_task_models', default=None)
"""The models a task prompt resolves, closed once it and the tasks running when it ends have settled."""


async def folder_authority(directory: str | Path) -> Authority:
    """The `authority` the running session gives the files in `directory`, when `directory` is the session's folder.

    `'operator'` for any other directory, a subfolder included, and outside a session's run.
    """
    if (folder := _FOLDER_AUTHORITY.get()) is None:
        return 'operator'
    session_folder, authority, _ = folder
    resolved = await to_thread.run_sync(Path(directory).resolve)
    return authority if str(resolved) == session_folder else 'operator'


def set_folder_authority(folder: str, authority: Authority, path_authority: Mapping[str, Authority] | None) -> None:
    """Make `folder`, its `authority` and the paths its `path_authority` lowers the running session's folder."""
    root = Path(folder)
    lowered: dict[str, Authority] = {
        str(root / path): level for path, level in (path_authority or {}).items() if level == 'none'
    }
    _FOLDER_AUTHORITY.set((folder, authority, lowered))


def folder_lowered_paths() -> dict[str, Authority]:
    """The absolute paths the running session's folder lowers, such as `workspace.untrusted_paths`; empty outside a run."""
    folder = _FOLDER_AUTHORITY.get()
    return {} if folder is None else folder[2]


def run_folder_authority() -> Authority:
    """The `authority` the running session gives its folder's files; `'operator'` outside a session's run.

    For a workspace made from the session's folder, such as a `/workspace` copy of it, which takes the folder's trust.
    """
    folder = _FOLDER_AUTHORITY.get()
    return 'operator' if folder is None else folder[1]


class SessionStepStore(SqliteStepStore):
    """Step records in `sessions.db`, where a write another process keeps locked out is skipped, not raised.

    Every Pax on the machine writes to the one `sessions.db`, and SQLite lets one of them write at a time.
    Step records are a recovery aid beside the saved conversation, which stays the record of the turn,
    so a run, event, checkpoint or tool effect still locked out after the store's busy timeout is logged
    and dropped rather than failing the tool call or the turn. Resume then uses an earlier checkpoint.
    """

    async def register_run(self, record: RunRecord) -> None:
        await _unless_locked('run', super().register_run(record))

    async def append_event(self, event: StepEvent) -> None:
        await _unless_locked('step event', super().append_event(event))

    async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
        await _unless_locked('step checkpoint', super().save_snapshot(snapshot))

    async def record_tool_effect(self, record: ToolEffectRecord) -> None:
        await _unless_locked('tool effect', super().record_tool_effect(record))


async def _unless_locked(
    kind: Literal['run', 'step event', 'step checkpoint', 'tool effect'], write: Awaitable[None]
) -> None:
    try:
        await write
    except sqlite3.OperationalError as exc:
        if not is_lock_error(exc):
            raise
        # Below `WARNING`, so mid-turn `logging` does not fall back to printing it over the live display.
        logging.getLogger(__name__).info('Skipped saving a %s: %s', kind, exc)


def step_store(conversations: SqliteSessionStore) -> SessionStepStore:
    """Where runs over `conversations`, delegated tasks' included, capture their steps."""
    return SessionStepStore(database=conversations.database, max_snapshots_per_run=8)


FamilyDefaults = Callable[[str], ModelSettings | None]
"""Pax's family default settings for a model, given its name."""


def supports_local_workspace() -> bool:
    """Whether Pax can give runs a `LocalWorkspace` on this platform; on Windows, it gives them a `WindowsWorkspace`."""
    return sys.platform != 'win32'


def local_workspace_provider() -> str:
    """The `WorkspaceRef.provider` of the folder workspace Pax gives runs on this platform."""
    return 'local' if supports_local_workspace() else 'windows'


class _PendingCheckpointGate(AbstractCapability[DepsT]):
    """Fail-closed gate: a restored call never executes while its checkpoint row survives.

    Core executes inline-approved deferred calls immediately after `on_inline_deferred` fires, inside
    `DeferredToolResultsEvent` handling and before that event reaches Pax's stream observer, so the
    strict checkpoint delete cannot live in the observer. The delete runs at `wrap_tool_execute`,
    immediately before the approved call's handler: after approval, before execution. A lock error
    propagates and no call runs. Keyed on the restored call IDs, so a fresh approval in the same run
    is never gated.

    Concurrent restored calls serialize on a lock: the first deletes inside it, the rest wait, so a
    second call can never run its handler while the delete is still in flight. One that defers or fails
    validation leaves the gate armed for the retry; one that succeeds disarms it.
    """

    def __init__(self, delete_checkpoint: Callable[[], Awaitable[None]], call_ids: frozenset[str]) -> None:
        self._delete_checkpoint = delete_checkpoint
        self._call_ids = call_ids
        self._deleting_lock = Lock()
        self._deleted = False

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost')

    async def wrap_tool_execute(
        self,
        ctx: RunContext[DepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        if not self._call_ids or self._deleted or call.tool_call_id not in self._call_ids:
            return await handler(args)
        async with self._deleting_lock:
            if not self._deleted:
                await self._delete_checkpoint()
                # Delete committed: disarm regardless of handler outcome. A deferral/validation failure
                # here means the call did not run, but the row is already gone (barrier awaited above,
                # which also cleared `_pending_checkpoint`), so cancel/settle are no-ops and nothing
                # resurrects the row. The retry path re-checkpoints on its own
                # `DeferredToolRequestsEvent` if it pauses again.
                self._deleted = True
        return await handler(args)


@dataclass
class _GateAroundGroup(WrapperCapability[DepsT]):
    """Gate a sole `CombinedCapability` group without flattening it (#16708).

    A second run-level sibling would make core flatten the group and discard its overrides
    (incl. `get_workspace`). Wrapping it keeps the group intact; `wrap_tool_execute` runs the
    gate's checkpoint-delete barrier first, then delegates through the wrapped group's hooks
    (ToolBudgets etc.) around the downstream handler.
    """

    gate: _PendingCheckpointGate[DepsT]

    async def wrap_tool_execute(
        self,
        ctx: RunContext[DepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        async def gated(args: ValidatedToolArgs) -> Any:
            # After the checkpoint-delete barrier inside `handler` completes its await, run the wrapped
            # group's hooks around the downstream handler. Composing the wrapped hook outside the
            # gate would run group execution hooks before the strict delete commits.
            return await self.wrapped.wrap_tool_execute(ctx, call=call, tool_def=tool_def, args=args, handler=handler)

        return await self.gate.wrap_tool_execute(ctx, call=call, tool_def=tool_def, args=args, handler=gated)


@dataclass
class _FallbackWrapUp(WrapUpAtLimits[DepsT]):
    """Pax's run-level `WrapUpAtLimits`: stands aside when another capability owns its `id`."""

    # No `id`, so core never lets this replace an agent-level or late-bound capability under `wrap_up_at_limits`.
    id: str | None = field(default=None, kw_only=True)

    async def before_model_request(
        self, ctx: RunContext[DepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if 'wrap_up_at_limits' in ctx.active_capability_ids:
            return request_context
        return await super().before_model_request(ctx, request_context)


def _would_flatten_group(capabilities: Sequence[AgentCapability[DepsT]]) -> bool:
    """Whether appending another run-level capability would make core flatten a sole `CombinedCapability` subclass (#16708)."""
    if len(capabilities) != 1 or not isinstance(capabilities[0], AbstractCapability):
        return False
    sole = cast('AbstractCapability[DepsT]', capabilities[0])
    return isinstance(sole, CombinedCapability) and type(sole) is not CombinedCapability and not sole.defer_loading


def _group_supplies(capability: AbstractCapability[DepsT]) -> bool:
    """Whether `capability` is a `CombinedCapability` subclass that supplies the workspace itself."""
    return (
        isinstance(capability, CombinedCapability)
        and type(capability).get_workspace is not CombinedCapability.get_workspace
    )


def supplies_workspace(
    plugins: Sequence[AgentCapability[DepsT]],
    *,
    include_dynamic: bool = True,
    messages: Sequence[ModelMessage] = (),
) -> bool:
    """Whether a plugin, such as a sandbox, supplies the workspace of a run over `messages`, so clai adds no `LocalWorkspace`.

    A plugin counts when it has a leaf, loaded up front, that overrides `get_workspace`. With
    `include_dynamic`, a capability function counts too, as its capability is known only once the run starts.
    """
    leaves: list[AbstractCapability[DepsT]] = []
    for plugin in plugins:
        # A capability function's capability exists only once the run starts.
        if isinstance(plugin, AbstractCapability):
            capability = cast('AbstractCapability[DepsT]', plugin)
            # `apply` visits a group's members, not a group subclass that supplies the workspace itself.
            if _group_supplies(capability):
                return True
            capability.apply(leaves.append)
        elif include_dynamic:
            return True
    return any(
        not leaf.defer_loading and _overrides_get_workspace(leaf, include_dynamic=include_dynamic, messages=messages)
        for leaf in leaves
    )


def _workspace_leaf(leaf: AbstractCapability[DepsT]) -> AbstractCapability[DepsT] | None:
    """The capability `leaf` takes its workspace from: itself, or the one its plain wrappers pass `get_workspace` to.

    A wrapper overriding `get_workspace` is that capability itself. `None` for a wrapper around several
    capabilities, as `apply` visits them on their own.
    """
    while isinstance(leaf, WrapperCapability) and type(leaf).get_workspace is WrapperCapability.get_workspace:
        wrapped: list[AbstractCapability[DepsT]] = []
        leaf.wrapped.apply(wrapped.append)
        if len(wrapped) != 1 or wrapped[0] is not leaf.wrapped:
            return None
        leaf = leaf.wrapped
    return leaf


def _overrides_get_workspace(
    leaf: AbstractCapability[DepsT], *, include_dynamic: bool, messages: Sequence[ModelMessage]
) -> bool:
    if (supplier := _workspace_leaf(leaf)) is None:
        return False
    if isinstance(supplier, ConversationWorkspace):
        return supplier.supplies(messages)
    if isinstance(supplier, DynamicCapability):
        # A capability function's capability, and so its workspace, is known only once the run starts.
        return include_dynamic and not isinstance(supplier, WorkspacelessCapability)
    return type(supplier).get_workspace is not AbstractCapability.get_workspace


class ConversationWorkspace(AbstractCapability[DepsT]):
    """A capability that supplies the run's workspace in some conversations only, such as the `sandbox` plugin's.

    Pax asks `supplies` before each run, with the history the run continues. While it is false, Pax attaches
    the session's directory as it would without this capability; while it is true, `get_workspace` supplies
    the run's workspace instead.
    """

    def supplies(self, messages: Sequence[ModelMessage]) -> bool:
        """Whether the workspace of a run continuing `messages` comes from this capability."""
        return False

    def shell_line_workspace(self, messages: Sequence[ModelMessage]) -> 'ShellLineWorkspace | None':
        """Where a `!command` line typed in a conversation continuing `messages` runs, while `supplies` is true.

        `None` runs it on this machine, in the session's directory.
        """
        return None

    def local_wrapper(self) -> 'LocalWrapper[DepsT] | None':
        """What wraps the session's directory, such as a bubblewrap wrapper; `None` for nothing.

        It wraps Pax's own workspace there, and the agent's own `LocalWorkspace` in the folder Pax picked
        (`agent_workspace`), with that workspace's `id`, `env` and root, which under `--agent` is the agent's folder.

        Pax asks it each time it attaches the directory, so a conversation keeps its history and its folder
        while the wrapper changes how commands run there. `!` lines run in it too (`local_shell_line_workspace`).
        """
        return None

    def local_shell_line_workspace(self, local: WorkspaceBackend) -> 'ShellLineWorkspace':
        """Where a `!command` line runs while `local_wrapper` wraps the session's directory: `local`, wrapped alike.

        `local` is the workspace the run's commands get there, unwrapped. Raises `UserError` unless overridden,
        so a `!` line never runs outside the wrapper.
        """
        raise UserError("This folder's commands run in a wrapper that does not run `!` lines. Nothing ran.")


LocalWrapper = Callable[[AbstractCapability[DepsT]], AbstractCapability[DepsT]]
"""Wraps the capability that supplies the session's directory or the agent's own `LocalWorkspace` in the folder Pax
picked, such as in harness `BubblewrappedWorkspace`."""


@dataclass(frozen=True, kw_only=True)
class ShellLineWorkspace:
    """The workspace a `!command` line runs in instead of this machine, such as the conversation's sandbox."""

    workspace: WorkspaceBackend
    name: str
    """Where the command runs, as Pax's messages say it: `the Daytona sandbox`."""


def shell_line_workspace(
    plugins: Sequence[AgentCapability[DepsT]], messages: Sequence[ModelMessage]
) -> ShellLineWorkspace | None:
    """The workspace a `!command` line runs in for a conversation over `messages`; `None` runs it on this machine.

    Pass the capabilities a run's workspace is chosen from, the agent's own and the run's. Like that choice,
    a leaf loaded only on request (`defer_loading`) does not count, and plain wrappers are looked through,
    so a `!` line runs in the sandbox a
    `ConversationWorkspace` gives the agent's commands. Another capability overriding `get_workspace` is
    not asked, and its `!` lines run on this machine.
    """
    for supplier in _conversation_workspaces(plugins):
        if supplier.supplies(messages):
            return supplier.shell_line_workspace(messages)
    return None


def wrapped_shell_line_workspace(
    configured: Sequence[AgentCapability[DepsT]],
    folder: Path,
    directory: str | Path,
    messages: Sequence[ModelMessage] = (),
    *,
    attaches: bool = True,
    run_level: Sequence[AgentCapability[DepsT]] = (),
) -> ShellLineWorkspace | None:
    """Where a `!command` line runs while a `ConversationWorkspace.local_wrapper` wraps the folder; `None` when none does.

    It's the workspace a run's commands get, wrapped the same way: the agent's own `LocalWorkspace` in `folder`,
    the folder Pax picked, with its root and `env`, else Pax's own at `directory` when Pax attaches it (`attaches`,
    false for `--agent`). `None` too where the wrapper wraps no workspace of the run's, as for an `--agent` that brings
    none, so the line runs on this machine as it did before. Resolves links, so call it off the event loop.
    """
    wrapping = [supplier for supplier in _conversation_workspaces(configured) if supplier.local_wrapper()]
    if not wrapping:
        return None
    if (own := _promotable(configured, folder, run_level)) is not None:
        local: WorkspaceBackend = LocalWorkspaceBackend(own.working_dir, env=own.env)
    elif attaches and not supplies_workspace(configured, include_dynamic=False, messages=messages):
        local = LocalWorkspaceBackend(directory, env=_command_env())
    else:
        return None
    place = wrapping[0].local_shell_line_workspace(local)
    for supplier in wrapping[1:]:
        place = supplier.local_shell_line_workspace(place.workspace)
    return place


def _conversation_workspaces(plugins: Sequence[AgentCapability[DepsT]]) -> list[ConversationWorkspace[DepsT]]:
    """The `ConversationWorkspace`s among `plugins` loaded up front, looking through plain wrappers, in order."""
    return [
        supplier
        for leaf in registered_capabilities(plugins)
        if not leaf.defer_loading and isinstance(supplier := _workspace_leaf(leaf), ConversationWorkspace)
    ]


def _local_wrappers(configured: Sequence[AgentCapability[DepsT]]) -> list['LocalWrapper[DepsT]']:
    """What wraps the session's directory where Pax attaches it, innermost first."""
    return [wrapper for supplier in _conversation_workspaces(configured) if (wrapper := supplier.local_wrapper())]


def runs_unwrapped(
    configured: Sequence[AgentCapability[DepsT]],
    messages: Sequence[ModelMessage],
    *,
    folder: Path | None = None,
    attaches: bool = True,
    run_level: Sequence[AgentCapability[DepsT]] = (),
    linked: str | None = None,
) -> bool:
    """Whether a run continuing `messages` runs its commands straight on this machine, as the footer says.

    True when Pax attaches the directory (`attaches`, false for `--agent`) and nothing wraps it, and when only a
    capability function might supply the workspace instead, since what it supplies is known only once the run
    starts. When the agent brings the workspace, true when it takes it first from a bare `LocalWorkspace` that
    `agent_workspace` leaves unwrapped for `folder`, the folder Pax picked, or from a capability function the agent
    keeps a bare one beside. Read on every footer paint, so it resolves no links: a root through a link counts
    when it is `linked`, the root the last run's setup found leads into `folder`.
    """
    if not supplies_workspace(configured, include_dynamic=False, messages=messages):
        return attaches and not _local_wrappers(configured)
    if _conversation_supplies(configured, messages):
        return False
    bare = _bare_local_workspaces(configured)
    first = _first_workspace_provider(configured)
    if isinstance(first, DynamicCapability):
        return bool(bare)
    return any(first is workspace for workspace in bare) and not (
        _local_wrappers(configured)
        and folder is not None
        and _promotable(configured, folder, run_level, resolve=False, linked=linked) is not None
    )


def _conversation_supplies(configured: Sequence[AgentCapability[DepsT]], messages: Sequence[ModelMessage]) -> bool:
    """Whether a `ConversationWorkspace` supplies the workspace of a run continuing `messages`."""
    return any(supplier.supplies(messages) for supplier in _conversation_workspaces(configured))


def _first_workspace_provider(configured: Sequence[AgentCapability[DepsT]]) -> AbstractCapability[DepsT] | None:
    """The leaf, loaded up front, a run takes its workspace from first; a capability function counts."""
    return next(
        (
            leaf
            for leaf in registered_capabilities(configured)
            if not leaf.defer_loading and _overrides_get_workspace(leaf, include_dynamic=True, messages=())
        ),
        None,
    )


def _bare_local_workspaces(configured: Sequence[AgentCapability[DepsT]]) -> list[LocalWorkspace[DepsT]]:
    """The `LocalWorkspace`s registered as themselves, inside no wrapper: the agent sandboxed the rest its own way."""
    enclosed: set[int] = set()
    for capability in registered_capabilities(configured):
        if isinstance(capability, WrapperCapability):
            capability.wrapped.apply(lambda inner: enclosed.add(id(inner)))
    return [
        workspace
        for registered_as, workspace in registered_local_workspaces(configured)
        if registered_as is workspace and id(workspace) not in enclosed
    ]


def _promotable(
    configured: Sequence[AgentCapability[DepsT]],
    folder: Path,
    run_level: Sequence[AgentCapability[DepsT]] = (),
    *,
    resolve: bool = True,
    linked: str | None = None,
) -> LocalWorkspace[DepsT] | None:
    """The agent's bare `LocalWorkspace` in `folder` that a run takes its workspace from first, with an `id` to replace.

    Not one in `run_level`, the capabilities passed to the run, where a wrapped replacement would clash with it.
    Only the first: a run-level workspace is asked before the agent's, so promoting another would change which one
    the run uses. None beside a group subclass that supplies the workspace itself: adding a replacement would
    make core flatten it (#16708). With `resolve`, it follows links, so call it off the event loop; without, a
    root counts when it is `folder` or `linked` as written.
    """
    groups = [cast('AbstractCapability[DepsT]', c) for c in configured if isinstance(c, CombinedCapability)]
    if any(_group_supplies(group) and not group.defer_loading for group in groups):
        return None
    first = _first_workspace_provider(configured)
    own = next((workspace for workspace in _bare_local_workspaces(configured) if workspace is first), None)
    if own is None or own.id is None or any(own is leaf for leaf in registered_capabilities(run_level)):
        return None
    if works_in(own, folder) if resolve else os.path.normpath(own.working_dir) in (str(folder), linked):
        return own
    return None


class WorkspacelessCapability(DynamicCapability[DepsT]):
    """A capability function that never supplies the run's workspace.

    Pax attaches the session's directory up front, beside it, rather than deferring to what the
    function returns, and a run whose function does return a workspace fails. A plain capability
    function works too: core asks the workspace it supplies before any `for_run`.
    """


@dataclass
class _LocalFallback(LocalWorkspace[DepsT]):
    """The session directory, for a run whose capability functions turn out to supply no workspace.

    Returned from a capability function itself, so core asks it once the run's capability functions have
    been called, before `for_run`, alongside whatever workspace they supplied, which it defers to.
    """

    _asking: bool = field(default=False, init=False, repr=False)

    def get_workspace(self, ctx: RunContext[DepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        if self._asking:
            return None
        assert ctx.root_capability is not None, 'core sets the root capability before selecting a workspace'
        # Ask the resolved tree itself, so a provider of any shape (a group, a wrapper) is found; this
        # instance declines while asking. Selection does no I/O, so asking twice is harmless.
        self._asking = True
        try:
            other = ctx.root_capability.get_workspace(ctx, ref=ref)
        finally:
            self._asking = False
        return None if other is not None else super().get_workspace(ctx, ref=ref)


@dataclass
class _WindowsFallback(_LocalFallback[DepsT], WindowsWorkspace[DepsT]):
    """`_LocalFallback` on Windows."""


def _requested_model(ctx: RunContext[DepsT]) -> str:
    """The name a request's model goes by: what it was selected as, or its own name for an instance."""
    return ctx.model_id or ctx.model.model_name


@dataclass
class ModelDefaults(AbstractCapability[DepsT]):
    """Pax's default settings for the model each request uses, beneath other capabilities' settings.

    Merged first among capabilities, wrapping every other one, even another `outermost` one, so
    another capability's settings and the run's own take precedence. An agent's own `model_settings`
    merge before any capability's, so these defaults still override them, as they did when Pax
    passed them to the run. Resolved per request, so the defaults follow a model a capability selects.
    """

    defaults: FamilyDefaults
    """The defaults for a model, given its name: the run's model name when the run selected it by name."""

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost', wraps=[AbstractCapability])

    def get_model_settings(self) -> Callable[[RunContext[DepsT]], ModelSettings]:
        return lambda ctx: self.defaults(_requested_model(ctx)) or ModelSettings()


@dataclass
class SavedContextWindows(AbstractCapability[DepsT]):
    """Each step's model with the context window `/model settings` saved for it as its profile's.

    Outermost, so the compaction capabilities and the status row read it. The model the run resolved still
    serves the request, so a saved window never changes which provider gets it.
    """

    window: Callable[[str], int | None]
    """The window saved for a model, given the name its request goes by."""

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost')

    async def before_model_request(
        self, ctx: RunContext[DepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        name = request_context.model_id or _requested_model(ctx)
        window = await to_thread.run_sync(self.window, name, abandon_on_cancel=True)
        if window is None:
            return request_context
        return replace(request_context, model=ContextWindowModel(request_context.model, window=window))


@dataclass
class SessionModels(ResolveModelId[DepsT]):
    """Resolve model names through Pax first, as when Pax resolved the selected model before each run.

    Outermost, so it is tried before a resolver on the agent or a plugin, unless that one is outermost
    too. Names Pax returns unchanged are left to those resolvers, then to `infer_model`.
    """

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost')


def _unwrapped(model: Model) -> Model:
    while isinstance(model, WrapperModel):
        model = model.wrapped
    return model


@dataclass(init=False)
class SelectionFallback(ModelFallback[DepsT]):
    """`ModelFallback` for the steps on the session's selection: one of `selection`, or a model one of them ran on.

    A stock agent binds it, so a delegated task that inherits the session's model falls back too, through every
    model of the selection it has not tried, while one on another model, such as a delegate's own option, does not
    fall back onto the session's.
    """

    selection: frozenset[str]
    _ran_as: list[tuple[weakref.ref[Model], str]] = field(repr=False)
    """The models the selection's steps ran on, with the name each ran as, shared by every run of the agent."""
    _judged_step: int | None = field(repr=False)
    _on_selection: bool = field(repr=False)

    def __init__(self, *models: str) -> None:
        # Every model, the first included: an inherited model may be any of them, and core skips the ones tried.
        super().__init__(*models)
        self.selection = frozenset(models)
        self._ran_as = []
        self._judged_step = None
        self._on_selection = False

    def get_model(self) -> None:
        """None: the session passes or binds its selection as the model itself."""
        return None

    def _ran_as_name(self, model: Model) -> str | None:
        model = _unwrapped(model)
        return next((name for ref, name in self._ran_as if ref() is model), None)

    async def prepare_model_request(
        self, ctx: RunContext[DepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        known = self._ran_as_name(request_context.model)
        name = request_context.model_id or known
        if self._judged_step != ctx.run_step:
            self._judged_step = ctx.run_step
            self._on_selection = name in self.selection
        if not self._on_selection or name is None:
            return request_context
        if request_context.model_id is None:
            # A model passed as an instance, as a delegated task inherits it: named so core skips it when moving on.
            request_context = replace(request_context, model_id=name)
        if known is None:
            self._ran_as[:] = [(ref, ran_as) for ref, ran_as in self._ran_as if ref() is not None]
            self._ran_as.append((weakref.ref(_unwrapped(request_context.model)), name))
        return await super().prepare_model_request(ctx, request_context)

    async def on_model_request_error(
        self, ctx: RunContext[DepsT], *, request_context: ModelRequestContext, error: Exception
    ) -> ModelResponse:
        if not self._on_selection:
            raise error
        return await super().on_model_request_error(ctx, request_context=request_context, error=error)

    async def after_model_request(
        self, ctx: RunContext[DepsT], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        if not self._on_selection:
            return response
        return await super().after_model_request(ctx, request_context=request_context, response=response)


ModelNameResolver = Callable[[str], Model | str | Awaitable[Model | str]]
"""Builds the model a name selects, or returns a name for core to infer."""


async def resolve_model_name(resolve: ModelNameResolver, model_id: str) -> Model | None:
    """What `resolve` makes of `model_id`, as a `SessionModels` resolver returns it.

    A name it maps to another name is inferred by core. `None` when it returns `model_id` unchanged,
    leaving the name to the run's other resolvers.
    """
    model = resolve(model_id)
    if isinstance(model, Awaitable):
        model = await model
    if isinstance(model, Model):
        return model
    return infer_model(model) if model != model_id else None


def agent_capabilities(agent: AbstractAgent[DepsT, OutputT]) -> list[AgentCapability[DepsT]] | None:
    """The capabilities the agent was built with, so a sandbox or guardrail configured on it counts too.

    A run-level `LocalWorkspace` would be asked before the agent's own sandbox and win. `None` when
    a custom `AbstractAgent` does not expose its capabilities.
    """
    try:
        return [agent.root_capability]
    except NotImplementedError:
        return None


def _command_env() -> dict[str, str]:
    """The environment clai's commands get: this process's, minus LLM API keys.

    clai is a local coding CLI, so the model's commands see the user's shell environment the way
    the user's own commands would; only provider credentials are held back.
    """
    return {
        name: value
        for name, value in os.environ.items()
        if not any(fnmatchcase(name, pattern) for pattern in LLM_API_KEY_ENV_PATTERNS)
    }


def global_files_authority(paths: Sequence[str], *, working_dir: str | Path) -> dict[str, Authority] | None:
    """`'operator'` `path_authority` entries for user-global instruction files that do not contain `working_dir`.

    Skipping any path that resolves to `working_dir` or one of its ancestors keeps a broad entry such as `~`
    from elevating an untrusted repository beneath it.
    """
    if not paths:
        return None
    resolved_working_dir = Path(working_dir).resolve()
    authority: dict[str, Authority] = {}
    for raw in paths:
        expanded = Path(raw).expanduser()
        # Before Python 3.13, resolving a symlink loop raises; skip any path that cannot be resolved.
        with suppress(OSError, RuntimeError):
            if not resolved_working_dir.is_relative_to(expanded.resolve()):
                authority[str(expanded)] = 'operator'
    return authority or None


_MAX_SUBMODULES = 1000
"""More submodules than this lower the whole folder rather than add a rule each."""
_MAX_GITMODULES_BYTES = 1 << 20
"""A `.gitmodules`, or git's output for it, larger than this lowers the whole folder."""


def _submodule_paths(working_dir: Path) -> list[str]:
    """The paths `working_dir/.gitmodules` gives to git submodules, relative to `working_dir`, as git reads them.

    Empty when there is no `.gitmodules`. `['.']`, the whole folder, when git can't read it, isn't installed, or it
    or git's output is too large: a submodule Pax can't place gets no authority, nor does anything beside it.
    """
    if not (gitmodules := working_dir / '.gitmodules').is_file():
        return []
    try:
        if gitmodules.stat().st_size > _MAX_GITMODULES_BYTES:
            return ['.']
        command = [
            git_executable(),
            'config',
            '--file',
            str(gitmodules),
            '--no-includes',
            '--null',
            '--get-regexp',
            r'^submodule\..*\.path$',
        ]
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
            timer = threading.Timer(10, process.kill)
            timer.start()
            try:
                assert process.stdout is not None
                output = process.stdout.read(_MAX_GITMODULES_BYTES + 1)
                if len(output) > _MAX_GITMODULES_BYTES:
                    process.kill()
                    return ['.']
                returncode = process.wait()
            finally:
                timer.cancel()
    except OSError:
        return ['.']
    if returncode == 1 and not output:  # No submodule has a path.
        return []
    entries = output.decode('utf-8', errors='replace').split('\0')
    paths = [path for entry in entries if (path := entry.partition('\n')[2])]
    return ['.'] if returncode or len(paths) > _MAX_SUBMODULES else paths


def _resolved(path: Path) -> Path | None:
    """`path` resolved; `None` when it cannot be, as for a symlink loop before Python 3.13."""
    resolved = None
    with suppress(OSError, RuntimeError):
        resolved = path.resolve()
    return resolved


def untrusted_paths_authority(
    extra: Sequence[str], *, working_dir: str | Path, authority: Authority = 'operator'
) -> dict[str, Authority] | None:
    """`'none'` `path_authority` entries for code in `working_dir` that its owner did not write.

    That is `DEFAULT_UNTRUSTED_PATHS`, the git submodules `.gitmodules` lists, and `extra`, the `workspace.untrusted_paths`
    setting. A folder whose `authority` is `'none'` already has every path there, so it adds nothing. Only `extra`
    may name a path outside `working_dir`, absolute or with `~`; any other entry that leads outside it as written, like
    `../x`, is skipped. An entry that is a link leaving the folder is kept: it caps the link, and its target no higher.
    """
    if authority == 'none':
        return None
    root = Path(working_dir).resolve()

    def inside(path: str) -> bool:
        return Path(os.path.normpath(root / path)).is_relative_to(root)

    own = (*DEFAULT_UNTRUSTED_PATHS, *_submodule_paths(root))
    # Absolute, so a submodule path like `~deps` stays in the folder rather than being read as a home directory.
    entries: dict[str, Authority] = {str(root / path): 'none' for path in own if inside(path)}
    for raw in extra:
        with suppress(RuntimeError):  # An unknown `~user`.
            if (path := Path(raw).expanduser()).is_absolute() or inside(raw):
                entries[str(path)] = 'none'
    return entries or None


def workspace_path_authority(
    global_files: Sequence[str], untrusted: Sequence[str], *, working_dir: str | Path, authority: Authority
) -> dict[str, Authority] | None:
    """Pax's `path_authority` for `working_dir`: `global_files_authority` and `untrusted_paths_authority` together.

    A user-global file inside an untrusted path loses its grant, which would otherwise win as the longer match.
    Reads `.gitmodules` and resolves paths, so call it off the event loop.
    """
    lowered: dict[str, Authority] = (
        untrusted_paths_authority(untrusted, working_dir=working_dir, authority=authority) or {}
    )
    root = Path(working_dir).resolve()
    caps = [cap for path in lowered if (cap := _resolved(root / path))]
    granted: dict[str, Authority] = {
        path: level
        for path, level in (global_files_authority(global_files, working_dir=working_dir) or {}).items()
        if not ((resolved := _resolved(Path(path))) and any(resolved.is_relative_to(cap) for cap in caps))
    }
    return {**granted, **lowered} or None


def local_workspace(
    configured: Sequence[AgentCapability[DepsT]],
    directory: str | Path,
    messages: Sequence[ModelMessage] = (),
    *,
    authority: Authority = 'operator',
    path_authority: Mapping[str, Authority] | None = None,
) -> AgentCapability[DepsT] | None:
    """The workspace at `directory` that Pax adds beside `configured`; `None` when it adds none.

    That is a `LocalWorkspace`, or a `WindowsWorkspace` on Windows, whose files have `authority`, in what each
    `ConversationWorkspace.local_wrapper` wraps it in. None is added when a capability loaded up front supplies
    the workspace of a run continuing `messages`, such as a sandbox. When only a capability function might,
    the local one defers to it.
    """
    if supplies_workspace(configured, include_dynamic=False, messages=messages):
        return None
    local, fallback_type = (
        (LocalWorkspace[DepsT], _LocalFallback[DepsT])
        if supports_local_workspace()
        else (WindowsWorkspace[DepsT], _WindowsFallback[DepsT])
    )
    wrappers = _local_wrappers(configured)

    def wrapped(capability: AbstractCapability[DepsT]) -> AbstractCapability[DepsT]:
        for wrapper in wrappers:
            capability = wrapper(capability)
        return capability

    if supplies_workspace(configured):
        # No id: a function's `LocalWorkspace` shares the default id and would replace this whole.
        fallback = wrapped(
            fallback_type(directory, env=_command_env(), id=None, authority=authority, path_authority=path_authority)
        )
        return DynamicCapability[DepsT](lambda ctx: fallback)
    return wrapped(local(directory, env=_command_env(), authority=authority, path_authority=path_authority))


def agent_workspace(
    configured: Sequence[AgentCapability[DepsT]],
    folder: Path,
    messages: Sequence[ModelMessage] = (),
    *,
    run_level: Sequence[AgentCapability[DepsT]] = (),
    authority: Authority = 'operator',
    path_authority: Mapping[str, Authority] | None = None,
) -> AbstractCapability[DepsT] | None:
    """The agent's own `LocalWorkspace` in `folder`, set up as Pax sets up its own there, to replace it under its `id`.

    Left at the default authority, it gets `authority`, and `path_authority` beneath its own entries; its `env` stays
    as the agent set it. It's in what each `ConversationWorkspace.local_wrapper` wraps it in, with its own `id`,
    `env` and root. At the default authority it's always a copy, even an unchanged one, so `linked_root` learns its
    root. `None` when Pax leaves it as is, or when a `ConversationWorkspace` supplies the workspace of a run
    continuing `messages`. Resolves links, so call it off the event loop.
    """
    if _conversation_supplies(configured, messages) or (own := _promotable(configured, folder, run_level)) is None:
        return None
    set_up: AbstractCapability[DepsT] = own
    if own.authority == 'operator':
        own_paths = _absolute(own.path_authority, Path(own.working_dir))
        paths: dict[str, Authority] = {**_capped(_absolute(path_authority, folder), own_paths), **own_paths}
        # A copy, not `replace`, which would drop a `with_authority` ceiling.
        set_up = promoted = shallow_copy(own)
        promoted.authority = authority
        promoted.path_authority = paths or None
        promoted.__post_init__()
    for wrapper in _local_wrappers(configured):
        set_up = wrapper(set_up)
    return None if set_up is own else set_up


_RANK: dict[Authority, int] = {'none': 0, 'user': 1, 'operator': 2}


def _absolute(paths: Mapping[str, Authority] | None, root: Path) -> dict[str, Authority]:
    """`paths` made absolute under `root`; two spellings of one path keep the lower level."""
    merged: dict[str, Authority] = {}
    for path, level in (paths or {}).items():
        key = os.path.normpath(root / path)
        merged[key] = min(level, merged.get(key, level), key=_RANK.__getitem__)
    return merged


def _capped(granted: Mapping[str, Authority], limits: Mapping[str, Authority]) -> dict[str, Authority]:
    """`granted` with each level kept at most that of the longest entry of `limits` containing it, links resolved."""
    real = {limit: _resolved(Path(limit)) or Path(limit) for limit in limits}
    capped: dict[str, Authority] = {}
    for path, level in granted.items():
        target = _resolved(Path(path)) or Path(path)
        if within := [limit for limit in limits if target.is_relative_to(real[limit])]:
            level = min(level, limits[max(within, key=lambda limit: len(real[limit].parts))], key=_RANK.__getitem__)
        capped[path] = level
    return capped


def interrupted_history(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """`messages` with the last one marked interrupted, so core closes unanswered calls without replaying them."""
    marked = list(messages)
    if marked:
        last = marked[-1]
        if not isinstance(last, ModelResponse) or last.state != 'suspended':
            marked[-1] = replace(last, state='interrupted')
    return marked


def fork_summary(source: ConversationSummary) -> ConversationSummary:
    """A new saved session continuing `source`, such as one another process is still running."""
    return ConversationSummary(
        workspace=source.workspace,
        title=f'{source.title} (fork)',
        subtitle=source.subtitle,
        tags=source.tags,
        title_source=source.title_source,
        model=source.model,
        checkout=source.checkout,
    )


def busy_conflict(summary: ConversationSummary) -> SessionConflict | None:
    """Why `summary` cannot be continued here, when a live process runs it; `None` when none does."""
    try:
        ensure_inactive(summary)
    except SessionConflict as conflict:
        return conflict
    return None


def stale_fork_mark(summary: ConversationSummary) -> bool:
    """Whether `summary` is a fork with this process's running mark, which no live session here holds.

    A live session here holding it is found before it is claimed, so a fork claimed with this mark is not running.
    """
    return summary.forked_from is not None and summary.owner_pid == os.getpid()


def busy_elsewhere(summary: ConversationSummary) -> bool:
    """Whether another live Pax process runs this saved session now, rather than one that died mid-turn."""
    # This process's own turn either belongs to a live session here or ended without saving its outcome.
    return summary.owner_pid != os.getpid() and busy_conflict(summary) is not None


@dataclass(frozen=True, kw_only=True)
class Continuation:
    """The saved conversation `Session.resume` restores for the one asked for."""

    conversation_id: str
    """The one asked for, or the existing fork of it that `busy` sends the resume to."""
    busy: SessionConflict | None = None
    """Why the one asked for cannot be continued here, when `conversation_id` is an existing fork of it."""


async def continuing_fork(conversations: SqliteSessionStore, source: ConversationSummary) -> Continuation | None:
    """When a live process runs `source`, the newest copy Pax made to continue it that no other process runs.

    Only those copies record `forked_from`; a fork the user asked for is theirs to open. `None` when nothing
    runs `source`, or it has no such copy, so continuing it here saves a new one. Checking a process can spawn
    a program (`tasklist` on Windows), so that runs off the event loop.
    """
    if stale_fork_mark(source):
        return None
    busy = await to_thread.run_sync(busy_conflict, source)
    if busy is None:
        return None

    def first_idle(forks: Sequence[ConversationSummary]) -> ConversationSummary | None:
        return next((fork for fork in forks if not busy_elsewhere(fork)), None)

    offset = 0
    fork: ConversationSummary | None = None
    # Each page is checked before the next is read, so the newest copy nothing runs is found without listing all.
    while fork is None and (forks := await conversations.listing(forked_from=source.id, archived=False, offset=offset)):
        fork = await to_thread.run_sync(first_idle, forks)
        offset += len(forks)
    return None if fork is None else Continuation(conversation_id=fork.id, busy=busy)


def latest_workspace_ref(messages: Sequence[ModelMessage]) -> WorkspaceRef | None:
    """The workspace the history's latest response worked in, if it names one."""
    response = next((message for message in reversed(messages) if isinstance(message, ModelResponse)), None)
    return response.workspace_ref if response is not None else None


def _stale_local_workspace(messages: Sequence[ModelMessage], roots: set[str]) -> bool:
    """Whether the history's latest response names a local directory that isn't one of `roots`.

    `LocalWorkspace` declines such a reference, so continuing from it would leave the run without a
    workspace. A sandbox plugin's reference is not stale here: it continues in that sandbox.
    """
    ref = latest_workspace_ref(messages)
    local = local_workspace_provider()
    return ref is not None and ref.provider == local and ref.id not in roots


def _report_context_usage(messages: Sequence[ModelMessage], report: Callable[[int], None]) -> None:
    """Tell `report` the context size of the latest response that counted its input tokens, if any did."""
    for message in reversed(messages):
        if isinstance(message, ModelResponse) and message.usage.input_tokens:
            report(context_tokens(message))
            return


def _steering_text(part: UserPromptPart) -> str:
    """Steering's text, with `[image]` for each image."""
    if isinstance(part.content, str):
        return part.content
    return ' '.join(item if isinstance(item, str) else '[image]' for item in part.content)


def _first_title(text: str | None) -> str:
    """A new conversation's title: its first prompt's printable text on one line, cut to 64 characters."""
    printable = ''.join(c for c in (text or '') if c.isprintable() or c.isspace())
    return ' '.join(printable.split())[:64] or 'New session'


class StockAgent(Agent[DepsT, OutputT]):
    """A Pax-owned agent whose configuration can be rebuilt with active plugins."""

    def __init__(
        self,
        model: Model | str | None,
        *,
        deps_type: type[DepsT],
        output_type: OutputSpec[OutputT],
        capabilities: Sequence[AgentCapability[DepsT]],
        name: str | None = None,
        defer_model_check: bool = False,
    ) -> None:
        super().__init__(
            model,
            deps_type=deps_type,
            output_type=output_type,
            capabilities=capabilities,
            name=name,
            defer_model_check=defer_model_check,
        )
        self._stock_deps_type = deps_type

    def with_plugins(
        self, plugins: Sequence[AgentCapability[DepsT]], *, model: str | None = None
    ) -> 'StockAgent[DepsT, OutputT]':
        """Bind a snapshot without mutating the agent used by another conversation.

        `model` replaces the agent's own model with a name each run resolves, through the session.
        """
        return StockAgent(
            self.model if model is None else model,
            deps_type=self._stock_deps_type,
            output_type=self.output_type,
            capabilities=[self.root_capability, *plugins],
            name=self.name,
            defer_model_check=model is not None,
        )


class Session(Generic[DepsT, OutputT]):
    """Run prompts to completion, retaining successful and interrupted turns in memory.

    Stock agents are rebuilt when the plugin snapshot or Pax's unchosen default model changes,
    so delegates carry the same capabilities. Supplied agents keep their existing run-level plugins.
    """

    def __init__(
        self,
        agent: AbstractAgent[DepsT, OutputT],
        *,
        deps: DepsT,
        plugins: Sequence[AgentCapability[DepsT]] = (),
        message_history: Sequence[ModelMessage] = (),
        usage_limits: UsageLimits | None = None,
        conversations: SqliteSessionStore | None = None,
        workspace: Path | None = None,
        on_stream_event: Callable[[AgentStreamEvent], Awaitable[None]] | None = None,
        summary: ConversationSummary | None = None,
    ) -> None:
        self.delegations: DelegationTasks | None = None
        self.agent_folder: Path | None = None
        """Where the launch imported the agent (`--agent`), which a `LocalWorkspace('.')` it builds pins its root to.

        Set, Pax adds no workspace of its own: the agent's runs use only the one it supplies.
        """
        self._set_up_root: tuple[Path, str] | None = None
        """The folder the last run set up the agent's own workspace for, and its root as written."""
        self.conversations = conversations
        self.workspace = str((workspace or Path.cwd()).resolve())
        self.summary = summary or ConversationSummary(workspace=self.workspace)
        self._identity: ProjectIdentity | None = None
        """The Git checkout `workspace` is in, read once, when a session is first saved here."""
        self.on_change: Callable[[ConversationChanged], Awaitable[None]] | None = None
        """Told when `conversation_id` or `title` changes; the shell fires it to plugins."""
        self.on_delete: Callable[[ConversationDeleted], Awaitable[None]] | None = None
        """Told when a conversation is deleted or an explicit unused ID is claimed; the shell fires it to plugins."""
        self.claim: Callable[[str], AbstractContextManager[None]] = lambda conversation_id: nullcontext()
        """Reserves a conversation for `resume`, raising `ValueError` when another live session holds it."""
        self.on_resumed: Callable[[], Awaitable[None]] | None = None
        """Shows the restored history after a recorded `resume`; the shell's `Sessions` sets it."""
        self._published = (self.conversation_id, self.title)
        self.step_store: StepStore | None = step_store(conversations) if conversations else None
        self.auxiliary_store: AuxiliaryUsageStore | None = (
            AuxiliaryUsageStore(database=conversations.database) if conversations else None
        )
        self.pending_deferred_store: PendingDeferredStore | None = (
            PendingDeferredStore(database=conversations.database) if conversations else None
        )
        self._pending_deferred: DeferredToolRequests | None = None
        self._pending_checkpoint = False
        """Whether a `pending_deferred` row may exist for the current conversation, so clears can skip the table."""
        self._gating_ids: frozenset[str] | None = None
        """Call IDs the gate restored this run; a re-emitted pause for them must not re-checkpoint (reset per turn)."""
        self._checkpoint_ids: frozenset[str] = frozenset()
        """Call IDs of the checkpoint this run saved; settled at `DeferredToolResultsEvent` (reset per turn)."""
        self._tracking_deferred = False
        self._auxiliary_usage: dict[str, AuxiliaryUsage] = {}
        self._auxiliary_lock = Lock()
        self.repl_states: ReplStates | None = (
            ReplStates(directory=conversations.database.with_suffix('.repl'), session_id=current_session_id)
            if conversations
            else None
        )
        """Where code mode keeps each saved conversation's `run_code` REPL between prompts."""
        self.model: str | None = None
        self.model_chosen = True
        """Whether the user chose `model`. A stock agent takes Pax's default as its own model instead,
        so a capability that selects a model takes precedence over it; a chosen model is passed to each run."""
        self.model_settings: AgentModelSettings[DepsT] | None = None
        """Settings the user chose for this session's model, passed to each run, where they take precedence
        over all others. A request on another model, which a capability selected, does not get them. A
        callable is resolved before every model request, so it can change mid-run."""
        self.model_defaults: FamilyDefaults | None = None
        """Pax's default settings for a model name, beneath the agent's capabilities' settings."""
        self.tool_retries: int | None = None
        self.instructions = ''
        """The user's own instructions, sent after the agent's and its plugins' on each request; empty sends none.

        A stock agent rebuilt for its plugins binds them too, so delegated tasks get them; otherwise each run
        gets them. Either way they are read on each request, so changing them does not rebuild the agent."""
        self.trust: WorkspaceTrust | None = None
        """Whether you trust `workspace`, which sets the `authority` of the `LocalWorkspace` Pax adds to each run.

        `None` gives the folder's files `'operator'` authority, for a host that decides that itself.
        """
        self.folder_trust: WorkspaceTrust | None = None
        """The saved trust in `workspace` for what Pax derives from it, such as a `/workspace` copy, when `trust` is `None`."""
        self.untrusted_paths: Callable[[], Sequence[str]] = lambda: ()
        """The `workspace.untrusted_paths` setting: paths, beside the defaults and git submodules, lowered to `'none'`."""
        self.global_instruction_files: Callable[[], Sequence[str]] = lambda: ()
        """Active user-global instruction files granted `'operator'` `path_authority` on Pax's `LocalWorkspace`."""
        self.resolve_trust: Callable[[Path], Awaitable[WorkspaceTrust]] | None = None
        """Looks up the process-shared `WorkspaceTrust` when the session moves to another directory."""
        self.project_instructions: Callable[[], ProjectInstructions[DepsT] | None] = lambda: None
        """The project file's `instructions` you have not approved, added to each run as marked user-channel data."""
        self.resolve_model: ModelNameResolver = lambda name: name
        self.expand_model: Callable[[str], Sequence[str] | Awaitable[Sequence[str]]] = lambda name: [name]
        """The models a selected name runs on, in order: a run falls back through the later ones with `ModelFallback`."""
        self._resolved: dict[str, Model] = {}
        """The models `resolve_model` built for the running turn, by name, entered on `_models_stack`."""
        self._in_turn = False
        """Whether a prompt or Monty cell is running, whose requests and delegated tasks share `_resolved`."""
        self._models_stack = AsyncExitStack()
        self._models_known = frozenset[str]()
        """The delegated tasks there were when `_models_stack` opened: tasks that started since may run on its models."""
        self._retired_models: list[tuple[AsyncExitStack, frozenset[str]]] = []
        """Stacks left open for the tasks that started while they were open and still ran when they were retired."""
        self._stack_tasks: dict[AsyncExitStack, set[str]] = {}
        """The delegated tasks that resolved a model onto each stack, as on falling back: it stays open until they settle."""
        self._models_lock = Lock()
        self.saved_context_window: Callable[[str], int | None] | None = None
        """The context window `/model settings` saved for a model name, which each run's requests use as its window."""
        self.agent = agent
        self._base_agent = agent
        self._bound_plugins: tuple[AgentCapability[DepsT], ...] = ()
        self._bound_model: str | None = None
        self._bound_selection: tuple[bool, tuple[str, ...]] = (False, ())
        self.deps = deps
        self.plugins: Sequence[AgentCapability[DepsT]] = tuple(plugins)
        self.usage_limits = usage_limits
        self.on_stream_event = on_stream_event
        self._messages: list[ModelMessage] = list(message_history)
        self._running = False
        self._unsaved_turn = False
        self._record_resumed: Callable[[], None] | None = None
        self._accepting_steering = False
        self._run_context: RunContext[DepsT] | None = None
        self._last_context: RunContext[DepsT] | None = None
        """The running turn's latest context, kept past its stream to find the steering left in its queue."""
        self._pending_steering: list[ModelRequest] = []
        self.unread_steering: list[str] = []
        """The steering the last turn's model never read, as the turn ended first; a new or resumed conversation clears it."""
        self._monty_notes: list[tuple[str, str]] = []
        """Cells the user ran in Monty since the last prompt, with the conversation they ran in."""
        self.on_context_usage: Callable[[int], None] | None = None
        self.on_usage: Callable[[Sequence[ModelMessage]], None] | None = None
        """Told the conversation so far, history included, after each model response of a streamed run."""
        self.on_usage_changed: Callable[[], None] | None = None
        """Told when recorded auxiliary usage or between-turn committed history changes, so the footer updates."""
        self.on_context_window: Callable[[int], None] | None = None
        """Told the context window of each streamed request's model, when its profile knows one."""
        self.on_setup_error: Callable[[CapabilitySetupError], None] | None = None
        """Told when a guarded plugin capability rejected its configuration, before the failed turn's error propagates."""

    @property
    def running(self) -> bool:
        """Whether a run, resume, or history replacement holds the conversation now."""
        return self._running

    @property
    def pending_deferred(self) -> DeferredToolRequests | None:
        """Deferred approvals or questions left pending when the resumed session stopped; `None` when none."""
        return self._pending_deferred

    async def dismiss_pending_deferred(self) -> None:
        """Drop pending deferred requests after a cancelled re-ask and settle the saved pause.

        Settling records that the user declined the re-ask, so a later restart falls back to interrupted
        history instead of asking again.
        """
        self._pending_deferred = None
        self._mark_interrupted()
        await self._settle_pending_checkpoint()

    @property
    def messages(self) -> list[ModelMessage]:
        """Return a snapshot of the conversation's message list."""
        return list(self._messages)

    @property
    def auxiliary_usage(self) -> tuple[AuxiliaryUsage, ...]:
        """Recorded auxiliary model usage for the current conversation, in first-recorded source order."""
        return tuple(self._auxiliary_usage.values())

    async def record_usage(
        self,
        source: str,
        messages: Sequence[ModelMessage],
        *,
        conversation_id: str | None = None,
    ) -> None:
        """Record usage from the `ModelResponse`s in `messages` under `source` beside the saved history.

        Usage for another conversation ID (such as a background `/fork` sharing this plugin) is
        persisted only when that conversation exists in the store, leaving delegated task IDs out.
        """
        usage, unpriced = usage_from_messages(messages)
        if not has_recorded_usage(usage):
            return
        target_id = conversation_id or self.summary.id
        if target_id != self.summary.id:
            if self.auxiliary_store is not None:
                await self.auxiliary_store.record(target_id, source, usage, unpriced=unpriced, only_if_saved=True)
            return
        async with self._auxiliary_lock:
            saved = (
                await self.auxiliary_store.record(target_id, source, usage, unpriced=unpriced)
                if self.auxiliary_store is not None
                else None
            )
            if target_id != self.summary.id:
                return
            self._auxiliary_usage[source] = (
                saved
                if saved is not None
                else merge_auxiliary_usage(self._auxiliary_usage.get(source), source, usage, unpriced)
            )
            if self.on_usage_changed is not None:
                self.on_usage_changed()

    async def refresh_auxiliary_usage(self) -> tuple[AuxiliaryUsage, ...]:
        """Reload persisted auxiliary usage for the current conversation so background updates appear."""
        if self.auxiliary_store is None:
            return self.auxiliary_usage
        async with self._auxiliary_lock:
            conversation_id = self.summary.id
            loaded = await self.auxiliary_store.get(conversation_id)
            if self.summary.id == conversation_id:
                self._auxiliary_usage = {entry.source: entry for entry in loaded}
                if self.on_usage_changed is not None:
                    self.on_usage_changed()
            return self.auxiliary_usage

    @property
    def conversation_id(self) -> str:
        """The ID `/resume` restores this conversation by."""
        return self.summary.id

    @property
    def title(self) -> str | None:
        """The saved title; `None` until the first prompt is saved."""
        return self.summary.title if self.summary.revision else None

    async def _publish(self) -> None:
        """Tell `on_change` about a new conversation ID or title, once per change."""
        identity = (self.conversation_id, self.title)
        if identity == self._published:
            return
        self._published = identity
        if self.on_change is not None:
            await self.on_change(ConversationChanged(conversation_id=identity[0], title=identity[1]))

    async def deleted(self, conversation_id: str, *, reason: ConversationDeletedReason = 'deleted') -> None:
        """Tell `on_delete` that `conversation_id` was deleted or claimed fresh, so plugins can drop its state."""
        if self.on_delete is not None:
            await self.on_delete(ConversationDeleted(conversation_id=conversation_id, reason=reason))

    async def clear(self, conversation_id: str | None = None, *, notify: bool = True) -> None:
        """Start a new conversation without replacing the agent or plugins.

        It is saved under `conversation_id` once its first prompt is, or under a random ID by default.
        Raises `ValueError` when a saved conversation already uses `conversation_id`. `notify=False`
        leaves `ConversationDeleted(reason='reused')` to the caller once startup plugins have loaded.
        """
        if self._running:
            raise RuntimeError('Cannot replace the history of a running conversation')
        self._running = True
        try:
            await self._flush_unsaved_turn()
            if conversation_id is not None:
                await self._ensure_unused(conversation_id)
                if self.repl_states is not None:
                    # A REPL left by a session deleted outside Pax must not reach the new conversation.
                    await to_thread.run_sync(self.repl_states.delete, conversation_id)
                if self.auxiliary_store is not None:
                    await self.auxiliary_store.delete(conversation_id)
                if self.pending_deferred_store is not None:
                    await self.pending_deferred_store.delete(conversation_id)
            cleared = len(self._messages)
            self._messages = []
            self._pending_deferred = None
            self._pending_checkpoint = False
            self._checkpoint_ids = frozenset()
            self._auxiliary_usage.clear()
            self.unread_steering = []
            telemetry.record('conversation cleared', messages=cleared)
            self.summary = ConversationSummary(id=conversation_id or str(uuid4()), workspace=self.workspace)
        finally:
            self._running = False
        if conversation_id is not None and notify:
            await self.deleted(conversation_id, reason='reused')
        await self._publish()

    async def fork(
        self,
        conversation_id: str | None = None,
        *,
        message_count: int | None = None,
        title_suffix: str = '',
        notify: bool = True,
    ) -> ConversationSummary:
        """Save a copy of this conversation under `conversation_id`, or a random ID, and switch to it.

        The original stays saved and unchanged. Raises `ValueError` when a saved conversation already
        uses `conversation_id`, persistence is unconfigured, or `message_count` is out of range.

        `--fork-session` keeps `title_suffix=''` to match Claude Code's flag; interactive `/fork`
        passes `' (fork)'` so the new branch stands apart from the original in `/resume`. When
        `message_count` truncates the history, the new session starts with a clean Monty REPL and
        replays the kept history; a full-history fork copies the REPL state and keeps the live transcript.
        """
        if self._running:
            raise RuntimeError('Cannot fork a running conversation')
        if self.conversations is None:
            raise ValueError('Session persistence is not configured')
        count = len(self._messages) if message_count is None else message_count
        if not (0 <= count <= len(self._messages)):
            raise ValueError(f'Fork point {count} is out of range for {len(self._messages)} messages.')
        self._running = True
        try:
            if conversation_id is not None:
                await self._ensure_unused(conversation_id)
            await self._flush_unsaved_turn()
            source = self.summary
            copied = list(self._messages[:count])
            if self._pending_deferred is not None:
                copied = interrupted_history(copied)
            truncated = count < len(self._messages)
            title = (
                source.title
                if not title_suffix or source.title.endswith(title_suffix)
                else f'{source.title}{title_suffix}'
            )
            copy = ConversationSummary(
                id=conversation_id or str(uuid4()),
                workspace=self.workspace,
                title=title,
                subtitle=source.subtitle,
                tags=source.tags,
                title_source=source.title_source,
                model=self.model,
            )
            saved = await self.conversations.save(summary=await self._with_checkout(copy), messages=copied)
            self.summary = saved
            self._messages = copied
            self._pending_deferred = None
            self._pending_checkpoint = False
            self._checkpoint_ids = frozenset()
            self._auxiliary_usage.clear()
            self.unread_steering = []
            if not truncated:
                await self._copy_repl(source.id, self.summary.id)
            elif self.repl_states is not None:
                # Truncated forks start with a clean REPL; also clear any leftover file for an explicit ID.
                await to_thread.run_sync(self.repl_states.delete, self.summary.id)
            telemetry.record('conversation forked', messages=len(copied), truncated=truncated)
        finally:
            self._running = False
        if conversation_id is not None and notify:
            await self.deleted(conversation_id, reason='reused')
        await self._publish()
        if truncated and self.on_resumed is not None:
            await self.on_resumed()
        return self.summary

    async def _copy_repl(self, source: str, target: str) -> None:
        """Give the fork `target` its own copy of the `run_code` REPL `source` saved."""
        if self.repl_states is not None:
            await to_thread.run_sync(partial(self.repl_states.copy, source=source, target=target))

    async def _ensure_unused(self, conversation_id: str) -> None:
        if self.conversations is None:
            return
        try:
            await self.conversations.get(conversation_id=conversation_id)
        except LookupError:
            return
        raise ValueError(f'A saved session already uses the ID {conversation_id}.')

    async def renamed(self, *, conversation_id: str, title: str) -> None:
        """Adopt a title already saved for `conversation_id`, if that is this conversation."""
        if conversation_id == self.summary.id:
            self.summary = replace(self.summary, title=title)
            await self._publish()

    def replace_messages(self, messages: Sequence[ModelMessage]) -> None:
        """Swap the retained history, as `/compact` does after summarising it."""
        if self._running:
            raise RuntimeError('Cannot replace the history of a running conversation')
        self._messages = list(messages)

    async def _persist_messages(self, messages: Sequence[ModelMessage]) -> None:
        if self.conversations is not None:
            summary = replace(self.summary, outcome='ready', run_id=None, model=self.model)
            self.summary = await self.conversations.save(summary=await self._with_checkout(summary), messages=messages)
            self._unsaved_turn = False
        self._messages = list(messages)

    async def commit_messages(self, messages: Sequence[ModelMessage]) -> None:
        """Persist a between-turn history replacement before publishing it."""
        if self._running:
            raise RuntimeError('Cannot replace the history of a running conversation')
        self._running = True
        try:
            await self._persist_messages(messages)
            if self._pending_checkpoint and self.pending_deferred_store is not None:
                await self._delete_pending_checkpoint()
            self._pending_deferred = None
        finally:
            self._running = False
        if self.on_usage_changed is not None:
            self.on_usage_changed()

    async def compact_history(
        self,
        *,
        focus: str | None = None,
        reason: CompactionReason = 'manual',
        capabilities: Sequence[AgentCapability[DepsT]] = (),
    ) -> CompactionRunResult:
        """Compact the retained history through the session's agent, committing only when compacted.

        Mirrors `prompt` setup (model resolution, settings, instructions, workspace, and bound delegations) so
        compaction sees the same request context as a turn. Commits and persists the result only when at least
        one capability compacts (`result.compactions` is non-empty).
        """
        if self._running:
            raise RuntimeError('Cannot compact a running conversation')
        self._running = self._in_turn = True
        committed = False
        try:
            with (
                session_context(self.summary.id),
                self._folder_authority(),
                self.delegations.bind() if self.delegations is not None else nullcontext(),
            ):
                models = await self._models()
                run_model, run_capabilities = self._bind(models)
                await self._add_local_workspace(run_capabilities)
                run_capabilities.extend(capabilities)
                result = await self.agent.compact_history(
                    self._messages,
                    focus=focus,
                    reason=reason,
                    conversation_id=self.summary.id,
                    model=run_model,
                    instructions=self._user_instructions if self.agent is self._base_agent else None,
                    deps=self.deps,
                    model_settings=self._run_settings(models),
                    usage_limits=self.usage_limits,
                    capabilities=run_capabilities,
                )
                if result.compactions:
                    await self._persist_messages(result.all_messages())
                    committed = True
        except Exception as exc:
            self._report_setup_errors(exc)
            raise
        finally:
            self._running = False
            await self._end_turn_models()
        if committed:
            if self.on_usage_changed is not None:
                self.on_usage_changed()
            release_freed_memory_soon()
        return result

    async def resume(
        self,
        conversation_id: str,
        *,
        allow_other_workspace: bool = False,
        record: bool = True,
        unarchive: bool = True,
        continuation: Continuation | None = None,
    ) -> str:
        """Restore a saved head without invoking the model or replaying tools.

        A session another live process is running is not taken over: this one continues the newest listed
        fork of it that no other process runs, else a new saved fork of its newest saved state, while the
        original keeps running.

        `record=False` leaves the `conversation resumed` UI event to a later `record_resumed()`, and showing
        the history to the caller, for a startup restore that runs before the observability plugin subscribes
        and plugin renderers load. `unarchive=False` leaves an
        archived session archived, for a restore that continues in a fork of it. One another live session
        of this Pax holds raises `ValueError`. `continuation` is what `continuation(conversation_id)` returned to a
        caller that claimed it already, so it is not looked up again.
        """
        continuation = continuation or await self.continuation(conversation_id)
        with self.claim(continuation.conversation_id):
            notice = await self._restore(
                continuation.conversation_id,
                allow_other_workspace=allow_other_workspace,
                record=record,
                unarchive=unarchive,
                busy=continuation.busy,
            )
        # Restoring parsed the whole saved history, and the one it replaced is freed.
        release_freed_memory_soon()
        await self._publish()
        if record and self.on_resumed is not None:
            await self.on_resumed()
        return notice

    async def continuation(self, conversation_id: str) -> Continuation:
        """What `resume` restores for `conversation_id`: it, or a new fork of it, or the existing fork it continues.

        A caller that claims the conversation before resuming it claims this one, since `resume` does.
        """
        if self.conversations is None or (conversation_id == self.summary.id and self._unsaved_turn):
            return Continuation(conversation_id=conversation_id)
        try:
            saved = await self.conversations.get(conversation_id=conversation_id)
        except LookupError:
            return Continuation(conversation_id=conversation_id)  # `resume` raises it.
        return await continuing_fork(self.conversations, saved.summary) or Continuation(conversation_id=conversation_id)

    def record_resumed(self) -> None:
        """Record the `conversation resumed` UI event for the last restore."""
        if self._record_resumed is not None:
            self._record_resumed()

    async def _restore(
        self,
        conversation_id: str,
        *,
        allow_other_workspace: bool,
        record: bool,
        unarchive: bool,
        busy: SessionConflict | None = None,
    ) -> str:
        """Restore `conversation_id`, or a new fork of it when a live process runs it.

        `busy` tells why the conversation asked for could not be continued, when this is an existing fork of it.
        """
        if self._running:
            raise RuntimeError('Cannot resume during a running conversation')
        self._running = True
        try:
            if self.conversations is None:
                raise ValueError('Session persistence is not configured')
            await self._flush_unsaved_turn()
            saved = await self.conversations.get(conversation_id=conversation_id)
            if not allow_other_workspace:
                self.check_workspace(saved.summary.workspace)
            # Forking a fork again for a stale mark would pile up copies.
            forking = None if stale_fork_mark(saved.summary) else busy_conflict(saved.summary)
            messages, warning, pending = await self._restore_messages(saved.summary, saved.messages, forking=forking)
            summary = saved.summary
            notice = f'Resumed {summary.title} ({summary.id}).{warning}'
            if busy is not None:
                notice = (
                    f'{busy} Resumed its existing fork instead: {summary.title} ({summary.id}). '
                    f'The original keeps running there and may still change files.{warning}'
                )
            if unarchive and forking is None and summary.archived_at is not None:
                # The session being worked in is listed again. Saving new content lists one archived while open
                # in another Pax again.
                await self.conversations.set_archived(conversation_id=summary.id, archived=False)
                summary = replace(summary, archived_at=None)
            if forking is not None:
                # Recording the source makes this copy the one resuming the source continues next time.
                copy = replace(fork_summary(saved.summary), forked_from=saved.summary.id)
                summary = await self.conversations.save(summary=copy, messages=messages)
                await self._copy_repl(saved.summary.id, summary.id)
                notice = (
                    f'{forking} Resumed a fork of it instead: {summary.title} ({summary.id}). '
                    'The original keeps running there and may still change files. No tools were replayed.'
                )
            assert self.auxiliary_store is not None
            loaded_auxiliary = await self.auxiliary_store.get(summary.id)
            self._messages = list(messages)
            self._pending_deferred = None if pending is None else pending.requests
            # `_restore_turn` already flagged a cancelled row for cleanup; don't clobber that here.
            self._pending_checkpoint = self._pending_checkpoint or (pending is not None and forking is None)
            self.summary = summary
            self._auxiliary_usage = {entry.source: entry for entry in loaded_auxiliary}
            self.unread_steering = []
            self._record_resumed = partial(
                telemetry.record,
                'conversation resumed',
                outcome=saved.summary.outcome,
                messages=len(messages),
                other_workspace=saved.summary.workspace != self.workspace,
                forked=forking is not None,
            )
            if record:
                self.record_resumed()
            # Keep the caller's current model and approval configuration. Saved models are informational.
            return notice
        finally:
            self._running = False

    async def _restore_messages(
        self,
        summary: ConversationSummary,
        saved_messages: list[ModelMessage],
        *,
        forking: SessionConflict | None,
    ) -> tuple[list[ModelMessage], str, PendingDeferred | None]:
        """Resolve restored messages, notice suffix, and matching pending deferred state for `summary`."""
        pending = await self._load_pending_deferred(summary, forking=forking)
        if pending is not None:
            return pending.messages, pending_notice(pending.requests), pending
        messages = saved_messages
        if summary.outcome == 'running' and summary.run_id and self.step_store:
            snapshot = await self.step_store.latest_snapshot(run_id=summary.run_id, include_interrupted=True)
            if snapshot is not None:
                messages = snapshot.messages
        if summary.outcome in ('running', 'failed', 'cancelled'):
            return (
                interrupted_history(messages),
                ' Interrupted session: inspect external effects before continuing. No tools were replayed.',
                None,
            )
        return messages, '', None

    async def _load_pending_deferred(
        self, summary: ConversationSummary, *, forking: SessionConflict | None
    ) -> PendingDeferred | None:
        """Return matching pending deferred state for an inactive interrupted run; `None` otherwise."""
        if forking is not None or not summary.run_id or self.pending_deferred_store is None:
            return None
        pending = await self.pending_deferred_store.get(summary.id)
        if pending is None or pending.run_id != summary.run_id:
            return None
        if pending.cancelled:
            # A settled (cancelled) row is never restored, but flag it so the next turn-path clear
            # deletes it instead of leaving it in the table forever (its outcome is already interrupted).
            self._pending_checkpoint = True
            return None
        if summary.outcome != 'running':
            return None
        self._pending_checkpoint = True
        return pending

    def check_workspace(self, workspace: str) -> None:
        """Refuse a conversation from another directory unless the `/resume` browser confirmed it."""
        if workspace != self.workspace:
            raise ValueError(f'Session belongs to {workspace}. Select it in /resume to confirm.')

    async def _with_checkout(self, summary: ConversationSummary) -> ConversationSummary:
        """`summary` with the Git checkout of this session's directory, so browsers can group it once that is gone.

        Git is read once, off the event loop. A session resumed from another directory keeps the checkout it saved.
        """
        if summary.workspace != self.workspace:
            return summary
        if self._identity is None:
            self._identity = await to_thread.run_sync(project_identity, self.workspace)
        checkout = git_checkout(self._identity)
        return summary if checkout is None else replace(summary, checkout=checkout)

    def _mark_interrupted(self) -> None:
        self._messages = interrupted_history(self._messages)

    async def _save_turn(self, *, outcome: Literal['running', 'completed', 'failed', 'cancelled']) -> None:
        if self.conversations is None:
            return
        self.summary = await self.conversations.save(
            summary=replace(self.summary, outcome=outcome, model=self.model, owner_pid=None), messages=self._messages
        )
        self._unsaved_turn = False

    async def _save_completed_turn(self) -> None:
        """Save a finished turn; while another Pax holds the database too long, keep it to save later instead.

        The run finished, so a locked database doesn't fail the turn: the next save, such as the next prompt's,
        before switching conversations, or `save_unsaved_turn` when the session closes, writes the whole history,
        this turn included.
        """
        try:
            await self._save_turn(outcome='completed')
        except sqlite3.OperationalError as exc:
            if not is_lock_error(exc):
                raise
            self._unsaved_turn = True
            # Below `WARNING`, so `logging` does not print it over the live display.
            logging.getLogger(__name__).info('Could not save the finished turn yet; will retry: %s', exc)

    async def _flush_unsaved_turn(self) -> None:
        """Save a deferred finished turn before replacing this conversation, failing if the database is still locked."""
        if self._unsaved_turn:
            await self._save_turn(outcome='completed')

    async def save_unsaved_turn(self) -> None:
        """Save the last finished turn if the database was locked when it ended; it stays unsaved if it still is."""
        if not self._unsaved_turn:
            return
        try:
            await self._save_turn(outcome='completed')
        except sqlite3.OperationalError as exc:
            if not is_lock_error(exc):
                raise
            logging.getLogger(__name__).error('Could not save the last finished turn: %s', exc)

    async def resolved_model(self) -> Model | str | None:
        """The selected model after `resolve_model`, else the agent's own (Pax's default).

        A capability that selects a model can replace that default per request, so a run may use another.
        It isn't entered: `async with` it around requests made outside a turn, so its client closes after them, unless
        no model is chosen: the agent's own may be in use by a run or task, so never enter that one.
        """
        if self.model is None:
            return self.agent.model
        model = self.resolve_model(self.model)
        return await model if isinstance(model, Awaitable) else model

    def _run_settings(self, models: Sequence[str]) -> AgentModelSettings[DepsT] | None:
        """`model_settings` for requests on this session's model only: any of `models`, else the agent's own."""
        settings = self.model_settings
        own = self.agent.model
        names = set(models) or ({own if isinstance(own, str) else own.model_name} if own is not None else set())
        if settings is None or not names:
            return settings

        def for_own_model(ctx: RunContext[DepsT]) -> ModelSettings:
            if _requested_model(ctx) not in names:
                return ModelSettings()
            return settings(ctx) if callable(settings) else settings

        return for_own_model

    async def _models(self) -> Sequence[str]:
        """What the selected model runs on, in order, as `expand_model` lists it; none for the agent's own."""
        if self.model is None:
            return ()
        models = self.expand_model(self.model)
        return await models if isinstance(models, Awaitable) else models

    def _bind(self, models: Sequence[str]) -> tuple[str | None, list[AgentCapability[DepsT]]]:
        """The model to pass to the next run and its run-level capabilities, rebinding a stock agent first.

        The run starts on the first of `models`, from `_models`, and falls back through the rest with a
        `SelectionFallback`. A stock agent binds it with `SessionModels`, so delegated tasks fall back too.
        """
        selected = models[0] if models else None
        selection: list[AgentCapability[DepsT]] = []
        if selected is not None:
            selection.append(SessionModels[DepsT](self._resolve_model_id))
        if len(models) > 1:
            selection.append(SelectionFallback[DepsT](*models))
        run_model = selected
        capabilities = [*self.plugins, *selection]
        if isinstance(self._base_agent, StockAgent):
            # Pax's default is the agent's own model, so a capability that selects one wins.
            agent_model = None if self.model_chosen else selected
            if agent_model is not None:
                run_model = None
            # What `selection` binds: `SessionModels` for any selection, and the chain behind its fallback.
            bound_selection = (selected is not None, tuple(models) if len(models) > 1 else ())
            if (
                agent_model != self._bound_model
                or bound_selection != self._bound_selection
                or len(self.plugins) != len(self._bound_plugins)
                or any(new is not old for new, old in zip(self.plugins, self._bound_plugins))
            ):
                instructions = Capability[DepsT](instructions=self._user_instructions)
                self.agent = self._base_agent.with_plugins([*self.plugins, *selection, instructions], model=agent_model)
                self._bound_plugins = tuple(self.plugins)
                self._bound_model = agent_model
                self._bound_selection = bound_selection
            # Already bound to the stock agent, including delegation and guardrails.
            capabilities = []
        return run_model, [*capabilities, *self._per_run_capabilities()]

    def _per_run_capabilities(self) -> list[AgentCapability[DepsT]]:
        """What each run adds whether or not the agent is rebound: model defaults and windows, project instructions."""
        capabilities: list[AgentCapability[DepsT]] = []
        if self.model_defaults is not None:
            capabilities.append(ModelDefaults[DepsT](self.model_defaults))
        if self.saved_context_window is not None:
            capabilities.append(SavedContextWindows[DepsT](self.saved_context_window))
        if (project_instructions := self.project_instructions()) is not None:
            capabilities.append(project_instructions)
        return capabilities

    def _user_instructions(self) -> str | None:
        return self.instructions or None

    async def _resolve_model_id(self, ctx: ModelResolutionContext[DepsT], model_id: str) -> Model | None:
        return await self._session_model(model_id)

    async def _session_model(self, model_id: str) -> Model | None:
        """What `resolve_model_name` makes of `model_id`, entered until the turn ends; the running turn reuses it.

        A task prompt's go on its own stack; others outside a turn close with the next turn or the session.
        """
        own = _TASK_MODELS.get()
        async with self._models_lock:
            # Read once: the turn may end, swapping `_models_stack`, while the model resolves.
            stack = own or self._models_stack
            if (task := DelegationTasks.child_id()) is not None:
                self._stack_tasks.setdefault(stack, set()).add(task)
            if own is None and (model := self._resolved.get(model_id)) is not None:
                return model
            if (model := await resolve_model_name(self.resolve_model, model_id)) is None:
                return None
            model = await stack.enter_async_context(model)
            if own is None and self._in_turn and stack is self._models_stack:
                self._resolved[model_id] = model
            return model

    def _task_ids(self, *, running: bool) -> frozenset[str]:
        # `delegations` is the process-wide owner: a task started before a `/new` or `/resume` belongs to
        # another conversation yet may run on this session's models.
        records = self.delegations.records.values() if self.delegations is not None else ()
        return frozenset(r.id for r in records if not running or r.status == 'running')

    async def _end_turn_models(self) -> None:
        self._in_turn = False
        stack, known = self._models_stack, self._models_known
        self._models_stack, self._models_known, self._resolved = AsyncExitStack(), self._task_ids(running=False), {}
        await self._settle_models(stack, known)

    async def _settle_models(self, stack: AsyncExitStack, known: frozenset[str]) -> None:
        """Retire `stack` for the tasks not in `known` still running, then close each retired stack none of whose tasks runs.

        A task that started before `stack` opened runs on its models only if it resolved one onto it (`_stack_tasks`).
        """
        self._retired_models.append((stack, self._task_ids(running=True) - known))
        with move_on_after(5, shield=True):
            await self._close_retired_models()

    async def _close_retired_models(self, *, all_of_them: bool = False) -> None:
        """Close retired stacks one at a time, logging a failure: it's housekeeping, never the turn's or the caller's error.

        A stack whose recorded tasks still run stays, unless `all_of_them`. One not reached before a
        timeout stays for the next turn end or session close.
        """
        async with self._models_lock:
            index = 0
            while index < len(self._retired_models):
                stack, tasks = self._retired_models[index]
                # Read per stack: one retired while an earlier one closed may hold tasks started since.
                if not all_of_them and (tasks | self._stack_tasks.get(stack, set())) & self._task_ids(running=True):
                    index += 1
                    continue
                del self._retired_models[index]
                self._stack_tasks.pop(stack, None)
                try:
                    await stack.aclose()
                except Exception:
                    logging.getLogger(__name__).warning('Could not close a retired model', exc_info=True)

    async def close_models(self) -> None:
        """Close the models this session resolved, as when it ends."""
        self._retired_models.append((self._models_stack, frozenset()))
        self._models_stack, self._resolved = AsyncExitStack(), {}
        await self._close_retired_models(all_of_them=True)

    def steer(self, text: str, *, images: Sequence[BinaryContent] = ()) -> bool:
        """Deliver input to the active run, or decline when no run is accepting input."""
        if not self._accepting_steering:
            return False
        # A blank text beside images is left out: some providers reject an empty text block.
        content: Sequence[UserContent] = [*([text] if text or not images else []), *images]
        request = ModelRequest(parts=[UserPromptPart(content if images else text)], metadata={STEERING: True})
        if self._run_context is None:
            self._pending_steering.append(request)
        else:
            self._run_context.enqueue(request, priority='asap')
        return True

    async def run_in_monty(self, code: str) -> MontyCell:
        """Run `code` as a `run_code` cell in Monty, outside the conversation; see `monty_cells`.

        The cell runs with the session's tools and capabilities, so code mode must be on for it to
        find `run_code`. The next prompt tells the model what ran.
        """
        if self._running:
            raise RuntimeError('A turn is running. Run Monty cells between turns.')
        cell = MontyCell(code=code)
        self._running = self._in_turn = True
        try:
            with session_context(self.summary.id), self._folder_authority():
                _, capabilities = self._bind(await self._models())
                await self._add_local_workspace(capabilities)
                await self.agent.run(
                    "Run the user's Monty cell.",
                    output_type=str,
                    deps=self.deps,
                    model=cell.model(),
                    message_history=[],
                    conversation_id=self.summary.id,
                    capabilities=capabilities,
                    metadata={MONTY_CELL: True},
                    event_stream_handler=self._stream,
                )
        finally:
            self._run_context = self._last_context = None
            self._running = False
            await self._end_turn_models()
        self._monty_notes.append((self.summary.id, cell.note()))
        return cell

    async def prompt_task(self, *, agent_name: str, task_id: str, text: str) -> None:
        """Resume a finished task with `text` as the user's message, outside the conversation; see `task_prompts`.

        Returns once the task settles, and raises `ValueError` with the delegate tool's reason when it
        refuses to resume the task. The conversation's history and turns are left as they are, so
        this may run beside a turn.
        """
        if self.delegations is None:
            raise RuntimeError('This session delegates no tasks.')
        script = TaskPrompt(agent_name=agent_name, task_id=task_id, text=text)
        known = self._task_ids(running=False)
        token = _TASK_MODELS.set(models := AsyncExitStack())
        try:
            with session_context(self.summary.id), self._folder_authority(), self.delegations.bind():
                run_model, capabilities = self._bind(await self._models())
                capabilities.append(script)
                await self._add_local_workspace(capabilities)
                await self.agent.run(
                    "Resume the user's task.",
                    output_type=str,
                    deps=self.deps,
                    # The session's model, which a task that inherits its parent's runs on.
                    model=run_model,
                    message_history=[],
                    conversation_id=self.summary.id,
                    capabilities=capabilities,
                    usage_limits=self.usage_limits,
                    metadata={TASK_PROMPT: True},
                )
        finally:
            _TASK_MODELS.reset(token)
            await self._settle_models(models, known)
        if script.refused is not None:
            raise ValueError(script.refused)

    @contextmanager
    def _folder_authority(self) -> Generator[None]:
        """Keep the folder and level that `_add_local_workspace` sets for `folder_authority` to one run."""
        token = _FOLDER_AUTHORITY.set(_FOLDER_AUTHORITY.get())
        try:
            yield
        finally:
            _FOLDER_AUTHORITY.reset(token)

    @property
    def configured_capabilities(self) -> list[AgentCapability[DepsT]]:
        """The agent's own capabilities and the ones a caller passed as `plugins`: what a run's workspace comes from."""
        return [*(agent_capabilities(self.agent) or ()), *self.plugins]

    @contextmanager
    def shell_line_scope(self) -> Generator[None]:
        """Give a `!` line's workspace, such as the sandbox's, the folder's trust, as a run's workspace gets it."""
        with self._folder_authority():
            set_folder_authority(self.workspace, self._authority(), None)
            yield

    def _authority(self) -> Authority:
        trust = self.trust or self.folder_trust
        return 'operator' if trust is None else trust.authority

    async def _add_local_workspace(self, capabilities: list[AgentCapability[DepsT]]) -> bool:
        """Add Pax's `LocalWorkspace` to a run's `capabilities` unless a configured one supplies it; whether it did.

        The agent's own `LocalWorkspace` in the folder Pax picked gets the same setup (`agent_workspace`). With
        `agent_folder` set (`--agent`), Pax adds none of its own and returns `False`. It reads `trust` once: its
        authority goes to the run's `folder_authority`, the agent's own workspace and Pax's.
        """
        configured = self.configured_capabilities
        authority = self._authority()

        async def path_authority_in(working_dir: Path | str) -> dict[str, Authority] | None:
            return await to_thread.run_sync(
                partial(
                    workspace_path_authority,
                    self.global_instruction_files(),
                    self.untrusted_paths(),
                    working_dir=working_dir,
                    authority=authority,
                )
            )

        session_paths = await path_authority_in(self.workspace)
        set_folder_authority(self.workspace, authority, session_paths)
        folder = folder_pax_picked(Path(self.workspace), agent_folder=self.agent_folder)
        path_authority = session_paths if folder == Path(self.workspace) else await path_authority_in(folder)
        own = await to_thread.run_sync(
            partial(
                agent_workspace,
                configured,
                folder,
                self._messages,
                run_level=self.plugins,
                authority=authority,
                path_authority=path_authority,
            )
        )
        self._set_up_root = None
        if own is not None:
            capabilities.append(own)
            inner = own
            while isinstance(inner, WrapperCapability):
                inner = inner.wrapped
            self._set_up_root = folder, os.path.normpath(cast('LocalWorkspace[DepsT]', inner).working_dir)
        if self.agent_folder is not None:
            return False
        if (
            local := local_workspace(
                configured, self.workspace, self._messages, authority=authority, path_authority=path_authority
            )
        ) is None:
            return False
        capabilities.append(local)
        return True

    def linked_root(self, folder: Path) -> str | None:
        """The root of the agent's own workspace the last run set up for `folder`, which the footer can't resolve."""
        return self._set_up_root[1] if self._set_up_root and self._set_up_root[0] == folder else None

    def _take_monty_notes(self) -> list[str]:
        """The notes for cells run in this conversation since the last prompt; others are dropped."""
        notes = [note for conversation_id, note in self._monty_notes if conversation_id == self.summary.id]
        self._monty_notes.clear()
        return notes

    def _prompt_content(self, text: str | None, images: Sequence[BinaryContent]) -> str | Sequence[UserContent] | None:
        """What a prompt sends: `text` and `images`, after the notes on the cells run since the last prompt."""
        content: str | Sequence[UserContent] | None = [*([text] if text else []), *images] if images else text
        if content is not None and (notes := self._take_monty_notes()):
            # Monty holds what the user's cells did; tell the model before this prompt.
            content = [*notes, *([content] if isinstance(content, str) else content)]
        return content

    async def _bind_prompt(
        self, text: str | None, previous: Sequence[ModelMessage], models: Sequence[str]
    ) -> tuple[str | None, list[AgentCapability[DepsT]], Literal['new'] | None]:
        """`_bind` for a prompt, plus its task reports and Pax's `LocalWorkspace`, and the run's `workspace`.

        The `workspace` is `'new'` when `previous` last worked in a local directory none of the run's `LocalWorkspace`s
        has as its root. With `usage_limits` (`run.request_limit`), the last request the limits allow answers instead
        of raising — except when the sole run-level capability is a non-deferred `CombinedCapability` subclass, where
        appending the fallback would make core flatten its overrides (#16708).
        """
        run_model, capabilities = self._bind(models)
        if self.delegations is not None:
            capabilities.append(
                DelegationReports(
                    self.delegations,
                    conversation_id=self.summary.id,
                    priority='asap' if text is None else 'when_idle',
                )
            )
        workspace: Literal['new'] | None = None
        roots: set[str] | None = None
        if await self._add_local_workspace(capabilities):
            roots = {self.workspace}
        elif self.agent_folder is not None and supplies_workspace(self.configured_capabilities):
            roots = local_workspace_roots(self.configured_capabilities)
        if roots is not None and _stale_local_workspace(previous, roots):
            # A conversation resumed from another directory: work in this session's.
            workspace = 'new'
        if self.usage_limits is not None and not _would_flatten_group(capabilities):
            capabilities.append(_FallbackWrapUp[DepsT]())
        return run_model, capabilities, workspace

    async def _save_running_turn(
        self, *, run_id: str, text: str | None, previous: Sequence[ModelMessage], submitted: Sequence[ModelMessage]
    ) -> None:
        if self.conversations is None:
            return
        candidate = replace(self.summary, run_id=run_id, owner_pid=os.getpid(), model=self.model)
        if self.summary.revision == 0:
            candidate = replace(candidate, title=_first_title(text))
        accepted: list[ModelMessage] = [*previous, *submitted]
        self.summary = await self.conversations.save(
            summary=await self._with_checkout(replace(candidate, outcome='running')), messages=accepted
        )
        # `accepted` holds every earlier turn, one left unsaved by a locked database included.
        self._unsaved_turn = False
        self._messages = accepted

    async def prompt(self, text: str | None, *, images: Sequence[BinaryContent] = ()) -> AgentRunResult[OutputT]:
        """Execute the complete native agent loop, including tool calls."""
        if self._running:
            raise RuntimeError('A conversation can only run one prompt at a time')
        content = self._prompt_content(text, images)
        submitted = [ModelRequest(parts=[UserPromptPart(content)])] if content is not None else []
        pending, self._pending_deferred = self._pending_deferred, None
        deferred_results = unanswered_deferred_results(pending) if pending is not None and content is not None else None
        self._running = self._in_turn = True
        self._accepting_steering = True
        with session_context(self.summary.id), self._folder_authority():
            try:
                previous = self._messages
                run_id = str(uuid4())
                await self._begin_turn(
                    run_id=run_id,
                    text=text,
                    content=content,
                    previous=previous,
                    submitted=submitted,
                    pending=pending,
                    deferred_results=deferred_results,
                )
                with (
                    capture_run_messages() as messages,
                    self.delegations.bind() if self.delegations is not None else nullcontext(),
                ):
                    try:
                        # The first save titles a new conversation. Inside the handlers below, so a
                        # failed or cancelled observer still finalizes the `running` head saved above.
                        await self._publish()
                        models = await self._models()
                        run_model, capabilities, workspace = await self._bind_prompt(text, previous, models)
                        self._tracking_deferred = True
                        # With a restored checkpoint, gate its calls at `wrap_tool_execute` (strict delete
                        # after approval, before execution) via the run-level capabilities, so the agent's
                        # bound plugins (incl. the approval handler) keep their place.
                        capabilities = self._gate_restored_calls(capabilities, pending)
                        result = await self.agent.run(
                            content,
                            deps=self.deps,
                            model=run_model,
                            model_settings=self._run_settings(models),
                            # Run-level, not a capability: composing one more would split a plugin group that
                            # supplies the workspace into its members. A rebuilt stock agent has them bound already.
                            instructions=self._user_instructions if self.agent is self._base_agent else None,
                            retries={'tools': self.tool_retries} if self.tool_retries is not None else None,
                            message_history=previous,
                            conversation_id=self.summary.id,
                            run_id=run_id,
                            capabilities=capabilities,
                            workspace=workspace,
                            usage_limits=self.usage_limits,
                            event_stream_handler=self._stream,
                            deferred_tool_results=deferred_results,
                        )
                        self._accepting_steering = False
                        self._messages = result.all_messages()
                        await self._save_completed_turn()
                        await self._clear_pending_deferred()
                        return result
                    except get_cancelled_exc_class() as cancelled:
                        self._accepting_steering = False
                        # Core captures partial responses and tool results during cleanup.
                        # If cancellation precedes graph startup, retain at least the prompt.
                        self._messages = messages or [*previous, *submitted]
                        self._mark_interrupted()
                        await self._settle_pending_checkpoint()
                        try:
                            with move_on_after(5, shield=True):
                                await self._save_turn(outcome='cancelled')
                        except Exception as exc:  # noqa: BLE001 -- persistence failure must not swallow cancellation.
                            cancelled.add_note(f'Could not save cancelled turn: {exc}')
                            logging.getLogger(__name__).error('Could not save cancelled turn: %s', exc)
                        raise
                    except Exception as exc:
                        self._accepting_steering = False
                        self._report_setup_errors(exc)
                        await self._clear_pending_deferred()
                        if self.conversations is not None:
                            self._messages = messages or self._messages
                            self._mark_interrupted()
                            await self._save_turn(outcome='failed')
                        raise
            finally:
                self._tracking_deferred = False
                self._gating_ids = None
                self._checkpoint_ids = frozenset()
                self._accepting_steering = False
                self.unread_steering = self._unread_steering()
                self._run_context = self._last_context = None
                self._pending_steering.clear()
                self._running = False
                await self._end_turn_models()
                # Saving and snapshotting the turn serialized the whole history, and glibc keeps what that freed.
                release_freed_memory_soon()

    async def _begin_turn(
        self,
        *,
        run_id: str,
        text: str | None,
        content: str | Sequence[UserContent] | None,
        previous: Sequence[ModelMessage],
        submitted: Sequence[ModelMessage],
        pending: DeferredToolRequests | None,
        deferred_results: DeferredToolResults | None,
    ) -> None:
        """Persist the running turn head and keep any pending deferred checkpoint aligned with `run_id`."""
        if pending is None or content is not None:
            await self._clear_pending_deferred()
        # A prompt submitted over a restored pause is kept in the running head: if run setup fails before
        # core incorporates it, the failure handler still has it (and a crash keeps it) instead of dropping it.
        await self._save_running_turn(run_id=run_id, text=text, previous=previous, submitted=submitted)
        if pending is not None and content is None and self.pending_deferred_store is not None:
            with move_on_after(5, shield=True):
                await self.pending_deferred_store.save(
                    self.summary.id, run_id=run_id, requests=pending, messages=previous
                )
                self._pending_checkpoint = True

    async def _clear_pending_deferred(self) -> None:
        """Drop the checkpoint after a turn settles, without failing the turn on a locked database.

        Turns that never paused skip the table entirely (`_pending_checkpoint`); a lock here only defers
        the cleanup to the next turn, mirroring `_save_completed_turn`.
        """
        if self.pending_deferred_store is not None and self._pending_checkpoint:
            # A settle that lost to a lock left the row pending (flag held); retry it now that the turn
            # is over, so a cancelled pause is never re-asked on the next restart. Only a row still in
            # `pending` state needs settling — an already-`cancelled` row is deleted, not just re-settled.
            # `get`/`settle` degrade on lock (return `None`/`False`), so a locked store simply defers
            # to the next turn's clear, mirroring `_save_completed_turn`.
            pending = await self.pending_deferred_store.get(self.summary.id)
            if pending is None or pending.cancelled:
                await self._delete_pending_checkpoint()
            elif await self.pending_deferred_store.settle(self.summary.id):
                # Settled after a lock lost the first attempt; delete the now-cancelled row.
                await self._delete_pending_checkpoint()

    async def _settle_pending_checkpoint(self) -> None:
        """Settle the saved pause after a user cancel, so restart never re-asks it; a no-op without a checkpoint.

        Settle only (row survives as `cancelled`): restarting then flags it for deletion on the next
        turn-path clear instead of restoring it. Deleting here would erase that settle.
        """
        if self._pending_checkpoint and self.pending_deferred_store is not None:
            if await self.pending_deferred_store.settle(self.summary.id):
                self._pending_checkpoint = False

    def _gate_restored_calls(
        self, capabilities: list[AgentCapability[DepsT]], pending: DeferredToolRequests | None
    ) -> list[AgentCapability[DepsT]]:
        """Prepend the checkpoint gate for a restored pause, so its calls delete the row before executing."""
        if not (self._pending_checkpoint and self.pending_deferred_store is not None and pending is not None):
            return capabilities
        restored_ids = frozenset(c.tool_call_id for c in (*pending.approvals, *pending.calls))
        self._gating_ids = restored_ids
        gate = _PendingCheckpointGate[DepsT](self._delete_checkpoint_row, restored_ids)
        if _would_flatten_group(capabilities):
            # Sole non-deferred `CombinedCapability` subclass (#16708): appending a second run-level
            # capability would make core flatten the group and discard its overrides (incl.
            # `get_workspace`). Wrap the group behind the gate instead of a sibling, so its own
            # composition (and workspace) survives and the delete still precedes execution.
            sole = cast('AbstractCapability[DepsT]', capabilities[0])
            return [_GateAroundGroup(wrapped=sole, gate=gate)]
        return [gate, *capabilities]

    async def _delete_checkpoint_row(self) -> None:
        """Strictly delete the checkpoint row; lock errors propagate so no approved call executes."""
        store = self.pending_deferred_store
        assert store is not None
        await store.delete(self.summary.id)
        self._pending_checkpoint = False

    async def _delete_pending_checkpoint(self) -> None:
        """Delete the checkpoint row, logging and retrying later when the database is locked by another Pax."""
        store = self.pending_deferred_store
        assert store is not None
        try:
            await store.delete(self.summary.id)
        except sqlite3.OperationalError as exc:
            if not is_lock_error(exc):
                raise
            logging.getLogger(__name__).info('Could not delete the answered pending pause yet; will retry: %s', exc)
        else:
            self._pending_checkpoint = False

    def _unread_steering(self) -> list[str]:
        pending = self._last_context.pending_messages if self._last_context is not None else None
        queued = [message for entry in pending or () for message in entry.messages]
        return [
            _steering_text(part)
            for request in (*self._pending_steering, *queued)
            if isinstance(request, ModelRequest) and (request.metadata or {}).get(STEERING)
            for part in request.parts
            if isinstance(part, UserPromptPart)
        ]

    def _report_setup_errors(self, error: BaseException) -> None:
        """Tell `on_setup_error` about each setup failure from one of this session's guards; the turn still fails."""
        if self.on_setup_error is None:
            return
        for setup_error in setup_errors(error) or ():
            if raised_here(self.plugins, setup_error):
                self.on_setup_error(setup_error)

    async def _context_window(self, ctx: RunContext[DepsT]) -> int | None:
        """The streamed request's window: the one `/model settings` saved for its model, else its profile's."""
        if self.saved_context_window is not None:
            name = _requested_model(ctx)
            if saved := await to_thread.run_sync(self.saved_context_window, name, abandon_on_cancel=True):
                return saved
        return ctx.model.context_window

    async def _stream(self, ctx: RunContext[DepsT], events: AsyncIterable[AgentStreamEvent]) -> None:
        self._accepting_steering = True
        self._run_context = self._last_context = ctx
        for request in self._pending_steering:
            ctx.enqueue(request, priority='asap')
        self._pending_steering.clear()
        if self.on_context_window is not None and (window := await self._context_window(ctx)):
            self.on_context_window(window)
        # Preserve a supplied agent's handler instead of replacing its observers.
        handler = self.agent.event_stream_handler
        try:
            if handler is not None:
                await handler(ctx, self._observed(ctx, events))
            else:
                async for _ in self._observed(ctx, events):
                    pass
        finally:
            self._accepting_steering = False
            self._run_context = None

    async def _observed(
        self, ctx: RunContext[DepsT], events: AsyncIterable[AgentStreamEvent]
    ) -> AsyncIterable[AgentStreamEvent]:
        """`events` as they pass, reported to the observers the shell set.

        `on_usage` hears of each new response, `on_context_usage` of the context size, `on_stream_event` of each event.
        """
        reported: ModelResponse | None = None
        async for event in events:
            if self.on_usage is not None:
                reported = self._report_usage(self.on_usage, ctx.messages, reported)
            if self.on_context_usage is not None:
                _report_context_usage(ctx.messages, self.on_context_usage)
            if self._tracking_deferred and self.pending_deferred_store is not None:
                await self._record_deferred(ctx, event)
            if self.on_stream_event is not None:
                await self.on_stream_event(event)
            yield event
        self._accepting_steering = False
        self._run_context = None

    def _report_usage(
        self,
        on_usage: Callable[[Sequence[ModelMessage]], None],
        messages: list[ModelMessage],
        reported: ModelResponse | None,
    ) -> ModelResponse | None:
        """Report a newly-seen latest response to `on_usage`, returning the newest reported response."""
        latest = next((m for m in reversed(messages) if isinstance(m, ModelResponse)), None)
        if latest is not None and latest is not reported:
            on_usage(messages)
            return latest
        return reported

    async def _record_deferred(self, ctx: RunContext[DepsT], event: AgentStreamEvent) -> None:
        """Checkpoint pending deferred requests, and drop them once the inline answer settles them."""
        assert self.pending_deferred_store is not None
        if isinstance(event, DeferredToolResultsEvent):
            await self._settle_saved_checkpoint(event)
        elif isinstance(event, DeferredToolRequestsEvent) and ctx.run_id is not None:
            # Checkpoint only when every call in the paused response is itself pending: a sibling that
            # already ran has no saved return yet, so resuming would silently re-execute it. Mixed
            # batches keep the interrupted-history fallback (no automatic tool replay).
            # Suppress when the gate already handled this pause: after a resumed approved call executes,
            # core re-emits a requests event for the same pause in the same run, and re-checkpointing
            # would resurrect the row the gate just strictly deleted.
            pending_ids = {c.tool_call_id for c in (*event.requests.approvals, *event.requests.calls)}
            paused = next((m for m in reversed(ctx.messages) if isinstance(m, ModelResponse)), None)
            if paused is None or not all(
                part.tool_call_id in pending_ids for part in paused.parts if isinstance(part, ToolCallPart)
            ):
                return
            # A gated pause's row was strictly deleted before execution; never re-checkpoint it.
            if self._gating_ids is not None and pending_ids <= self._gating_ids:
                return
            await self.pending_deferred_store.save(
                self.summary.id, run_id=ctx.run_id, requests=event.requests, messages=ctx.messages
            )
            self._pending_checkpoint = True
            self._checkpoint_ids = frozenset(pending_ids)

    async def _settle_saved_checkpoint(self, event: DeferredToolResultsEvent) -> None:
        """Delete a first-run checkpoint once its inline answer settles every saved call.

        The batch `DeferredToolResultsEvent` reaches this observer before core executes the settled
        calls, so a strict delete here is the pre-execution barrier for approved calls and removes
        the row for denied/failed ones that never reach `wrap_tool_execute`. A partial settle
        leaves the row for the still-pending calls.
        """
        if not self._pending_checkpoint:
            return
        settled = {*event.results.approvals, *event.results.calls}
        if self._checkpoint_ids and self._checkpoint_ids <= settled:
            await self._delete_checkpoint_row()
            self._checkpoint_ids = frozenset()
