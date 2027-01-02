"""Conversation state and run-scoped capability plugins."""

import asyncio
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import weakref
from collections import Counter
from collections.abc import AsyncIterable, Awaitable, Callable, Collection, Generator, Mapping, Sequence
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    AsyncExitStack,
    contextmanager,
    nullcontext,
    suppress,
)
from contextvars import ContextVar
from copy import copy as shallow_copy
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path, PurePath
from time import monotonic
from typing import TYPE_CHECKING, ClassVar, Generic, Literal, TypeVar, cast
from uuid import uuid4

from anyio import CancelScope, Lock, get_cancelled_exc_class, move_on_after, to_thread

from pydantic_ai import (
    Agent,
    AgentModelSettings,
    AgentRunResult,
    AgentStreamEvent,
    CompactionRunResult,
    ModelRequestNode,
    RunContext,
    SkipModelRequest,
    capture_run_messages,
)
from pydantic_ai._context_size import context_tokens
from pydantic_ai._workspace_outside_run import select_workspace_outside_run
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    AgentNode,
    Capability,
    CapabilityOrdering,
    CapabilityState,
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
from pydantic_ai.exceptions import FallbackExceptionGroup, ModelAPIError, RetryModelRequest, UserError
from pydantic_ai.messages import (
    SYNTHESIZED_TOOL_RETURN_METADATA_KEY,
    Authority,
    BinaryContent,
    CompactionReason,
    EnqueuedMessagesEvent,
    InstructionCapabilityPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    OperatorSource,
    OperatorText,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestContext, ModelResolutionContext, infer_model
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.output import OutputSpec
from pydantic_ai.settings import ModelSettings, merge_model_settings
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDefinition
from pydantic_ai.usage import UsageLimits
from pydantic_ai.workspaces import (
    LocalWorkspaceBackend,
    WindowsWorkspaceBackend,
    WorkspaceBackend,
    WorkspaceRef,
    host_realpath,
)
from pydantic_ai.workspaces._authority_paths import authority_layer
from pydantic_ai.workspaces.workspace import workspace_layers
from pydantic_ai_harness._workspace import WorkingDirWorkspace
from pydantic_ai_harness.background_tools import BackgroundTools, RunningCalls
from pydantic_ai_harness.compaction import ClampOversizedMessages
from pydantic_ai_harness.peers import Peers
from pydantic_ai_harness.shell import ShellJobWatcher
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
    SavedConversation,
    SessionConflict,
    SqliteSessionStore,
    ensure_inactive,
)
from pydantic_ai_harness.sub_agents import DelegationReports, DelegationTask, DelegationTasks
from pydantic_ai_harness.sub_agents._errors import classify_model_error
from pydantic_ai_harness.wrap_up_at_limits import WrapUpAtLimits
from pydantic_ai_pax.config import DEFAULT_UNTRUSTED_PATHS
from pydantic_ai_pax.config.project_settings import repository_directories
from pydantic_ai_pax.models.agent_settings import settings_beneath
from pydantic_ai_pax.models.context_window import ContextWindowModel
from pydantic_ai_pax.plugins import ConversationChanged, ConversationDeleted, ConversationDeletedReason
from pydantic_ai_pax.runtime.auxiliary_usage import (
    AuxiliaryUsage,
    AuxiliaryUsageStore,
    has_recorded_usage,
    merge_auxiliary_usage,
    usage_from_messages,
)
from pydantic_ai_pax.runtime.capability_guard import CapabilitySetupError, raised_here, setup_errors
from pydantic_ai_pax.runtime.git_command import without_api_keys
from pydantic_ai_pax.runtime.imported_history import with_imported_parts
from pydantic_ai_pax.runtime.interrupt_note import with_interrupt_note
from pydantic_ai_pax.runtime.memory import release_freed_memory_soon
from pydantic_ai_pax.runtime.model_cooldowns import ModelCooldowns
from pydantic_ai_pax.runtime.monty_cells import MONTY_CELL, MontyCell, MontyCellNotes, MontyCellPart
from pydantic_ai_pax.runtime.peer_input import PeerInbox
from pydantic_ai_pax.runtime.pending_deferred import (
    PendingCheckpoint,
    PendingDeferred,
    PendingDeferredStore,
    pending_notice,
    unanswered_deferred_results,
)
from pydantic_ai_pax.runtime.processes import git_executable
from pydantic_ai_pax.runtime.project_identity import ProjectIdentity, git_checkout, project_identity
from pydantic_ai_pax.runtime.project_instructions import ProjectInstructions
from pydantic_ai_pax.runtime.repl_state import ReplStates
from pydantic_ai_pax.runtime.search_index import SearchIndex
from pydantic_ai_pax.runtime.sessions_db import is_lock_error
from pydantic_ai_pax.runtime.task_prompts import TASK_PROMPT, TaskPrompt
from pydantic_ai_pax.runtime.workspace_trust import (
    WorkspaceTrust,
    folder_pax_picked,
    local_workspace_roots,
    registered_capabilities,
    registered_local_workspaces,
    trust_scope,
    works_in,
)
from pydantic_ai_pax.runtime.write_diffs import SqliteWriteDiffs, WriteDiff, WriteDiffs
from pydantic_ai_pax.ui import telemetry
from pydantic_ai_pax.ui.prompt.interrupts import CancelStage
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

if TYPE_CHECKING:
    from pydantic_ai.models.openai import OpenAIResponsesModelSettings

DepsT = TypeVar('DepsT')
OutputT = TypeVar('OutputT')

STEERING = 'pax_steering'
"""Request metadata marking the user's steering message, so a UI can tell it from input a capability enqueues."""
FORMER_STEERING = 'clai2_steering'
"""`STEERING` in histories saved before the `pax_` name."""
_CURRENT_SESSION_ID: ContextVar[str | None] = ContextVar('pax_session_id', default=None)


@dataclass(kw_only=True)
class TurnFailurePart(InstructionCapabilityPart, namespace='pax', name='turn_failure'):
    """Record why the preceding turn failed so the model sees it after a failure, model switch, or restart."""


def _append_turn_failure(
    messages: list[ModelMessage], exc: Exception, *, model_name: str | None, run_id: str
) -> list[ModelMessage]:
    """Attach a framework-authored failure notice to the failed turn without adding a new user turn."""
    classified = classify_model_error(exc, model_name=model_name, absolute=True)
    if classified is not None:
        text = f'The previous turn failed.\n{classified.summary}\nAction: {classified.action}'
    else:
        text = f'The previous turn failed ({type(exc).__name__}).'
    part = TurnFailurePart(content=OperatorText(text), source=OperatorSource())
    if messages and isinstance(messages[-1], ModelRequest):
        last = messages[-1]
        return [*messages[:-1], replace(last, parts=[*last.parts, part])]
    return [*messages, ModelRequest(parts=[part], run_id=run_id)]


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


@dataclass(frozen=True, kw_only=True)
class _RunFolder:
    """The running session's folder and the trust that sets the `authority` of its files."""

    folder: str
    """`Session.workspace`."""
    authority: Authority
    """The `authority` the session's `LocalWorkspace` gives the folder's files."""
    lowered: dict[str, Authority] = field(default_factory=dict[str, Authority])
    """The absolute paths its `untrusted_paths_authority` lowers."""
    trust: WorkspaceTrust | None = None
    """The session's folder trust; `None` for a host that decides the folder's authority itself."""
    resolve_trust: Callable[[Path], Awaitable[WorkspaceTrust]] | None = None
    """`Session.resolve_trust`, which looks up the trust of a folder in another trust scope."""


_FOLDER_AUTHORITY: ContextVar[_RunFolder | None] = ContextVar('pax_folder_authority', default=None)
"""The running session's folder and its trust, for `workspace_authority`, `scope_authority` and the paths it lowers."""
_TASK_MODELS: ContextVar[AsyncExitStack | None] = ContextVar('pax_task_models', default=None)
"""The models a task prompt resolves, closed once it and the tasks running when it ends have settled."""
_SUPPRESSED_FALLBACK: ContextVar[frozenset[object]] = ContextVar('pax_suppressed_fallback', default=frozenset())
"""The `_reselect` tokens of session `SelectionFallback`s to keep off for one override run (core runs a per-run
copy, which shares the token). Delegated tasks run under a child id and keep the session fallback, unless the turn
hands them its own through `_ACTIVE_FALLBACK`.
"""
_ACTIVE_FALLBACK: ContextVar['SelectionFallback[object] | None'] = ContextVar('pax_active_fallback', default=None)
"""The active turn's `SelectionFallback`, inherited by delegates via `InheritedSelectionFallback`."""


@contextmanager
def _suppressed_fallback(suppressed: frozenset[object]) -> Generator[None]:
    # A one-turn override naming part of the session selection keeps the bound fallback off for the
    # parent run, so its steps never fall back onto the rest of the selection; a non-stock run has
    # no session fallback at all (`SessionModels` resolves the override's first model only).
    token = _SUPPRESSED_FALLBACK.set(_SUPPRESSED_FALLBACK.get() | suppressed)
    try:
        yield
    finally:
        _SUPPRESSED_FALLBACK.reset(token)


@contextmanager
def _active_fallback(fallback: 'SelectionFallback[object] | None') -> Generator[None]:
    token = _ACTIVE_FALLBACK.set(fallback)
    try:
        yield
    finally:
        _ACTIVE_FALLBACK.reset(token)


async def workspace_authority(directory: str | Path) -> Authority:
    """The `authority` the running session gives the files in its folder, `directory`.

    `'none'` if `directory` no longer resolves to the session's folder, as when a folder is replaced by a symlink
    during the session: its files are no longer the ones the session's trust was decided for. `'operator'` outside a
    session's run.
    """
    if (folder := _FOLDER_AUTHORITY.get()) is None:
        return 'operator'
    resolved = await to_thread.run_sync(Path(directory).resolve)
    return folder.authority if str(resolved) == folder.folder else 'none'


async def scope_authority(directory: Path) -> Authority:
    """The most `authority` folder trust gives the files in `directory` during the running session's run.

    In the session's trust scope, `'operator'`: the session's own decision is what `workspace_authority` gives. In
    another scope, the decision you made for that folder, and `'none'` without one. `'operator'` outside a session's
    run, and for a host that decides trust itself.
    """
    if (folder := _FOLDER_AUTHORITY.get()) is None or folder.trust is None:
        return 'operator'
    scope = await to_thread.run_sync(trust_scope, directory)
    if scope.key == folder.trust.scope.key:
        return 'operator'
    other = None if folder.resolve_trust is None else await folder.resolve_trust(directory)
    # A host that can't look up another folder's decision leaves it undecided.
    return 'none' if other is None else other.authority


def set_folder_authority(
    folder: str,
    authority: Authority,
    path_authority: Mapping[str, Authority] | None,
    *,
    trust: WorkspaceTrust | None = None,
    resolve_trust: Callable[[Path], Awaitable[WorkspaceTrust]] | None = None,
) -> None:
    """Make `folder`, its `authority`, the paths its `path_authority` lowers and its trust the running session's folder."""
    root = Path(folder)
    lowered: dict[str, Authority] = {
        str(root / path): level for path, level in (path_authority or {}).items() if level == 'none'
    }
    _FOLDER_AUTHORITY.set(
        _RunFolder(folder=folder, authority=authority, lowered=lowered, trust=trust, resolve_trust=resolve_trust)
    )


def folder_lowered_paths() -> dict[str, Authority]:
    """The absolute paths the running session's folder lowers, such as `workspace.untrusted_paths`; empty outside a run."""
    folder = _FOLDER_AUTHORITY.get()
    return {} if folder is None else folder.lowered


def run_folder_authority() -> Authority:
    """The `authority` the running session gives its folder's files; `'operator'` outside a session's run.

    For a workspace made from the session's folder, such as a `/workspace` copy of it, which takes the folder's trust.
    """
    folder = _FOLDER_AUTHORITY.get()
    return 'operator' if folder is None else folder.authority


class SessionStepStore(SqliteStepStore):
    """Step records in `sessions.db`, where a write another process keeps locked out is skipped, not raised.

    Every Pax on the machine writes to the one `sessions.db`, and SQLite lets one of them write at a time.
    Step records are a recovery aid beside the saved conversation, which stays the record of the turn,
    so a run, event, checkpoint or tool effect still locked out after the store's busy timeout is logged
    and dropped rather than failing the tool call or the turn. Resume then uses an earlier checkpoint.
    """

    search_index: SearchIndex | None = None
    """The process's search index over this `sessions.db` (`PaxProcess.search_index`), which conversation search uses.

    `Session` sets it from its `search_index` argument.
    """

    async def register_run(self, record: RunRecord) -> None:
        await _unless_locked('run', super().register_run(record))

    async def append_event(self, event: StepEvent) -> None:
        await _unless_locked('step event', super().append_event(event))

    async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
        await _unless_locked('step checkpoint', super().save_snapshot(snapshot))

    async def record_tool_effect(self, record: ToolEffectRecord) -> None:
        await _unless_locked('tool effect', super().record_tool_effect(record))


_RUNNING_SAVE_ATTEMPTS = 3
"""How many times a turn tries to save its running head, each waiting out the store's busy timeout, before it fails."""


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


_AGENT_SETTINGS: ContextVar[ModelSettings | None] = ContextVar('_AGENT_SETTINGS', default=None)
"""A supplied agent's own settings for the request being merged, as `ModelDefaults` found them.

Read by the run-level settings of the same request: core resolves every settings layer inline in one context,
capabilities' before the run's, so this holds the current request's value whenever `ModelDefaults` is in the run.
"""


def _saved_beneath_agent(saved: AgentModelSettings[DepsT], found: bool, ctx: RunContext[DepsT]) -> ModelSettings:
    """`saved` beneath the agent's settings: as `ModelDefaults` `found` them, else as merged so far this request."""
    agent = _AGENT_SETTINGS.get() if found else cast(ModelSettings | None, ctx.model_settings)
    return settings_beneath(saved(ctx) if callable(saved) else saved, agent)


def supports_local_workspace() -> bool:
    """Whether Pax can give runs a `LocalWorkspace` on this platform; on Windows, it gives them a `WindowsWorkspace`."""
    return sys.platform != 'win32'


def local_workspace_provider() -> str:
    """The `WorkspaceRef.provider` of the folder workspace Pax gives runs on this platform."""
    return 'local' if supports_local_workspace() else 'windows'


LocalBackend = LocalWorkspaceBackend | WindowsWorkspaceBackend
"""The folder backends Pax gives runs on this machine."""


def local_workspace_backend(directory: str | Path) -> LocalBackend:
    """The folder backend Pax gives runs on this platform, in `directory`."""
    return LocalWorkspaceBackend(directory) if supports_local_workspace() else WindowsWorkspaceBackend(directory)


@dataclass
class _RunStarted(AbstractCapability[DepsT]):
    """Calls `started` once the run has bound every capability, so each has taken the input pending for it."""

    started: Callable[[], None]

    async def before_run(self, ctx: RunContext[DepsT]) -> None:
        self.started()


@dataclass
class _HeldCallWatch(AbstractCapability[DepsT]):
    """Tells `checkpoint` when a saved approval pause stops proving that its calls have not started."""

    checkpoint: PendingCheckpoint

    def get_ordering(self) -> CapabilityOrdering:
        # Outermost, so an approved call is noted before any plugin acts on it.
        return CapabilityOrdering(position='outermost')

    async def before_run(self, ctx: RunContext[DepsT]) -> None:
        self.checkpoint.watch()

    async def before_model_request(
        self, ctx: RunContext[DepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.checkpoint.moved_on()
        return request_context

    async def wrap_tool_execute(
        self,
        ctx: RunContext[DepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> object:
        if ctx.tool_call_approved:
            self.checkpoint.moved_on()
        return await handler(args)


@dataclass
class ClampOversizedParts(ClampOversizedMessages[DepsT]):
    """Keep tool-call arguments and response text over OpenAI's per-string limit out of history and requests.

    A longer string is rejected with `string_above_max_length`, so one in the history would fail every later request.
    """

    max_part_chars: int | None = 1_048_576

    def get_ordering(self) -> CapabilityOrdering:
        """Outermost, so compaction and every other hook sees the clamped history."""
        return CapabilityOrdering(position='outermost')


def _string_too_long(error: Exception) -> bool:
    """Whether OpenAI, or an OpenAI-compatible provider, rejected a string as over its length limit."""
    if isinstance(error, FallbackExceptionGroup):
        return any(_string_too_long(each) for each in error.exceptions)
    # The `code` of OpenAI's 400 error, as seen from the Responses API in https://github.com/pydantic/pydantic-ai/issues/18312.
    return isinstance(error, ModelAPIError) and error.provider_error_code == 'string_above_max_length'


@dataclass
class _LoweredLimit:
    max_part_chars: int | None = None


@dataclass
class RetryOversizedParts(AbstractCapability[DepsT]):
    """Clamp further, and send again, a request OpenAI rejected for a string over its length limit."""

    _lowered: ClassVar[CapabilityState[_LoweredLimit]] = CapabilityState(_LoweredLimit)

    def get_ordering(self) -> CapabilityOrdering:
        """Innermost, so it sees the rejection before a `ModelFallback` moves to another model."""
        return CapabilityOrdering(position='innermost')

    async def prepare_model_request(
        self, ctx: RunContext[DepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Clamp the request to the lowered limit."""
        if (limit := self._lowered(ctx).max_part_chars) is not None:
            clamp = ClampOversizedMessages[DepsT](max_part_chars=limit)
            request_context.messages = await clamp.compact(request_context.messages, ctx)
        return request_context

    async def after_model_request(
        self, ctx: RunContext[DepsT], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        """Clamp the history too once that worked, so a later turn isn't rejected and a failed retry loses nothing."""
        if (limit := self._lowered(ctx).max_part_chars) is not None:
            ctx.messages[:] = await ClampOversizedMessages[DepsT](max_part_chars=limit).compact(ctx.messages, ctx)
        return response

    async def on_model_request_error(
        self, ctx: RunContext[DepsT], *, request_context: ModelRequestContext, error: Exception
    ) -> ModelResponse:
        """Lower the limit until it clamps something in the request, and send it again, or raise `error`."""
        lowered = self._lowered(ctx)
        if _string_too_long(error):
            for limit in (262_144, 65_536, 16_384):
                clamp = ClampOversizedMessages[DepsT](max_part_chars=limit)
                if await clamp.compact(request_context.messages, ctx) != request_context.messages:
                    lowered.max_part_chars = limit
                    raise RetryModelRequest() from error
        # A fallback model starts from the whole history.
        lowered.max_part_chars = None
        raise error


def _prompt_content(text: str | None, images: Sequence[BinaryContent]) -> str | Sequence[UserContent]:
    """Build a `UserPromptPart`'s content from resolved text and images, omitting blank text beside images."""
    if images:
        return [*([text] if text else []), *images]
    assert text is not None
    return text


def _combined_prompt(parts: Sequence[UserPromptPart]) -> str | Sequence[UserContent]:
    """Combine `UserPromptPart` contents for `typed_prompt`, keeping a single part as-is."""
    if len(parts) == 1:
        return parts[0].content
    combined: list[UserContent] = []
    for part in parts:
        if isinstance(part.content, str):
            combined.append(part.content)
        else:
            combined.extend(part.content)
    return combined


@dataclass
class _SplitBatchedPrompt(AbstractCapability[DepsT]):
    """Split the combined opening `UserPromptPart` back into one part per batched entry.

    Core receives the combined batch as `user_prompt` so `ctx.prompt`, `SelectModel`, `InputGuardrail`,
    and deferred-result resumption all see every entry; restoring the individual `UserPromptPart`s
    before the opening `ModelRequestNode` runs preserves each entry's boundary in both the request
    and persisted history.
    """

    parts: list[UserPromptPart]

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None  # pragma: no cover

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost')

    async def before_node_run(self, ctx: RunContext[DepsT], *, node: 'AgentNode[DepsT]') -> 'AgentNode[DepsT]':
        if not self.parts or not isinstance(node, ModelRequestNode):
            return node
        replacement = tuple(self.parts)
        self.parts.clear()
        parts = list(node.request.parts)
        matching = [index for index, part in enumerate(parts) if isinstance(part, UserPromptPart)]
        if not matching:  # pragma: no cover
            return node
        last = matching[-1]
        parts[last : last + 1] = replacement
        return replace(node, request=replace(node.request, parts=parts))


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


def _sole_group(capabilities: Sequence[AgentCapability[DepsT]]) -> CombinedCapability[DepsT] | None:
    """The run's only capability, when it is a `CombinedCapability` subclass that core would flatten under appends (#16708)."""
    if len(capabilities) != 1:
        return None
    sole = capabilities[0]
    if isinstance(sole, CombinedCapability):
        group = cast('CombinedCapability[DepsT]', sole)
        if type(group) is not CombinedCapability and not group.defer_loading:
            return group
    return None


def _would_flatten_group(capabilities: Sequence[AgentCapability[DepsT]]) -> bool:
    return _sole_group(capabilities) is not None


def _refuse_override_if_group(plugins: Sequence[AgentCapability[DepsT]], *, stock: bool) -> None:
    """Refuse an override turn whose run's only capability is a sole workspace-supplying group.

    Evaluated before any turn state is saved. A stock agent binds its plugins into `self.agent`
    and runs with no run-level capabilities, so an override never appends beside the group there.
    """
    group = _sole_group(plugins)
    if stock or group is None or not _group_supplies(group):
        return
    raise UserError(
        "Per-prompt model overrides aren't available with this agent's capabilities; switch with `/model` instead."
    )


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
    """Whether a plugin, such as a sandbox, supplies the workspace of a run over `messages`, so Pax adds no `LocalWorkspace`.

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
    """A capability that supplies the run's workspace in some conversations only, such as the `workspace` plugin's.

    Pax asks `supplies` before each run, with the history the run continues. While it is false, Pax attaches
    the session's directory as it would without this capability; while it is true, `get_workspace` supplies
    the run's workspace instead.
    """

    def supplies(self, messages: Sequence[ModelMessage]) -> bool:
        """Whether the workspace of a run continuing `messages` comes from this capability."""
        return False

    async def attach(self, messages: Sequence[ModelMessage]) -> None:
        """Attach the workspace of a run continuing `messages` before the run asks `get_workspace`, which can't do I/O.

        Pax awaits it before each run and `!` line while `supplies` is true; an error fails the run or line.
        """

    def shell_line_workspace(self, messages: Sequence[ModelMessage]) -> 'ShellLineWorkspace | None':
        """Where a `!command` line typed in a conversation continuing `messages` runs, while `supplies` is true.

        `None` runs it on this machine, in the session's directory.
        """
        return None

    def shell_line_workspace_name(self, messages: Sequence[ModelMessage]) -> str | None:
        """Human-readable name of where `!` lines run for `messages`, without opening the workspace.

        Subclasses that override `shell_line_workspace` must override this with the same name so the composer's
        shell-mode hint agrees with where the command runs.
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

    def local_wrapper_name(self) -> str | None:
        """Human-readable name of `local_wrapper()`, when one wraps this machine's folder."""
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
    not asked; `unreachable_workspace` says whether its `!` lines run in the agent's workspace instead.
    """
    for supplier in _conversation_workspaces(plugins):
        if supplier.supplies(messages):
            return supplier.shell_line_workspace(messages)
    return None


def shell_line_workspace_name(
    configured: Sequence[AgentCapability[DepsT]],
    messages: Sequence[ModelMessage],
    *,
    folder: Path,
    attaches: bool = True,
    run_level: Sequence[AgentCapability[DepsT]] = (),
    linked: str | None = None,
) -> str | None:
    """Display name of the non-local workspace a `!` line would run in, without opening it; `None` for local.

    Follows the same supplier -> wrapper -> unreachable precedence as `_shell_line` without resolving links.
    """
    for supplier in _conversation_workspaces(configured):
        if supplier.supplies(messages):
            if name := supplier.shell_line_workspace_name(messages):
                return name
            break
    if (
        wrapped := _wrapped_local_suppliers(
            configured, folder, messages, attaches=attaches, run_level=run_level, resolve=False, linked=linked
        )
    ) is not None:
        outer = wrapped[0][-1]
        return outer.local_wrapper_name() or type(outer).__name__
    if (remote := unreachable_workspace(configured, messages)) is not None:
        return type(remote).__name__
    return None


async def attach_conversation_workspace(
    plugins: Sequence[AgentCapability[DepsT]], messages: Sequence[ModelMessage]
) -> None:
    """Await `attach` on the `ConversationWorkspace` supplying the workspace of a run or `!` line over `messages`."""
    for supplier in _conversation_workspaces(plugins):
        if supplier.supplies(messages):
            await supplier.attach(messages)
            return


def unavailable_workspace(
    plugins: Sequence[AgentCapability[DepsT]], messages: Sequence[ModelMessage]
) -> WorkspaceRef | None:
    """The workspace off this machine that `messages` works in and Pax can't open from `plugins`, so `!` is refused.

    Capability functions are not called to find one.
    """
    ref = latest_workspace_ref(messages)
    if ref is None or ref.provider == local_workspace_provider():
        return None
    if _conversation_supplies(plugins, messages) or unreachable_workspace(plugins, messages) is not None:
        return None
    return ref


def unreachable_workspace(
    plugins: Sequence[AgentCapability[DepsT]], messages: Sequence[ModelMessage]
) -> AbstractCapability[DepsT] | None:
    """The capability supplying a run's workspace over `messages` that Pax can't open for a `!command` line, if any.

    That's the first supplier, in order: a group subclass that supplies the workspace itself, or a leaf loaded up
    front, unless it's on this machine (a `LocalWorkspace`, or the `WorkingDirWorkspace` that `working_dir=` on a
    harness capability adds) or a `ConversationWorkspace`, which says where its lines
    run (`shell_line_workspace`): an agent's `SSHWorkspace` or sandbox, say. Its lines run where
    `Session.agent_shell_line_workspace` finds the agent's workspace. A capability function's workspace is known only
    once it's called, so it is passed over here, and a supplier after it counts.
    """
    kept = {
        id(leaf) for leaf in registered_capabilities(plugins)
    }  # A later capability with the same `id` replaces one.
    for plugin in plugins:
        if not isinstance(plugin, AbstractCapability):
            continue
        capability = cast('AbstractCapability[DepsT]', plugin)
        if _group_supplies(capability):  # Counted loaded or not, as `supplies_workspace` counts it.
            return capability
        for leaf in registered_capabilities([capability]):
            if (
                id(leaf) not in kept
                or leaf.defer_loading
                or not _overrides_get_workspace(leaf, include_dynamic=False, messages=messages)
            ):
                continue
            supplier = _workspace_leaf(leaf)
            return (
                None if isinstance(supplier, LocalWorkspace | WorkingDirWorkspace | ConversationWorkspace) else supplier
            )
    return None


def _wrapped_local_suppliers(
    configured: Sequence[AgentCapability[DepsT]],
    folder: Path,
    messages: Sequence[ModelMessage],
    *,
    attaches: bool,
    run_level: Sequence[AgentCapability[DepsT]],
    resolve: bool = True,
    linked: str | None = None,
) -> tuple[list[ConversationWorkspace[DepsT]], LocalWorkspace[DepsT] | None] | None:
    """Wrappers that wrap the folder for a `!` line and any promotable agent `LocalWorkspace`; `None` if unwrapped."""
    wrapping = [supplier for supplier in _conversation_workspaces(configured) if supplier.local_wrapper()]
    if not wrapping:
        return None
    if (own := _promotable(configured, folder, run_level, resolve=resolve, linked=linked)) is not None:
        return wrapping, own
    if attaches and not supplies_workspace(configured, include_dynamic=False, messages=messages):
        return wrapping, None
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
    resolved = _wrapped_local_suppliers(
        configured, folder, messages, attaches=attaches, run_level=run_level, resolve=True
    )
    if resolved is None:
        return None
    wrapping, own = resolved
    local: WorkspaceBackend = (
        LocalWorkspaceBackend(own.working_dir, env=own.env)
        if own is not None
        else LocalWorkspaceBackend(directory, env=command_env())
    )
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


def requested_model(ctx: RunContext[DepsT]) -> str:
    """The name a request's model goes by: what it was selected as, or its own name for an instance."""
    return ctx.model_id or ctx.model.model_name


@dataclass
class ModelDefaults(AbstractCapability[DepsT]):
    """Pax's default settings for the model each request uses, beneath other capabilities' settings.

    Merged first among capabilities, wrapping every other one, even another `outermost` one, so
    another capability's settings and the run's own take precedence. An agent's own `model_settings`
    merge before any capability's, so these defaults override them unless `supplied`. Resolved per
    request, so the defaults follow a model a capability selects.
    """

    defaults: FamilyDefaults
    """The defaults for a model, given its name: the run's model name when the run selected it by name."""

    supplied: bool = False
    """Whether the agent is one Pax was given, whose own settings these defaults, and saved settings, only fill."""

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost', wraps=[AbstractCapability])

    def get_model_settings(self) -> Callable[[RunContext[DepsT]], ModelSettings]:
        def resolve(ctx: RunContext[DepsT]) -> ModelSettings:
            defaults = self.defaults(requested_model(ctx))
            if not self.supplied:
                return defaults or ModelSettings()
            # Merged first among capabilities, so these are the agent's own, resolved once by core.
            own = cast(ModelSettings | None, ctx.model_settings)
            _AGENT_SETTINGS.set(own)
            return settings_beneath(defaults, own)

        return resolve

    async def before_model_request(
        self, ctx: RunContext[DepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Drop the persistent reasoning deadline beside a reasoning effort, which core refuses: the effort wins."""
        settings = cast('OpenAIResponsesModelSettings', request_context.model_settings or {})
        if settings.get('openai_reasoning_effort') is None or not settings.get('openai_reasoning_deadline'):
            return request_context
        return replace(request_context, model_settings={**settings, 'openai_reasoning_deadline': None})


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
        name = request_context.model_id or requested_model(ctx)
        window = await to_thread.run_sync(self.window, name, abandon_on_cancel=True)
        if window is None:
            return request_context
        return replace(request_context, model=ContextWindowModel(request_context.model, window=window))


def _merge_settings_over(
    saved: AgentModelSettings[DepsT] | None, own: AgentModelSettings[DepsT] | None
) -> AgentModelSettings[DepsT] | None:
    """`own` over `saved`: this turn's settings ride on the target model's saved ones."""
    if saved is None:
        return own

    def merged(ctx: RunContext[DepsT]) -> ModelSettings:
        low = saved(ctx) if callable(saved) else saved
        high = own(ctx) if callable(own) else own
        return (
            merge_model_settings(
                ModelSettings(**low) if isinstance(low, dict) else low,
                ModelSettings(**high) if isinstance(high, dict) else high,
            )
            or ModelSettings()
        )

    return merged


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
    _reselect: object = field(repr=False, compare=False)
    """Fresh per `__init__`, shared with the per-run `for_run` copies core makes (`replace_no_init` copies
    subclass fields). The session fallback's token keys its one-turn suppression."""

    _ran_as: list[tuple[weakref.ref[Model], str]] = field(repr=False)
    """The models the selection's steps ran on, with the name each ran as, shared by every run of the agent."""
    _judged_step: int | None = field(repr=False)
    _on_selection: bool = field(repr=False)
    _cooldowns: ModelCooldowns | None = field(repr=False, compare=False)
    """Where each model that hits its quota is recorded: outer capabilities see only the whole chain fail."""

    def __init__(self, *models: str, cooldowns: ModelCooldowns | None = None) -> None:
        # Every model, the first included: an inherited model may be any of them, and core skips the ones tried.
        super().__init__(*models)
        self.selection = frozenset(models)
        self._reselect = object()  # token: unique per instance, shared with for_run copies
        self._ran_as = []
        self._judged_step = None
        self._on_selection = False
        self._cooldowns = cooldowns

    @property
    def token(self) -> object:
        """Identity token shared by this fallback and its per-run or delegate copies."""
        return self._reselect

    def for_delegate(self) -> 'SelectionFallback[object]':
        """A `SelectionFallback` sharing this selection's identity and ran-as map, usable by any delegate."""
        copy: SelectionFallback[object] = SelectionFallback(
            *(model for model in self.models if isinstance(model, str)), cooldowns=self._cooldowns
        )
        copy._reselect = self._reselect
        copy._ran_as = self._ran_as
        return copy

    def suppression_token(self, models: Sequence[str]) -> object | None:
        """This fallback's token when any of `models` is in the selection, else `None`.

        The session suppresses this fallback for an override run naming part of its selection (`_reselect_for_override`).
        """
        return self._reselect if any(m in self.selection for m in models) else None

    def get_model(self) -> None:
        """None: the session passes or binds its selection as the model itself."""
        return None

    def _ran_as_name(self, model: Model) -> str | None:
        model = _unwrapped(model)
        return next((name for ref, name in self._ran_as if ref() is model), None)

    def _name_of(self, request_context: ModelRequestContext) -> str | None:
        return request_context.model_id or self._ran_as_name(request_context.model)

    def _kept_in_child(self) -> bool:
        """Whether a delegated task keeps this suppressed fallback: yes, unless the turn hands it another one."""
        active = _ACTIVE_FALLBACK.get()
        return DelegationTasks.child_id() is not None and (active is None or active.token is self._reselect)

    async def prepare_model_request(
        self, ctx: RunContext[DepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        known = self._ran_as_name(request_context.model)
        name = request_context.model_id or known
        if self._judged_step != ctx.run_step:
            self._judged_step = ctx.run_step
            self._on_selection = name in self.selection and (
                self._reselect not in _SUPPRESSED_FALLBACK.get() or self._kept_in_child()
            )
        if known is None and name is not None:
            # Recorded even off-selection: a delegated task inherits this instance and is named by it.
            self._ran_as[:] = [(ref, ran_as) for ref, ran_as in self._ran_as if ref() is not None]
            self._ran_as.append((weakref.ref(_unwrapped(request_context.model)), name))
        if not self._on_selection or name is None:
            return request_context
        if request_context.model_id is None:
            # A model passed as an instance, as a delegated task inherits it: named so core skips it when moving on.
            request_context = replace(request_context, model_id=name)
        return await super().prepare_model_request(ctx, request_context)

    async def on_model_request_error(
        self, ctx: RunContext[DepsT], *, request_context: ModelRequestContext, error: Exception
    ) -> ModelResponse:
        if not self._on_selection:
            raise error
        if self._cooldowns is not None:
            self._cooldowns.record_error(self._name_of(request_context), error)
        return await super().on_model_request_error(ctx, request_context=request_context, error=error)

    async def after_model_request(
        self, ctx: RunContext[DepsT], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        if not self._on_selection:
            return response
        accepted = await super().after_model_request(ctx, request_context=request_context, response=response)
        if self._cooldowns is not None:
            self._cooldowns.clear(self._name_of(request_context))
        return accepted


@dataclass
class InheritedSelectionFallback(AbstractCapability[object]):
    """Attach the parent session's active `SelectionFallback` (and resolver when needed) to non-`self` delegates."""

    resolve_model: 'ModelNameResolver | None' = None

    async def for_run(self, ctx: RunContext[object]) -> AbstractCapability[object]:
        fallback = _ACTIVE_FALLBACK.get()
        if fallback is None:
            return CombinedCapability([])
        bound: list[object] = []
        if ctx.agent is not None:  # pragma: no branch
            ctx.agent.root_capability.apply(bound.append)
        if any(isinstance(cap, SelectionFallback) and cap.token is fallback.token for cap in bound):
            return CombinedCapability([])
        child_fallback = await fallback.for_run(ctx)
        if self.resolve_model is not None:
            resolve = self.resolve_model

            async def _resolve(_ctx: ModelResolutionContext[object], model_id: str) -> Model | None:
                return await resolve_model_name(resolve, model_id)

            return CombinedCapability([SessionModels[object](_resolve), child_fallback])
        return child_fallback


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


@dataclass
class EnteredModels:
    """A `SessionModels` resolver: what `resolve_model_name` makes of each name, built once and entered on `stack`.

    Unlike `Session`'s per-turn models, each is kept until `stack` closes, so one client serves every turn; a
    credential changed meanwhile applies from the next session.
    """

    resolve: ModelNameResolver
    stack: AsyncExitStack
    _models: dict[str, Model | None] = field(default_factory=dict[str, Model | None], init=False)
    _lock: Lock = field(default_factory=Lock, init=False)

    async def __call__(self, _: object, model_id: str) -> Model | None:
        async with self._lock:
            if model_id not in self._models:
                model = await resolve_model_name(self.resolve, model_id)
                self._models[model_id] = None if model is None else await self.stack.enter_async_context(model)
            return self._models[model_id]


def agent_capabilities(agent: AbstractAgent[DepsT, OutputT]) -> list[AgentCapability[DepsT]] | None:
    """The capabilities the agent was built with, so a sandbox or guardrail configured on it counts too.

    A run-level `LocalWorkspace` would be asked before the agent's own sandbox and win. `None` when
    a custom `AbstractAgent` does not expose its capabilities.
    """
    try:
        return [agent.root_capability]
    except NotImplementedError:
        return None


def command_env() -> dict[str, str]:
    """The environment Pax's commands get: this process's, minus LLM API keys and variables a `.env` set.

    Pax is a local coding CLI, so the model's commands see the user's shell environment the way
    the user's own commands would; only provider credentials and Pax's own `.env` configuration are held back.
    """
    return without_api_keys(os.environ)


def global_files_authority(
    paths: Sequence[str], *, working_dir: str | Path, roots: Sequence[Path] = ()
) -> dict[str, Authority] | None:
    """`'operator'` `path_authority` entries for user-global instruction files that do not contain `working_dir`.

    Skipping any path that resolves to `working_dir` or one of its ancestors keeps a broad entry such as `~`
    from elevating an untrusted repository beneath it, and so does skipping one inside `working_dir` or `roots`
    (the folders an untrusted folder's trust lowers, see `_trust_roots`) or leading into one, such as a link to a
    file of the repository, unless `working_dir` is your home folder.
    """
    if not paths:
        return None
    resolved_working_dir = Path(working_dir).resolve()
    home = Path.home().resolve()
    others = [root for root in {resolved_working_dir, *roots} if root != home]
    authority: dict[str, Authority] = {}
    for raw in paths:
        expanded = Path(raw).expanduser()
        # Before Python 3.13, resolving a symlink loop raises; skip any path that cannot be resolved.
        with suppress(OSError, RuntimeError):
            if not resolved_working_dir.is_relative_to(expanded.resolve()) and (
                resolved_working_dir == home or not _inside_any(str(expanded), others)
            ):
                authority[str(expanded)] = 'operator'
    return authority or None


def _readings(path: Path) -> list[Path]:
    """`path` in every way it can be read: as written, with `..` collapsed, and where its links lead.

    A Windows link to a network share is not followed past its target, as in `_resolved`.
    """
    # The workspace collapses `..` before following links, while resolving follows them first: keep both readings.
    normalized = Path(os.path.normpath(path))
    readings = [path, normalized]
    for reading in (path, normalized):
        # A path that cannot be resolved, as past too many links, counts as written.
        with suppress(OSError):
            readings.append(Path(host_realpath(reading)))
    return readings


_MAX_SUBMODULES = 1000
"""More submodules than this lower the whole folder rather than add a rule each."""
_MAX_GITMODULES_BYTES = 1 << 20
"""A `.gitmodules`, or git's output for it, larger than this lowers the whole folder."""


def _submodule_paths(working_dir: Path) -> list[str]:
    """The paths `working_dir/.gitmodules` gives to git submodules, relative to `working_dir`, as git reads them.

    Empty when there is no `.gitmodules`. `['.']`, the whole folder, when git can't read it, isn't installed, or it
    or git's output is too large: a submodule Pax can't place gets no authority, nor does anything beside it. Also
    `['.']` when `.gitmodules` is a symlink, which is never followed: its target may be anywhere, even a network share.
    """
    gitmodules = working_dir / '.gitmodules'
    # Checked before `is_file`, `stat` and git, which would all follow the link.
    if gitmodules.is_symlink():
        return ['.']
    if not gitmodules.is_file():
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
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=without_api_keys(os.environ)
        ) as process:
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
    """`path` resolved without following Windows symlinks to network shares; `None` when it cannot be."""
    resolved = None
    with suppress(OSError):
        resolved = Path(host_realpath(path))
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
    return _untrusted_entries(extra, Path(working_dir).resolve()) or None


def _untrusted_entries(extra: Sequence[str], root: Path) -> dict[str, Authority]:
    """`untrusted_paths_authority`'s entries for the resolved folder `root`, whatever its own authority."""

    def inside(path: str) -> bool:
        return Path(os.path.normpath(root / path)).is_relative_to(root)

    own = (*DEFAULT_UNTRUSTED_PATHS, *_submodule_paths(root))
    # Absolute, so a submodule path like `~deps` stays in the folder rather than being read as a home directory.
    entries: dict[str, Authority] = {str(root / path): 'none' for path in own if inside(path)}
    for raw in extra:
        with suppress(RuntimeError):  # An unknown `~user`.
            if (path := Path(raw).expanduser()).is_absolute() or inside(raw):
                entries[str(path)] = 'none'
    return entries


def workspace_path_authority(
    global_files: Sequence[str],
    untrusted: Sequence[str],
    *,
    working_dir: str | Path,
    authority: Authority,
    trust: WorkspaceTrust | None = None,
    operator_paths: Sequence[str] = (),
) -> dict[str, Authority] | None:
    """Pax's `path_authority` for `working_dir`: `global_files_authority`, `untrusted_paths_authority`, and your own files.

    A user-global file inside an untrusted path loses its grant, which would otherwise win as the longer match. With
    `trust`, your own `operator_paths` keep `'operator'` where it lowers the folder (see `_personal_files_authority`),
    and only where no `'none'` entry contains them: an untrusted path caps your own files as it caps the folder's, also
    in an untrusted folder, and a `'none'` entry inside one of them is the longer match. Authority is never raised.
    Reads `.gitmodules` and resolves paths, so call it off the event loop.
    """
    root = Path(working_dir).resolve()
    # The folders an untrusted folder's trust lowers: neither a global file nor one of yours inside one stays yours.
    roots = _trust_roots(root, trust) if trust is not None and authority != 'operator' else set[Path]()
    personal = (
        _personal_files_authority(operator_paths, workspace=root, roots=roots, authority=authority) if roots else {}
    )
    # A folder at `'none'` needs its untrusted paths only to cap your own files, so only with `trust`. Its own
    # entries count too, not just `untrusted`: one may be a link that leads to your files outside the folder.
    lowered = _untrusted_entries(untrusted, root) if authority != 'none' or roots else {}
    # Each untrusted path caps every way the workspace may read it, as each of your own paths is checked every way.
    caps = [cap for path in lowered for cap in _readings(root / path)]
    granted: dict[str, Authority] = {
        path: level
        for path, level in (global_files_authority(global_files, working_dir=working_dir, roots=[*roots]) or {}).items()
        if not _inside_any(path, caps)
    }
    own: dict[str, Authority] = {
        path: level for path, level in personal.items() if level == 'none' or not _inside_any(path, caps)
    }
    return {**granted, **own, **lowered} or None


def _trust_roots(workspace: Path, trust: WorkspaceTrust) -> set[Path]:
    """The folders `trust` gives `workspace`'s authority: the folder, its repository root and trust scope.

    Also the folder the decision was made for (`decided_for`), a parent outside Git whose rejection reaches the folder.
    A complexity helper for `workspace_path_authority`, its only caller.
    """
    decided_for = [trust.decided_for.resolve()] if trust.decided_for else []
    return {workspace, repository_directories(workspace)[-1], trust.scope.key, *decided_for}


def _personal_files_authority(
    paths: Sequence[str],
    *,
    workspace: Path,
    roots: set[Path],
    authority: Authority,
) -> dict[str, Authority]:
    """`path_authority` that keeps your own files at `'operator'` in a folder whose files have `authority`.

    The longest matching path wins, so `roots` (see `_trust_roots`) are named at `authority` too: a folder cloned
    inside one of `paths` (a skill repository in `~/.agents/skills`) stays at `authority`, while `paths` beside it
    keep `'operator'`. Opening your home folder itself leaves your own files in it at `'operator'`. A complexity
    helper for `workspace_path_authority`, its only caller.
    """
    # Your own files are only exempt where they sit apart from the folder, its repository and its trust scope: one inside
    # any of them, or a link that leads into one, is theirs, since its own rule would otherwise lose to the longer one for
    # the file. Your home folder is yours, even when it is the repository (a dotfiles checkout) or the scope.
    home = Path.home().resolve()
    others = [root for root in roots if root != home]
    own = [path for path in paths if workspace == home or not _inside_any(path, others)]
    return {**dict.fromkeys(own, 'operator'), **{str(path): authority for path in roots}}


def _inside_any(path: str, caps: Sequence[Path]) -> bool:
    """Whether `path`, in any way it can be read, is in one of `caps`, whatever its case."""
    readings = _readings(Path(path).expanduser())  # resolved once, not once per cap
    # A case-folded overlap counts too, as it may on a case-insensitive filesystem: conservatively, a folder you
    # rejected is never beaten by a longer spelling of it.
    return any(
        reading.is_relative_to(cap) or PurePath(str(reading).casefold()).is_relative_to(str(cap).casefold())
        for cap in caps
        for reading in readings
    )


async def enter_run_folder(
    folder: str,
    authority: Authority,
    *,
    global_files: Sequence[str],
    untrusted: Callable[[], Sequence[str]],
    trust: WorkspaceTrust | None,
    resolve_trust: Callable[[Path], Awaitable[WorkspaceTrust]] | None = None,
    working_dir: str | Path | None = None,
    operator_trust: WorkspaceTrust | None = None,
    operator_paths: Sequence[str] = (),
) -> dict[str, Authority] | None:
    """Compute `folder`'s `workspace_path_authority` off the event loop, then `set_folder_authority` with it; return it.

    It is computed in `working_dir`, by default `folder`, keeping your own `operator_paths` at `'operator'` where
    `operator_trust` lowers the folder.
    """
    path_authority = await to_thread.run_sync(
        lambda: workspace_path_authority(
            global_files,
            untrusted(),
            working_dir=working_dir or folder,
            authority=authority,
            trust=operator_trust,
            operator_paths=operator_paths,
        )
    )
    set_folder_authority(folder, authority, path_authority, trust=trust, resolve_trust=resolve_trust)
    return path_authority


def local_workspace(
    configured: Sequence[AgentCapability[DepsT]],
    directory: str | Path,
    messages: Sequence[ModelMessage] = (),
    *,
    authority: Authority = 'operator',
    path_authority: Mapping[str, Authority] | None = None,
    defer: bool = False,
) -> AgentCapability[DepsT] | None:
    """The workspace at `directory` that Pax adds beside `configured`; `None` when it adds none.

    That is a `LocalWorkspace`, or a `WindowsWorkspace` on Windows, whose files have `authority`, except the
    paths `path_authority` gives their own level, in what each `ConversationWorkspace.local_wrapper` wraps it in.
    None is added when a capability loaded up front supplies the workspace of a run continuing `messages`, such as a
    sandbox. When only a capability function might, or with `defer` a run's own one might, as a `pax acp` session's
    does, the local one defers to it.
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

    levels = _levels(authority, path_authority)
    if defer or supplies_workspace(configured):
        # No id: a function's `LocalWorkspace` shares the default id and would replace this whole.
        fallback = wrapped(fallback_type(directory, env=command_env(), id=None, authority=levels))
        return DynamicCapability[DepsT](lambda ctx: fallback)
    return wrapped(local(directory, env=command_env(), authority=levels))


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
    own_level, own_entries = authority_layer(own.authority)
    if own_level == 'operator':
        own_paths = _absolute(own_entries, Path(own.working_dir))
        paths: dict[str, Authority] = {**_capped(_absolute(path_authority, folder), own_paths), **own_paths}
        # A copy, not `replace`, which would drop a `with_authority` ceiling.
        set_up = promoted = shallow_copy(own)
        promoted.authority = _levels(authority, paths)
        promoted.__post_init__()
    for wrapper in _local_wrappers(configured):
        set_up = wrapper(set_up)
    return None if set_up is own else set_up


_RANK: dict[Authority, int] = {'none': 0, 'user': 1, 'operator': 2}


def _levels(authority: Authority, paths: Mapping[str, Authority] | None) -> Authority | dict[str, Authority]:
    """`authority` and the levels of `paths` as one `LocalWorkspace(authority=...)`: a plain level without paths."""
    if not paths:
        return authority
    return dict(paths) if authority == 'operator' else {'.': authority, **paths}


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


def _cancelled_messages(
    messages: list[ModelMessage],
    *,
    previous: Sequence[ModelMessage],
    submitted: Sequence[ModelMessage],
    run_id: str,
) -> list[ModelMessage]:
    """Keep `submitted` when cancellation lands before any message for `run_id` reached `messages`."""
    if not messages:
        return [*previous, *submitted]
    if submitted and not any(message.run_id == run_id for message in messages):
        return [*messages, *submitted]
    return messages


def interrupted_history(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """`messages` with the last one marked interrupted, so core closes unanswered calls without replaying them."""
    marked = list(messages)
    if marked:
        last = marked[-1]
        if not isinstance(last, ModelResponse) or last.state != 'suspended':
            marked[-1] = replace(last, state='interrupted')
    return marked


UNKNOWN_OUTCOME_TOOL_RETURN = (
    'The outcome of this tool call is unknown: the turn failed or was cancelled while it was running, before its '
    'result was recorded. It was not run again. Check its effects before calling it again.'
)
"""What the model is told about a call a stopped turn left running, when no tool effect recorded how it ended."""

_NOT_RUN_TOOL_RETURN = 'This tool call was held for approval when the turn stopped. It did not run.'


def _stopped_call_result(effect: ToolEffectRecord | None) -> tuple[str, Literal['interrupted', 'failed']]:
    """What the model is told about a call a stopped turn left running, and the result's outcome, given its effect."""
    match effect.status if effect else None:
        case 'completed':
            return (
                'This tool call completed, but the turn stopped before its result was recorded. It was not run again.',
                'interrupted',
            )
        case 'failed':
            return (
                'This tool call failed, and the turn stopped before its error was recorded. It was not run again.',
                'failed',
            )
        case _:
            return UNKNOWN_OUTCOME_TOOL_RETURN, 'interrupted'


def stopped_tool_calls(messages: Sequence[ModelMessage], *, response_ran: bool) -> list[ToolCallPart]:
    """The last response's unanswered calls, when the end of `messages` says they may have started running.

    Core ends a run that stopped while running a response's tools with an `'interrupted'` request holding the results
    that came in. A history that ends on the response itself may have run them too when `response_ran`: a step store
    saves the response before its tools run, so a turn that crashed after that ends there.
    """
    tail: list[ModelRequest] = []
    for response in reversed(messages):
        if not isinstance(response, ModelResponse):
            tail.insert(0, response)
            continue
        if not (tail[-1].state == 'interrupted' if tail else response_ran):
            return []
        return _unanswered_calls(response, tail)
    return []


def _unanswered_calls(response: ModelResponse, requests: Sequence[ModelRequest]) -> list[ToolCallPart]:
    """`response`'s calls that none of `requests` answered; a result answers one call of its tool and ID."""
    answered = Counter(
        (part.tool_name, part.tool_call_id)
        for request in requests
        for part in request.parts
        if isinstance(part, ToolReturnPart)
    )
    unanswered: list[ToolCallPart] = []
    for call in response.tool_calls:
        key = (call.tool_name, call.tool_call_id)
        if answered[key]:
            answered[key] -= 1
        else:
            unanswered.append(call)
    return unanswered


def close_stopped_tool_calls(
    messages: Sequence[ModelMessage],
    calls: Sequence[ToolCallPart],
    effects: Mapping[str, ToolEffectRecord],
    *,
    not_run: Collection[str] = (),
) -> list[ModelMessage]:
    """`messages` with a result for each of `calls`, so no later run executes them again.

    The result says how the call ended when its tool effect in `effects` recorded that, that it did not run when
    `not_run` holds its ID, and that its outcome is unknown otherwise.
    """
    if not calls:
        return list(messages)
    returns: list[ModelRequestPart] = []
    for call in calls:
        content, outcome = _stopped_call_result(effects.get(call.tool_call_id))
        # `started` is recorded before `Permissions` holds a call, so it doesn't show that the call ran.
        if content == UNKNOWN_OUTCOME_TOOL_RETURN and call.tool_call_id in not_run:
            content = _NOT_RUN_TOOL_RETURN
        returns.append(
            ToolReturnPart(
                tool_name=call.tool_name,
                content=content,
                tool_call_id=call.tool_call_id,
                tool_kind=call.tool_kind,
                ui_visibility=call.ui_visibility,
                metadata={SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True},
                outcome=outcome,
            )
        )
    last = messages[-1]
    if isinstance(last, ModelRequest):
        return [*messages[:-1], replace(last, parts=[*last.parts, *returns])]
    return [*messages, ModelRequest(parts=returns, state='interrupted')]


def unknown_outcome_notice(tool_names: Sequence[str]) -> str:
    """Tell the user which tool calls a stopped turn left with an unknown outcome, and that none runs again.

    A tool with several such calls is named once, with their count. The model named the tools, so their control
    characters are made inert before the notice reaches a terminal.
    """
    names = ', '.join(
        terminal_text(name, keep='') + (f' ({count} calls)' if count > 1 else '')
        for name, count in Counter(tool_names).items()
    )
    return f'Outcome unknown, not run again: {names}. Check their effects before continuing.'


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


def _steering_parts(requests: Sequence[ModelRequest]) -> list[UserPromptPart]:
    """The prompt parts of each steering request in `requests`, in order."""
    return [part for request in requests for part in request.parts if isinstance(part, UserPromptPart)]


def _steering_texts(requests: Sequence[ModelRequest]) -> list[str]:
    """The text of each steering prompt in `requests`, in order."""
    return [_steering_text(part) for request in requests for part in request.parts if isinstance(part, UserPromptPart)]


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


SESSION_CLOSED_TOOL_REASON = 'Tool call was cancelled because the session closed.'
"""Reason recorded for detached Ctrl+B tool calls still running when a session closes or switches away."""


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
        search_index: SearchIndex | None = None,
    ) -> None:
        self.delegations: DelegationTasks | None = None
        self.model_cooldowns: ModelCooldowns | None = None
        self.shell_jobs: ShellJobWatcher | None = None
        self.running_calls: Callable[[], RunningCalls | None] = lambda: None
        self.tool_reports: Callable[[], AbstractCapability[object]] = lambda: CombinedCapability([])
        self.resolve_background_tools: (
            Callable[[str], AbstractAsyncContextManager[Sequence[ModelRequestPart]]] | None
        ) = None
        """Cancel/drain unresolved detached tool calls for the active conversation, committing only after persist."""
        self.peer_input = PeerInbox()
        """Messages other local processes sent this session, which its runs read as peer data."""
        self.reads_peer_input = not _would_flatten_group(plugins)
        """Whether its last run read `peer_input`; one with a sole group capability cannot (#16708)."""
        self.runs_task: Callable[[DelegationTask], bool] = lambda record: record.status == 'running'
        """Whether a task of `delegations` runs for this session, so may run on its models; by default, any running one."""
        self.agent_folder: Path | None = None
        """Where the launch imported the agent (`--agent`), which a `LocalWorkspace('.')` it builds pins its root to.

        Set, Pax adds no workspace of its own: the agent's runs use only the one it supplies.
        """
        self._set_up_root: tuple[Path, str] | None = None
        """The folder the last run set up the agent's own workspace for, and its root as written."""
        self.conversations = conversations
        self.workspace: str = str((workspace or Path.cwd()).resolve())
        self.summary: ConversationSummary = summary or ConversationSummary(workspace=self.workspace)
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
        self.on_cancel_stage: Callable[[CancelStage], None] | None = None
        """Told what shielded cleanup step a cancelled turn is waiting on."""
        self._published = self._identity_shown()
        self.saving = Lock()
        """Held while a save writes this conversation, and by a rename, so neither misses the other's title."""
        self.step_store: StepStore | None = step_store(conversations) if conversations else None
        if isinstance(self.step_store, SessionStepStore):
            self.step_store.search_index = search_index
        self.auxiliary_store: AuxiliaryUsageStore | None = (
            AuxiliaryUsageStore(database=conversations.database) if conversations else None
        )
        self._checkpoint = PendingCheckpoint(
            PendingDeferredStore(database=conversations.database) if conversations else None,
            lambda: self.summary.id,
        )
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
        over all others but a supplied agent's own `model_settings`, or without `model_defaults`, a supplied
        agent's settings and its capabilities'. A request on another model, which a capability selected, does not
        get them. A callable is resolved before every model request, so it can change mid-run."""
        self.model_defaults: FamilyDefaults | None = None
        """Pax's default settings for a model name, beneath the agent's capabilities' settings."""
        self._running: bool = False
        """Whether a prompt is running; a second one is refused instead of closing the first turn's models."""
        self.tool_retries: int | None = None
        self.instructions = ''
        """The user's own instructions, sent after the agent's and its plugins' on each request; empty sends none.

        A stock agent rebuilt for its plugins binds them too, so delegated tasks get them; otherwise each run
        gets them. Either way they are read on each request, so changing them does not rebuild the agent."""
        self.interrupt_note = ''
        """What a cancelled turn tells the model, the `run.interrupt_note` setting; empty is Pax's own note."""
        self.trust: WorkspaceTrust | None = None
        """Whether you trust `workspace`, which sets the `authority` of the `LocalWorkspace` Pax adds to each run.

        `None` gives the folder's files `'operator'` authority, for a host that decides that itself.
        """
        self.operator_paths: Callable[[], Sequence[str]] = lambda: ()
        """Your own files that stay at `'operator'` authority when `trust` makes the folder's `'none'`.

        They are your home's skill and agent folders and instruction files: yours whatever folder you work in.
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
        """The project file's `instructions` you have not approved, stated to each run as the repository's data."""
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
        self.write_diffs: WriteDiffs | None = None
        """Records `write_file` diffs to save beside the history; `None` records none."""
        self.saved_context_window: Callable[[str], int | None] | None = None
        """The context window `/model settings` saved for a model name, which each run's requests use as its window."""
        self.saved_model_settings: Callable[[str], AgentModelSettings[DepsT] | None] | None = None
        """The saved settings for a model name, which a one-turn `model=` run sends instead of the session model's."""
        self.saved_model_defaults: Callable[[str], FamilyDefaults] | None = None
        """Family defaults for a selected model name, like `model_defaults`, for a one-turn `model=` run."""
        self.agent: AbstractAgent[DepsT, OutputT] = agent
        self._base_agent = agent
        self._bound_plugins: tuple[AgentCapability[DepsT], ...] = ()
        self._bound_model: str | None = None
        self._bound_selection: tuple[bool, tuple[str, ...]] = (False, ())
        self._bound_fallback: SelectionFallback[DepsT] | None = None
        self.deps = deps
        self.plugins: Sequence[AgentCapability[DepsT]] = tuple(plugins)
        self.usage_limits = usage_limits
        self.on_stream_event = on_stream_event
        self.on_run_start: Callable[[], None] | None = None
        """Called when a prompt's run starts, after its capabilities took their pending input, before its first request."""
        self._messages: list[ModelMessage] = list(message_history)
        self._unsaved_turn = False
        self._record_resumed: Callable[[], None] | None = None
        self._accepting_steering = False
        self._steering_closed = False
        self._run_context: RunContext[DepsT] | None = None
        self._last_context: RunContext[DepsT] | None = None
        """The running turn's latest context, kept past its stream to find the steering left in its queue."""
        self._pending_steering: list[ModelRequest] = []
        self._steering_requests: dict[str, ModelRequest] = {}
        """The steering enqueued in the running turn's run that it has not delivered yet, by enqueue ID."""
        self._accepted_steering: list[ModelRequest] = []
        """Every steering request the running turn accepted, in order."""
        self._delivered_steering_parts: dict[int, tuple[ModelRequestPart, ...]] = {}
        """The parts each accepted steering request put in the running turn's history when delivered, by request id."""
        self._completed_run: str | None = None
        """The run of the last turn that completed, whose history holds everything it delivered."""
        self._delivered_steering = 0
        self._steering_delivered_at = 0.0
        self._held_steering: list[ModelRequest] = []
        """The steering the last turn's model never read, as the turn ended first, which the next prompt sends first."""
        self.on_unread_steering: Callable[[Sequence[str]], None] | None = None
        """Called with the text of the steering held for the next prompt when a new or resumed conversation drops it."""
        self.unread_steering: list[str] = []
        """The text of the steering held for the next prompt; a new or resumed conversation drops it."""
        self.unknown_outcome_calls: tuple[str, ...] = ()
        """The tools whose calls the last turn left running when it failed or was cancelled, with no recorded outcome.

        Their calls got a result saying so, and never run again."""
        self._monty_notes: list[tuple[str, MontyCellPart]] = []
        """Cells the user ran in Monty since the last prompt, with the conversation they ran in."""
        self.typed_prompt: str | Sequence[UserContent] | None = None
        """What the user typed for the running prompt and steered it with, nothing Pax added; `None` outside one."""
        self.on_context_usage: Callable[[int], None] | None = None
        self.on_usage: Callable[[Sequence[ModelMessage]], None] | None = None
        """Told the conversation so far, history included, after each model response of a streamed run."""
        self.on_usage_changed: Callable[[], None] | None = None
        """Told when recorded auxiliary usage or between-turn committed history changes, so the footer updates."""
        self.on_history_replaced: Callable[[], Awaitable[None]] | None = None
        """Told when the saved history changed other than by a turn adding to its end; the shell fires it to plugins."""
        self.on_context_window: Callable[[int], None] | None = None
        """Told the context window of each streamed request's model, when its profile knows one."""
        self.on_setup_error: Callable[[CapabilitySetupError], None] | None = None
        """Told when a guarded plugin capability rejected its configuration, before the failed turn's error propagates."""

    @property
    def running(self) -> bool:
        """Whether a run, resume, or history replacement holds the conversation now."""
        return self._running

    @property
    def steering_closed(self) -> bool:
        """Whether the running prompt's run has ended, so steering can no longer reach it."""
        return self._steering_closed

    @property
    def pending_deferred_store(self) -> PendingDeferredStore | None:
        """Where pauses left waiting on an approval or question are saved; `None` without saved conversations."""
        return self._checkpoint.store

    @property
    def pending_deferred(self) -> DeferredToolRequests | None:
        """Deferred approvals or questions left pending when the resumed session stopped; `None` when none."""
        return self._checkpoint.requests

    async def dismiss_pending_deferred(self) -> None:
        """Drop pending deferred requests after a cancelled re-ask and settle the saved pause.

        Settling records that the user declined the re-ask, so a later restart falls back to interrupted
        history instead of asking again.
        """
        self._checkpoint.requests = None
        self._mark_interrupted()
        await self._checkpoint.settle()

    async def settle_pending_checkpoint(self) -> None:
        """Settle the saved pause after the user interrupted it, so restart never re-asks it."""
        await self._checkpoint.settle()

    @property
    def messages(self) -> list[ModelMessage]:
        """Return a snapshot of the conversation's message list."""
        return list(self._messages)

    def _write_diff_store(self, conversation_id: str | None = None) -> SqliteWriteDiffs | None:
        """The side store for `conversation_id` (this conversation's by default), when saved."""
        if self.conversations is None:
            return None
        return SqliteWriteDiffs(
            database=self.conversations.database, conversation_id=conversation_id or self.summary.id
        )

    def track_write_diffs(self, seed: Mapping[str, WriteDiff] | None = None) -> None:
        """Record `write_file` diffs from now on, starting from the `seed` entries still in the history."""
        self.write_diffs = WriteDiffs()
        self.write_diffs.bind_store(self._write_diff_store())
        if seed:
            self.write_diffs.seed_committed(seed)
            self.write_diffs.retain(self._messages)

    def write_diff_entries(self) -> dict[str, WriteDiff]:
        """The committed write diffs, by tool-call ID."""
        return self.write_diffs.committed_entries() if self.write_diffs is not None else {}

    def _copy_write_diffs(self, source_id: str, target_id: str, messages: list[ModelMessage]) -> None:
        """Copy `source_id`'s diffs still in `messages` to `target_id` and bind to its store. Blocking."""
        assert self.write_diffs is not None
        source = self._write_diff_store(source_id)
        assert source is not None
        source.copy_to(target_id, messages)
        self.write_diffs.bind_store(self._write_diff_store(target_id), load=True)

    def locate_part(self, part: TextPart) -> tuple[ModelResponse, int] | None:
        """The latest response holding `part`, with its index there; `None` when none does.

        A running turn counts: its finished responses are searched too. The very `part` is tried first, since
        two responses can hold equal text. The renderer sets the part its stream or the replayed history
        carried, so identity matches while the history is the one the transcript was drawn from. After a copy
        (persistence, compaction) an equal part matches instead, and when several responses hold equal parts
        the latest is named.
        """
        context = self._run_context
        messages = context.messages if context is not None else self._messages
        parts = [
            (response, index, other)
            for response in reversed(messages)
            if isinstance(response, ModelResponse)
            for index, other in enumerate(response.parts)
        ]
        found = [(response, index) for response, index, other in parts if other is part]
        found = found or [(response, index) for response, index, other in parts if other == part]
        return found[0] if found else None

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
        """The saved title; `None` until the first prompt or `/rename` saves one."""
        return self.summary.title if self.summary.revision else None

    @property
    def user_titled(self) -> bool:
        """Whether the user typed the title, which naming never replaces."""
        return self.summary.title_source == 'user'

    def _identity_shown(self) -> tuple[str, str | None, bool]:
        return self.conversation_id, self.title, self.user_titled

    async def _publish(self) -> None:
        """Tell `on_change` about a new conversation ID or title, once per change."""
        identity = self._identity_shown()
        if identity == self._published:
            return
        self._published = identity
        if self.on_change is not None:
            await self.on_change(ConversationChanged(conversation_id=identity[0], title=identity[1]))

    async def deleted(
        self,
        conversation_id: str,
        *,
        reason: ConversationDeletedReason = 'deleted',
        workspace: str | Path | None = None,
        repository: str | Path | None = None,
    ) -> None:
        """Tell `on_delete` that `conversation_id` was deleted or claimed fresh, so plugins can drop its state."""
        if self.on_delete is not None:
            target = self.workspace if workspace is None else workspace
            await self.on_delete(
                ConversationDeleted(
                    conversation_id=conversation_id,
                    reason=reason,
                    directory=Path(target) if target else None,
                    repository=Path(repository) if repository else None,
                )
            )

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
                if self._checkpoint.store is not None:
                    await self._checkpoint.store.delete(conversation_id)
            if conversation_id is not None and (store := self._write_diff_store(conversation_id)) is not None:
                await to_thread.run_sync(store.delete)
            await self.flush_background_tools()
            cleared = len(self._messages)
            self._messages = []
            self._checkpoint.reset()
            self._auxiliary_usage.clear()
            self._drop_held_steering()
            # Peer messages were addressed to the conversation this replaces.
            self.peer_input.clear()
            telemetry.record('conversation cleared', messages=cleared)
            self.summary = ConversationSummary(id=conversation_id or str(uuid4()), workspace=self.workspace)
            if self.write_diffs is not None:
                await to_thread.run_sync(partial(self.write_diffs.bind_store, self._write_diff_store(), load=True))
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
        truncated = count < len(self._messages)
        self._running = True
        try:
            if conversation_id is not None:
                await self._ensure_unused(conversation_id)
            await self._flush_unsaved_turn()
            await self.flush_background_tools()
            source = self.summary
            copied = self._fork_messages(count, truncated=truncated)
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
            self._checkpoint.reset()
            if self.write_diffs is not None:
                await to_thread.run_sync(self._copy_write_diffs, source.id, saved.id, copied)
            self._auxiliary_usage.clear()
            self._drop_held_steering()
            self.peer_input.clear()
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

    def _fork_messages(self, count: int, *, truncated: bool) -> list[ModelMessage]:
        copied = list(self._messages[:count] if truncated else self._messages)
        return interrupted_history(copied) if self._checkpoint.requests is not None else copied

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

    async def renamed(self, *, conversation_id: str, title: str, manual: bool = False) -> None:
        """Adopt a title already saved for `conversation_id`, `manual` if the user typed it, if that is this conversation."""
        if conversation_id == self.summary.id:
            source = 'user' if manual else self.summary.title_source
            self.summary = replace(self.summary, title=title, title_source=source)
            await self._publish()

    async def save_titled(self, title: str) -> None:
        """Save this conversation before its first prompt, under a title the user typed; the caller holds `saving`."""
        assert self.conversations is not None
        summary = await self._with_checkout(replace(self.summary, title=title, title_source='user', model=self.model))
        self.summary = await self._committed(self.conversations.save(summary=summary, messages=self._messages))

    def replace_messages(self, messages: Sequence[ModelMessage]) -> None:
        """Swap the retained history, as `/compact` does after summarising it."""
        if self._running:
            raise RuntimeError('Cannot replace the history of a running conversation')
        self._messages = list(messages)
        if self.write_diffs is not None:
            self.write_diffs.retain(self._messages)

    async def flush_background_tools(self, *, reason: str = SESSION_CLOSED_TOOL_REASON) -> bool:
        """Resolve any running or undelivered detached tool calls and persist their outcomes into history."""
        if self.resolve_background_tools is None:
            return False
        async with self.resolve_background_tools(reason) as parts:
            if not parts or not self._messages:
                return False
            await self._persist_messages([*self._messages, ModelRequest(parts=list(parts))])
            return True

    async def _persist_messages(self, messages: Sequence[ModelMessage]) -> None:
        if self.conversations is not None:
            async with self.saving:
                summary = await self._with_checkout(
                    replace(self.summary, outcome='ready', run_id=None, model=self.model)
                )
                # Cancelled once the store committed, the session keeps that revision, so its next save, of the history
                # from before this replacement, isn't refused as changed in another process.
                self.summary = await self._committed(self.conversations.save(summary=summary, messages=messages))
            self._unsaved_turn = False
        self._messages = list(messages)
        if self.write_diffs is not None:
            self.write_diffs.retain(self._messages)
            await to_thread.run_sync(self.write_diffs.sync_store)

    async def commit_messages(self, messages: Sequence[ModelMessage]) -> None:
        """Persist a between-turn history replacement before publishing it."""
        if self._running:
            raise RuntimeError('Cannot replace the history of a running conversation')
        self._running = True
        try:
            await self._persist_messages(messages)
            await self._checkpoint.drop()
        finally:
            self._running = False
        await self._replaced()

    async def _replaced(self) -> None:
        if self.on_usage_changed is not None:
            self.on_usage_changed()
        if self.on_history_replaced is not None:
            await self.on_history_replaced()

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
                # As in `_bind_prompt`: beside a sole group, an append makes core flatten it (#16708).
                if not _would_flatten_group(run_capabilities):
                    run_capabilities += [ClampOversizedParts[DepsT](), RetryOversizedParts[DepsT]()]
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
            await self._replaced()
            release_freed_memory_soon()
        return result

    async def resume(
        self,
        conversation_id: str,
        *,
        allow_other_directory: bool = False,
        record: bool = True,
        unarchive: bool = True,
        continuation: Continuation | None = None,
        unattended: bool = False,
        fork: bool = False,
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
        caller that claimed it already, so it is not looked up again. `unattended=True` (no one to ask, as in
        headless `-p --resume`) words a restored pending pause as denied, because the coming turn's prompt
        fails it closed instead of re-asking. `fork=True` (startup `--fork-session`) restores the pause as
        interrupted history instead of restoring it for re-ask, so the notice matches what the fork keeps.
        """
        continuation = continuation or await self.continuation(conversation_id)
        with self.claim(continuation.conversation_id):
            notice = await self._restore(
                continuation.conversation_id,
                allow_other_directory=allow_other_directory,
                record=record,
                unarchive=unarchive,
                busy=continuation.busy,
                unattended=unattended,
                fork=fork,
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

    async def _prepare_restore(self, conversation_id: str, *, allow_other_directory: bool) -> SavedConversation:
        if self.conversations is None:
            raise ValueError('Session persistence is not configured')
        await self._flush_unsaved_turn()
        saved = await self.conversations.get(conversation_id=conversation_id)
        if not allow_other_directory:
            self.check_workspace(saved.summary.workspace)
        if await self.flush_background_tools() and conversation_id == self.summary.id:
            saved = await self.conversations.get(conversation_id=conversation_id)
        return saved

    async def _restore(
        self,
        conversation_id: str,
        *,
        allow_other_directory: bool,
        record: bool,
        unarchive: bool,
        busy: SessionConflict | None = None,
        unattended: bool = False,
        fork: bool = False,
    ) -> str:
        """Restore `conversation_id`, or a new fork of it when a live process runs it.

        `busy` tells why the conversation asked for could not be continued, when this is an existing fork of it.
        """
        if self._running:
            raise RuntimeError('Cannot resume during a running conversation')
        self._running = True
        try:
            saved = await self._prepare_restore(conversation_id, allow_other_directory=allow_other_directory)
            assert self.conversations is not None
            # Forking a fork again for a stale mark would pile up copies.
            forking = None if stale_fork_mark(saved.summary) else busy_conflict(saved.summary)
            messages, warning, pending = await self._restore_messages(
                saved.summary, saved.messages, forking=forking, unattended=unattended, fork=fork
            )
            # Converted as it loads, not in the store: what an older Pax saved of an import's harness context.
            messages = with_imported_parts(messages)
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
                if self.write_diffs is not None:
                    await to_thread.run_sync(self._copy_write_diffs, saved.summary.id, summary.id, list(messages))
                notice = (
                    f'{forking} Resumed a fork of it instead: {summary.title} ({summary.id}). '
                    'The original keeps running there and may still change files. No tools were replayed.'
                )
            assert self.auxiliary_store is not None
            loaded_auxiliary = await self.auxiliary_store.get(summary.id)
            self._messages = list(messages)
            self._checkpoint.requests = None if pending is None else pending.requests
            self.summary = summary
            if forking is None and self.write_diffs is not None:
                await to_thread.run_sync(partial(self.write_diffs.bind_store, self._write_diff_store(), load=True))
            self._auxiliary_usage = {entry.source: entry for entry in loaded_auxiliary}
            self._drop_held_steering()
            self.peer_input.clear()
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
        unattended: bool = False,
        fork: bool = False,
    ) -> tuple[list[ModelMessage], str, PendingDeferred | None]:
        """Resolve restored messages, notice suffix, and matching pending deferred state for `summary`."""
        # A restore about to be forked (busy-fork or startup `--fork-session`), or continued in another folder than
        # the paused model saw, drops the pause as interrupted history: its calls must not run where their paths
        # and permission rules differ, and the notice carries the interrupted wording.
        pending = await self._checkpoint.restore(
            summary, forking=forking is not None or fork, here=summary.workspace == self.workspace
        )
        if pending is not None:
            return pending.messages, pending_notice(pending.requests, unattended=unattended), pending
        messages = saved_messages
        if summary.outcome == 'running' and summary.run_id and self.step_store:
            snapshot = await self.step_store.latest_snapshot(run_id=summary.run_id, include_interrupted=True)
            if snapshot is not None:
                messages = snapshot.messages
        if summary.outcome in ('running', 'failed', 'cancelled'):
            # A crashed turn's snapshot can end on a response whose calls were already running.
            messages, unknown = await self._close_stopped_calls(
                messages, run_id=summary.run_id, response_ran=summary.outcome == 'running'
            )
            notice = ' Interrupted session: inspect external effects before continuing. No tools were replayed.'
            if unknown:
                notice += f' {unknown_outcome_notice(unknown)}'
            return interrupted_history(messages), notice, None
        return messages, '', None

    async def _close_stopped_calls(
        self,
        messages: Sequence[ModelMessage],
        *,
        run_id: str | None,
        response_ran: bool,
        not_run: Collection[str] = (),
    ) -> tuple[list[ModelMessage], tuple[str, ...]]:
        """`messages` with the calls a stopped turn may have left running closed, and the tools of the unknown ones.

        A call's tool effect, recorded under `run_id` when the session saves steps, says how it ended where it
        recorded that; a store that can't be read leaves every such call unknown.
        """
        calls = stopped_tool_calls(messages, response_ran=response_ran)
        effects: dict[str, ToolEffectRecord] = {}
        if calls and run_id is not None and self.step_store is not None:
            try:
                for call in calls:
                    effect = await self.step_store.get_tool_effect(run_id=run_id, tool_call_id=call.tool_call_id)
                    if effect is not None:
                        effects[call.tool_call_id] = effect
            except sqlite3.Error as exc:
                logging.getLogger(__name__).warning("Could not read the stopped turn's tool effects: %s", exc)
                # Without the effects, no call is said not to have run.
                effects, not_run = {}, ()
        unknown = tuple(
            call.tool_name
            for call in calls
            if call.tool_call_id not in not_run
            and ((effect := effects.get(call.tool_call_id)) is None or effect.status == 'started')
        )
        return close_stopped_tool_calls(messages, calls, effects, not_run=not_run), unknown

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
        if self.write_diffs is not None:
            self.write_diffs.commit(self._messages)
            await to_thread.run_sync(self.write_diffs.sync_store)
        if self.conversations is None:
            return
        async with self.saving:
            self.summary = await self._committed(
                self.conversations.save(
                    summary=replace(self.summary, outcome=outcome, model=self.model, owner_pid=None),
                    messages=self._messages,
                )
            )
        self._unsaved_turn = False

    async def _committed(self, write: Awaitable[ConversationSummary]) -> ConversationSummary:
        """Await a store write of this conversation, keeping the revision it committed if cancelled meanwhile.

        Esc and Ctrl+C cancel a turn, or a command such as `/compact`, with `Task.cancel`, which the shield around the
        store's worker thread doesn't stop: the thread commits while the caller moves on. The session would then keep
        the revision from before that commit, and every later save of the conversation would be refused as changed in
        another process.

        So the write runs in a task of its own, and a cancelled caller cancels it through anyio instead: a write that
        hasn't reached the worker thread, or that is stuck, ends at once, while the store's shield lets a commit in
        that thread finish, and its revision is kept.
        """
        scope = CancelScope()

        async def run() -> ConversationSummary | None:
            with scope:
                return await write
            return None

        writing = asyncio.ensure_future(run())
        try:
            saved = await asyncio.shield(writing)
        except asyncio.CancelledError:
            scope.cancel()
            # Waited out as `Interrupts.run` waits out a cancelled operation: the shield stops anyio cancelling
            # this wait again on every await, and a second `Task.cancel` is absorbed.
            with CancelScope(shield=True):
                while not writing.done():
                    with suppress(asyncio.CancelledError):
                        await asyncio.wait({writing})
            with suppress(Exception):  # A write that failed committed nothing to keep.
                self.summary = writing.result() or self.summary
            raise
        assert saved is not None, 'only a cancelled turn cancels the write'
        return saved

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

    def _run_settings(
        self,
        models: Sequence[str],
        *,
        model_settings: AgentModelSettings[DepsT] | None = None,
        override_active: bool = False,
        turn_model: str | None = None,
    ) -> AgentModelSettings[DepsT] | None:
        """`model_settings` for requests on this turn's model only: any of `models`, else the agent's own.

        A run on another model sends that model's own saved settings (when the shell wired
        `saved_model_settings`), keyed on `turn_model` (the name the user typed, a chain or pool
        included), with this turn's `model_settings` over them. On the session model, this turn's
        `model_settings` ride over the session's instead of replacing them, so a bare `+EFFORT`
        turn keeps the session model's other saved fields. Saved settings fill only what a supplied
        agent's own `model_settings` leave unset.
        """
        base = self._turn_base_settings(models, override_active=override_active, turn_model=turn_model)
        if base is not None and self._supplied:
            # With `ModelDefaults` in the run, take the agent's settings as it found them, never resolving them again.
            found = self._run_defaults(override_active=override_active, turn_model=turn_model) is not None
            base = partial(_saved_beneath_agent, base, found)
        settings = base if model_settings is None else _merge_settings_over(base, model_settings)
        own = self.agent.model
        names = set(models) or ({own if isinstance(own, str) else own.model_name} if own is not None else set())
        if settings is None or not names:
            return settings

        def for_own_model(ctx: RunContext[DepsT]) -> ModelSettings:
            if requested_model(ctx) not in names:
                return ModelSettings()
            return settings(ctx) if callable(settings) else settings

        return for_own_model

    @property
    def _supplied(self) -> bool:
        """Whether the agent is one Pax was given, not its stock agent."""
        return not isinstance(self._base_agent, StockAgent)

    def _run_defaults(self, *, override_active: bool, turn_model: str | None) -> FamilyDefaults | None:
        """The session's family defaults, or on a one-turn override, `turn_model`'s own."""
        # Passed per run, not kept on the session, so runs beside a turn keep the session defaults.
        if not override_active:
            return self.model_defaults
        if self.saved_model_defaults is None or turn_model is None:
            return None
        return self.saved_model_defaults(turn_model)

    def _turn_base_settings(
        self, models: Sequence[str], *, override_active: bool, turn_model: str | None
    ) -> AgentModelSettings[DepsT] | None:
        """The saved settings this turn rides on: the target model's own on an override, else the session's."""
        if not override_active:
            return self.model_settings
        lookup = turn_model if turn_model is not None else (models[0] if models else None)
        if self.saved_model_settings is None or lookup is None:
            return None
        return self.saved_model_settings(lookup)

    async def _models(self, *, model: str | None = None) -> Sequence[str]:
        """What `model` (default: the selected model) runs on, in order, as `expand_model` lists it."""
        selected = self.model if model is None else model
        if selected is None:
            return ()
        models = self.expand_model(selected)
        return await models if isinstance(models, Awaitable) else models

    def _bind(
        self,
        models: Sequence[str],
        *,
        override_models: Sequence[str] = (),
        override_active: bool = False,
        turn_model: str | None = None,
    ) -> tuple[str | None, list[AgentCapability[DepsT]]]:
        """The model to pass to the next run and its run-level capabilities, rebinding a stock agent first.

        The run starts on the first of `override_models` (if set) or `models`, and falls back through the
        rest with a `SelectionFallback`. A stock agent keeps the session's selection bound so delegated
        tasks keep its fallback and a one-turn override never leaks into later turns.
        """
        selected = models[0] if models else None
        selection: list[AgentCapability[DepsT]] = []
        if selected is not None:
            selection.append(SessionModels[DepsT](self._resolve_model_id))
        if len(models) > 1:
            selection.append(SelectionFallback[DepsT](*models, cooldowns=self.model_cooldowns))
        run_model = selected
        capabilities = [*self.plugins, *selection]
        if isinstance(self._base_agent, StockAgent):
            bound_model = self._bind_stock_selection(self._base_agent, selection, models, selected)
            run_model = None if bound_model is not None else run_model
            # Already bound to the stock agent, including delegation and guardrails.
            capabilities = []
        if override_models:
            run_model, capabilities = self._apply_override_selection(
                capabilities, selected=selected, override_models=override_models
            )
        return run_model, [
            *capabilities,
            *self._per_run_capabilities(override_active=override_active, turn_model=turn_model),
        ]

    def _bind_stock_selection(
        self,
        stock: StockAgent[DepsT, OutputT],
        selection: list[AgentCapability[DepsT]],
        models: Sequence[str],
        selected: str | None,
    ) -> str | None:
        """Bind the session selection into a stock agent once it changes; return the agent's bound model name."""
        # Pax's default is the agent's own model, so a capability that selects one wins.
        agent_model = None if self.model_chosen else selected
        # What `selection` binds: `SessionModels` for any selection, and the chain behind its fallback.
        bound_selection = (selected is not None, tuple(models) if len(models) > 1 else ())
        if (
            agent_model != self._bound_model
            or bound_selection != self._bound_selection
            or len(self.plugins) != len(self._bound_plugins)
            or any(new is not old for new, old in zip(self.plugins, self._bound_plugins))
        ):
            instructions = Capability[DepsT](instructions=self._user_instructions)
            self.agent = stock.with_plugins([*self.plugins, *selection, instructions], model=agent_model)
            self._bound_plugins = tuple(self.plugins)
            self._bound_model = agent_model
            self._bound_selection = bound_selection
            self._bound_fallback = next(
                (cast('SelectionFallback[DepsT]', c) for c in selection if isinstance(c, SelectionFallback)), None
            )
        return agent_model

    def _apply_override_selection(
        self,
        capabilities: list[AgentCapability[DepsT]],
        *,
        selected: str | None,
        override_models: Sequence[str],
    ) -> tuple[str, list[AgentCapability[DepsT]]]:
        """Swap run-level model resolution and fallback for a one-turn override without rebinding `self.agent`.

        `prompt()` refuses the turn ahead of `_bind_prompt` when the run's only capability is a
        workspace-supplying group (see `_refuse_override_if_group`), so appending beside one
        cannot happen here. Preserving the group while composing is core's job (#16708).
        """
        additions: list[AgentCapability[DepsT]] = []
        is_stock = isinstance(self._base_agent, StockAgent)
        if not is_stock or selected is None:
            additions.append(SessionModels[DepsT](self._resolve_model_id))
        if len(override_models) > 1:
            additions.append(SelectionFallback[DepsT](*override_models, cooldowns=self.model_cooldowns))
        if not additions:
            return override_models[0], capabilities
        base = capabilities if is_stock else [*self.plugins]
        return override_models[0], [*base, *additions]

    def _per_run_capabilities(
        self, *, override_active: bool = False, turn_model: str | None = None
    ) -> list[AgentCapability[DepsT]]:
        """What each run adds whether or not the agent is rebound: model defaults and windows, project instructions."""
        capabilities: list[AgentCapability[DepsT]] = []
        if (defaults := self._run_defaults(override_active=override_active, turn_model=turn_model)) is not None:
            capabilities.append(ModelDefaults[DepsT](defaults, supplied=self._supplied))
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
        records = self.delegations.records.values() if self.delegations is not None else ()
        return frozenset(r.id for r in records if not running or self.runs_task(r))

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
        """Close the models this session resolved, as when it ends, though its caller is cancelled."""
        self._retired_models.append((self._models_stack, frozenset()))
        self._models_stack, self._resolved = AsyncExitStack(), {}
        with move_on_after(5, shield=True):
            await self._close_retired_models(all_of_them=True)

    def steering_status(self) -> str:
        """The footer divider's steering label: pending, held for the next prompt, or recently delivered.

        Empty when there's none. Delivered means included in history, not acknowledged by the provider. The delivered
        count covers the whole turn; it clears a few seconds after the last delivery, or when the turn ends.
        """
        if count := len(self._pending_steering) + len(self._steering_requests):
            return f'Steering at next checkpoint: {count}'
        if self._held_steering and not self.running:
            return f'Steering held for your next prompt: {len(self._held_steering)}'
        if self._delivered_steering and monotonic() - self._steering_delivered_at < 5:
            return f'Steering delivered: {self._delivered_steering}'
        return ''

    def steer(self, text: str, *, images: Sequence[BinaryContent] = ()) -> bool:
        """Deliver input to the active run, or decline when no run is accepting input."""
        if not self._accepting_steering:
            return False
        # A blank text beside images is left out: some providers reject an empty text block.
        content: Sequence[UserContent] = [*([text] if text or not images else []), *images]
        request = ModelRequest(parts=[UserPromptPart(content if images else text)], metadata={STEERING: True})
        if self._last_context is None:
            self._pending_steering.append(request)
        else:
            # The queue belongs to the run, not to an individual node's stream. Core closes it
            # before after_run hooks, while the prompt can still be waiting for those hooks.
            try:
                enqueue_id = self._last_context.enqueue(request, priority='asap')
            except UserError:
                self._steering_closed = True
                return False
            assert enqueue_id is not None
            self._steering_requests[enqueue_id] = request
        self._accepted_steering.append(request)
        # Only steering the run accepted counts as what the user typed for this turn.
        typed = self.typed_prompt
        self.typed_prompt = [*([typed] if isinstance(typed, str) else typed or ()), *content]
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
                    event_stream_handler=self._stream_events,
                )
        finally:
            self._running = False
            await self._end_turn_models()
        self._monty_notes.append((self.summary.id, cell.part()))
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
        """Keep the folder and level that `_add_local_workspace` sets for `run_folder_authority` to one run."""
        token = _FOLDER_AUTHORITY.set(_FOLDER_AUTHORITY.get())
        try:
            yield
        finally:
            _FOLDER_AUTHORITY.reset(token)

    @property
    def configured_capabilities(self) -> list[AgentCapability[DepsT]]:
        """The agent's own capabilities and the ones a caller passed as `plugins`: what a run's workspace comes from."""
        return [*(agent_capabilities(self.agent) or ()), *self.plugins]

    async def agent_shell_line_workspace(
        self, run_level: Sequence[AgentCapability[DepsT]], supplier: AbstractCapability[DepsT]
    ) -> ShellLineWorkspace:
        """The workspace `supplier`, which Pax can't open itself, gives the agent's next run, for a `!` line.

        It's chosen as that run would choose it, from the history, the agent's capabilities and `run_level`, calling
        capability functions but none of a run's hooks, on the session's model. Raises `UserError` when there's
        none, such as for an agent that chooses its workspace in its own runs, or when it doesn't exist yet: a line
        must not create an environment that no run records, such as a sandbox before the first prompt.
        """
        models = await self._models()
        # A name Pax leaves to core, as a run's `SessionModels` does, is inferred from the name itself.
        model = (await self._session_model(models[0]) or models[0]) if models else None
        with self.shell_line_scope():
            workspace = await select_workspace_outside_run(
                self.agent,
                deps=self.deps,
                message_history=self.messages,
                capabilities=run_level,
                model=model,
                # As its runs pass it, so a fork or a fresh conversation picks the workspace its next run will.
                conversation_id=self.summary.id,
                # A configured capability supplies the workspace here, so Pax adds no `LocalWorkspace` of its own.
                workspace=self._run_workspace(self.messages, added_local=False),
            )
        if workspace is None:
            raise UserError(
                f"This conversation's commands run in {type(supplier).__name__}, which `!` lines cannot reach. "
                'Nothing ran.'
            )
        # Named after the backend chosen, which follows the history's ref, not necessarily `supplier`: its first
        # public class, so `SSHWorkspaceBackend` reads as the `SSHWorkspace` you registered.
        backend = workspace_layers(workspace)[-1]
        name = next(cls for cls in backend.__mro__ if not cls.__name__.startswith('_')).__name__.removesuffix('Backend')
        if workspace.ref is None:
            raise UserError(
                f"This conversation's commands run in {name}, which your first prompt sets up. Nothing ran."
            )
        return ShellLineWorkspace(workspace=workspace, name=name)

    @contextmanager
    def shell_line_scope(self) -> Generator[None]:
        """Give a `!` line's or a command's workspace, such as the sandbox's, the folder's trust, as a run's gets it."""
        with self._folder_authority():
            set_folder_authority(
                self.workspace,
                self._authority(),
                None,
                trust=self.trust or self.folder_trust,
                resolve_trust=self.resolve_trust,
            )
            yield

    def _authority(self) -> Authority:
        trust = self.trust or self.folder_trust
        return 'operator' if trust is None else trust.authority

    async def _add_local_workspace(self, capabilities: list[AgentCapability[DepsT]]) -> bool:
        """Add Pax's `LocalWorkspace` to a run's `capabilities` unless a configured one supplies it; whether it did.

        A `ConversationWorkspace` that supplies the run's workspace is awaited to `attach` it first.

        The agent's own `LocalWorkspace` in the folder Pax picked gets the same setup (`agent_workspace`). With
        `agent_folder` set (`--agent`), Pax adds none of its own and returns `False`. It reads `trust` once: its
        authority goes to the run's `run_folder_authority`, the agent's own workspace and Pax's.
        """
        configured = self.configured_capabilities
        authority = self._authority()
        await attach_conversation_workspace(configured, self._messages)

        async def path_authority_in(working_dir: Path | str) -> dict[str, Authority] | None:
            return await to_thread.run_sync(
                partial(
                    workspace_path_authority,
                    self.global_instruction_files(),
                    self.untrusted_paths(),
                    working_dir=working_dir,
                    authority=authority,
                    trust=self.trust,
                    operator_paths=self.operator_paths(),
                )
            )

        # Your own files keep `'operator'` in the run's `LocalWorkspace`s, Pax's and the agent's own, for the folder
        # `trust` lowers. `set_folder_authority` keeps only the lowered paths, so a `/workspace` copy takes the folder's
        # `authority` alone.
        untrusted = self.untrusted_paths()
        session_paths = await enter_run_folder(
            self.workspace,
            authority,
            global_files=self.global_instruction_files(),
            untrusted=lambda: untrusted,
            trust=self.trust or self.folder_trust,
            resolve_trust=self.resolve_trust,
            operator_trust=self.trust,
            operator_paths=self.operator_paths(),
        )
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

    def _take_monty_notes(self) -> list[MontyCellPart]:
        """The cells run in this conversation since the last prompt; others are dropped."""
        notes = [note for conversation_id, note in self._monty_notes if conversation_id == self.summary.id]
        self._monty_notes.clear()
        return notes

    async def _bind_prompt(
        self,
        text: str | None,
        previous: Sequence[ModelMessage],
        *,
        model: str | None = None,
        override_active: bool = False,
    ) -> tuple[str | None, Sequence[str], list[AgentCapability[DepsT]], Literal['new'] | None]:
        """`_bind` for a prompt, plus its task reports, peer messages and Pax's `LocalWorkspace`, and the run's `workspace`.

        The `workspace` is `'new'` when `previous` last worked in a local directory none of the run's `LocalWorkspace`s
        has as its root. With `shell_jobs`, the watcher's reports capability is added. With `usage_limits`
        (`run.request_limit`), the last request the limits allow answers instead of raising. Both are omitted
        when the sole run-level capability is a non-deferred `CombinedCapability` subclass, where appending
        would make core flatten its overrides (#16708).
        """
        session_models = await self._models()
        override_models = await self._models(model=model) if model is not None else ()
        run_model, capabilities = self._bind(
            session_models,
            override_models=override_models,
            override_active=override_active,
            turn_model=model,
        )
        if self.delegations is not None:
            capabilities.append(
                DelegationReports(
                    self.delegations,
                    conversation_id=self.summary.id,
                    priority='asap' if text is None else 'when_idle',
                )
            )
        before_workspace = len(capabilities)
        workspace = self._run_workspace(previous, added_local=await self._add_local_workspace(capabilities))
        # Beside a sole group, an append makes core flatten it (#16708): such a session takes no peer messages.
        self.reads_peer_input = not _would_flatten_group(capabilities)
        if not self.reads_peer_input and (unread := len(self.peer_input.pending)):
            # Taken while the last run could read them; this one never will, so they are dropped, not held.
            self.peer_input.clear()
            logging.getLogger(__name__).warning('Dropped %d peer message(s) this run cannot read (#16708)', unread)
        if self.reads_peer_input:
            self._append_prompt_capabilities(capabilities, before_workspace=before_workspace)
        return run_model, override_models or session_models, capabilities, workspace

    def _append_prompt_capabilities(self, capabilities: list[AgentCapability[DepsT]], *, before_workspace: int) -> None:
        # Before the workspace, so a sandbox plugin listed earlier still supplies it.
        peers = Peers[DepsT](
            self.peer_input, address='session', tools=(), max_received_per_request=None, id='pax_peer_input'
        )
        capabilities[before_workspace:before_workspace] = [
            peers,
            ClampOversizedParts[DepsT](),
            RetryOversizedParts[DepsT](),
            _HeldCallWatch[DepsT](self._checkpoint),
        ]
        if self.shell_jobs is not None:
            capabilities.append(self.shell_jobs.reports())
        if (calls := self.running_calls()) is not None:
            capabilities.append(BackgroundTools[DepsT](tools=[], model_facing=False, calls=calls, id=None))
            capabilities.append(self.tool_reports())
        if self.usage_limits is not None:
            capabilities.append(_FallbackWrapUp[DepsT]())
        if self.on_run_start is not None:
            capabilities.append(_RunStarted[DepsT](self.on_run_start))

    def _run_workspace(self, previous: Sequence[ModelMessage], *, added_local: bool) -> Literal['new'] | None:
        """A run's `workspace`: `'new'` when `previous` last worked in a local directory none of its roots are.

        `added_local` is whether Pax added its own `LocalWorkspace` to the run, rooted at this session's folder.
        """
        roots: set[str] | None = None
        if added_local:
            roots = {self.workspace}
        elif self.agent_folder is not None and supplies_workspace(self.configured_capabilities):
            roots = local_workspace_roots(self.configured_capabilities)
        # A conversation resumed from another directory: work in this session's.
        return 'new' if roots is not None and _stale_local_workspace(previous, roots) else None

    async def _save_running_turn(
        self, *, run_id: str, text: str | None, previous: Sequence[ModelMessage], submitted: Sequence[ModelMessage]
    ) -> None:
        if self.conversations is None:
            return
        accepted: list[ModelMessage] = [*previous, *submitted]
        async with self.saving:
            candidate = replace(self.summary, run_id=run_id, owner_pid=os.getpid(), model=self.model)
            if self.summary.revision == 0:
                candidate = replace(candidate, title=_first_title(text))
            self.summary = await self._save_running_head(
                await self._with_checkout(replace(candidate, outcome='running')), accepted
            )
        # `accepted` holds every earlier turn, one left unsaved by a locked database included.
        self._unsaved_turn = False
        self._messages = accepted

    async def _save_running_head(
        self, summary: ConversationSummary, messages: Sequence[ModelMessage]
    ) -> ConversationSummary:
        """Save the running head, trying again while other Pax sessions keep `sessions.db` locked past the busy timeout.

        Nothing has run yet, so waiting longer costs only time, while failing leaves the prompt unrun.
        The head marks the conversation busy, so a turn never runs without it.
        """
        assert self.conversations is not None
        for _ in range(_RUNNING_SAVE_ATTEMPTS - 1):
            try:
                return await self._committed(self.conversations.save(summary=summary, messages=messages))
            except sqlite3.OperationalError as exc:
                if not is_lock_error(exc):
                    raise
                # Below `WARNING`, so `logging` does not print it over the live display.
                logging.getLogger(__name__).info('Could not save the running turn yet; trying again: %s', exc)
        return await self._committed(self.conversations.save(summary=summary, messages=messages))

    async def prompt(
        self,
        text: str | None,
        *,
        images: Sequence[BinaryContent] = (),
        extra_prompts: Sequence[tuple[str, Sequence[BinaryContent]]] = (),
        model: str | None = None,
        model_settings: AgentModelSettings[DepsT] | None = None,
    ) -> AgentRunResult[OutputT]:
        """Execute the complete native agent loop, including tool calls.

        `model` runs this one turn on another model, chain, pool or group, with a `SelectionFallback`
        through its members, sending that model's own saved settings and family defaults (when the
        shell wired `saved_model_settings`/`saved_model_defaults`) instead of the session model's
        (`_run_settings`, `_per_run_capabilities`); `model_settings` rides over those. A turn on the
        session model sends the session's `model_settings`.
        """
        if self._running:
            raise RuntimeError('A conversation can only run one prompt at a time')
        previous = self._messages
        try:
            result = await self._prompt(
                text,
                images=images,
                extra_prompts=extra_prompts,
                model=model,
                model_settings=model_settings,
            )
        except BaseException:
            with move_on_after(5, shield=True):
                await self._replaced_since(previous)
            raise
        await self._replaced_since(previous)
        return result

    async def _replaced_since(self, previous: Sequence[ModelMessage]) -> None:
        """Report a turn whose compaction replaced messages it started with."""
        if self._messages[: len(previous)] != previous:
            await self._replaced()

    async def _prompt(
        self,
        text: str | None,
        *,
        images: Sequence[BinaryContent],
        extra_prompts: Sequence[tuple[str, Sequence[BinaryContent]]],
        model: str | None,
        model_settings: AgentModelSettings[DepsT] | None,
    ) -> AgentRunResult[OutputT]:
        # Set synchronously, as `prompt` awaits this at once: an await here would open a window where a second
        # prompt, `clear()` or `fork()` also sees no turn running and starts beside this one.
        primary_parts = (UserPromptPart(_prompt_content(text, images)),) if text is not None or images else ()
        extra_parts = tuple(
            UserPromptPart(_prompt_content(extra_text, extra_images)) for extra_text, extra_images in extra_prompts
        )
        typed_parts = (*primary_parts, *extra_parts)
        # Steering an earlier turn never read goes first, as new input: the saved history stays as it was saved.
        carried = self._take_held_steering(typed_parts, pending=self.pending_deferred)
        prompt_parts = (*_steering_parts(carried), *typed_parts)
        content: str | Sequence[UserContent] | None = _combined_prompt(prompt_parts) if prompt_parts else None
        effective_text = text if text is not None else (extra_prompts[0][0] if extra_prompts else None)
        self.typed_prompt = content
        self._running = self._in_turn = True
        cancelled = False
        run_id = str(uuid4())
        submitted = [ModelRequest(parts=list(prompt_parts))] if prompt_parts else []
        try:
            if model is not None:
                _refuse_override_if_group(self.plugins, stock=isinstance(self._base_agent, StockAgent))
            pending = self._checkpoint.take()
            deferred_results = (
                unanswered_deferred_results(pending) if pending is not None and content is not None else None
            )
            self._accepting_steering = True
            self.unknown_outcome_calls = ()
            with session_context(self.summary.id), self._folder_authority():
                return await self._execute_prompt_turn(
                    effective_text,
                    run_id=run_id,
                    previous=self._messages,
                    submitted=submitted,
                    content=content,
                    prompt_parts=prompt_parts,
                    model=model,
                    override_active=model is not None,
                    model_settings=model_settings,
                    pending=pending,
                    deferred_results=deferred_results,
                )
        except get_cancelled_exc_class():
            cancelled = True
            raise
        finally:
            # The teardown owner: `_running` clears only here, together with the models settle, so a
            # second prompt cannot enter its models while this turn's stack is still closing.
            self._hold_unsaved_steering(carried, run_id=run_id, submitted=submitted)
            self._accepting_steering = self._steering_closed = False
            self._checkpoint.end_turn()
            self._run_context = self._last_context = None
            self._pending_steering.clear()
            self._steering_requests.clear()
            self._delivered_steering = 0
            self.peer_input.drop_read(self._messages)
            self._running = False
            self.typed_prompt = None
            if cancelled and self.on_cancel_stage is not None:
                self.on_cancel_stage('closing model')
            await self._end_turn_models()
            # Saving and snapshotting the turn serialized the whole history, and glibc keeps what that freed.
            release_freed_memory_soon()

    async def _execute_prompt_turn(
        self,
        text: str | None,
        *,
        run_id: str,
        previous: Sequence[ModelMessage],
        submitted: list[ModelRequest],
        content: str | Sequence[UserContent] | None,
        prompt_parts: tuple[UserPromptPart, ...],
        model: str | None,
        override_active: bool,
        model_settings: AgentModelSettings[DepsT] | None,
        pending: DeferredToolRequests | None,
        deferred_results: DeferredToolResults | None,
    ) -> AgentRunResult[OutputT]:
        """Save and run one submitted turn; `prompt` owns turn setup and the teardown `finally`."""
        try:
            await self._begin_turn(
                run_id=run_id,
                text=text,
                content=content,
                previous=previous,
                submitted=submitted,
                pending=pending,
                deferred_results=deferred_results,
            )
        except get_cancelled_exc_class() as cancelled:
            self._checkpoint.requests = pending
            await self._save_cancelled_turn(cancelled, [*previous, *submitted], run_id=run_id)
            raise
        except Exception:
            # Ownership stays with the caller until `_begin_turn` succeeds: a strict-delete lock
            # error (or a locked running-turn save) must keep the pause in memory, so a follow-up
            # prompt still fails it closed instead of running on top of unprocessed tool calls.
            self._checkpoint.requests = pending
            raise
        turn_model: str | None = model or self.model
        with (
            capture_run_messages() as messages,
            self.delegations.bind() if self.delegations is not None else nullcontext(),
        ):
            try:
                # The first save titles a new conversation. Inside the handlers below, so a
                # failed or cancelled observer still finalizes the `running` head saved above.
                await self._publish()
                run_model, active_models, capabilities, workspace = await self._bind_prompt(
                    text, previous, model=model, override_active=override_active
                )
                turn_model = run_model or self.model
                if len(prompt_parts) > 1 and not _would_flatten_group(capabilities):
                    capabilities.insert(0, _SplitBatchedPrompt[DepsT](list(prompt_parts)))
                if content is not None and self._monty_notes:
                    # Monty holds what the user's cells did; tell the model before this prompt.
                    capabilities.append(MontyCellNotes(self._take_monty_notes))
                self._checkpoint.tracking = True
                result = await self._run_prompt_turn(
                    content,
                    previous=previous,
                    run_model=run_model,
                    active_models=active_models,
                    model=model,
                    override_active=override_active,
                    model_settings=model_settings,
                    run_id=run_id,
                    capabilities=capabilities,
                    workspace=workspace,
                    deferred_results=deferred_results,
                )
                self._close_steering()
                self._messages = result.all_messages()
                self._completed_run = run_id
                if self.model_cooldowns is not None:
                    self.model_cooldowns.clear_after(result.response, run_model or self.model)
                await self._save_completed_turn()
                await self._checkpoint.clear()
                return result
            except get_cancelled_exc_class() as cancelled:
                captured = _cancelled_messages(messages, previous=previous, submitted=submitted, run_id=run_id)
                await self._save_cancelled_turn(cancelled, captured, run_id=run_id)
                raise
            except SkipModelRequest as skip:
                refused = self._with_skip_response(skip, messages, run_id=run_id)
                await self._save_failed_turn(skip, refused, run_id=run_id, model_name=turn_model)
                raise
            except Exception as exc:
                await self._save_failed_turn(exc, messages, run_id=run_id, model_name=turn_model)
                raise

    def _with_skip_response(
        self, skip: SkipModelRequest, messages: list[ModelMessage], *, run_id: str
    ) -> list[ModelMessage]:
        """`messages` ending with the response of a skip that the run raised instead of ending its request with it.

        A parallel `InputGuardrail` can block the prompt only once a fast model's response has streamed in full.
        Core then raises the guard's refusal, since the run's stream handler may have acted on that response, and
        doesn't keep the response. The turn still fails, but its history ends with the refusal, as it does when
        the block comes first, rather than with the prompt left unanswered for the next request to answer.

        Core stamps a kept response with its model and workspace, but not one it raises. The refusal names the
        workspace the history's latest response did, so the next turn continues where the history left off, in a
        sandbox it worked in for example, as it did when the history still ended on the prompt.

        Only a history that ends on the request holding the prompt, with no answer from this run's model yet, gets
        the refusal. A skip raised anywhere else, such as by a tool that runs a sub-agent with its own guard, or by an
        approved call a resumed turn runs before its first request, isn't a response to the prompt, so `messages`
        are kept as they are and the turn fails as with any other error.
        """
        last = messages[-1] if messages else None
        if (
            not isinstance(last, ModelRequest)
            or not any(isinstance(part, UserPromptPart) for part in last.parts)
            or any(isinstance(message, ModelResponse) and message.run_id == run_id for message in messages)
        ):
            return messages
        context = self._last_context
        refusal = replace(
            skip.response,
            run_id=run_id,
            conversation_id=self.summary.id,
            model_id=skip.response.model_id or (requested_model(context) if context is not None else None),
            workspace_ref=skip.response.workspace_ref or latest_workspace_ref(messages),
        )
        return [*messages, refusal]

    async def save_cancelled_prompts(self, prompts: Sequence[tuple[str, Sequence[BinaryContent]]]) -> None:
        """Record prompts popped for a turn cancelled before `prompt()` ran its own save, with the interrupt note."""
        parts: list[ModelRequestPart] = [UserPromptPart(_prompt_content(text, images)) for text, images in prompts]
        request = ModelRequest(parts=parts, state='interrupted')
        self._messages = with_interrupt_note([*self._messages, request], self.interrupt_note)
        try:
            with move_on_after(5, shield=True):
                await self._save_turn(outcome='cancelled')
        except Exception as exc:  # noqa: BLE001 -- a failed save keeps the prompts in memory; the next save writes them.
            logging.getLogger(__name__).error('Could not save cancelled turn: %s', exc)

    async def _save_cancelled_turn(
        self, cancelled: BaseException, messages: list[ModelMessage], *, run_id: str
    ) -> None:
        """Save a cancelled turn as `cancelled`, noting on `cancelled` a save failure instead of raising it."""
        self._close_steering()
        self._messages = messages
        self._mark_interrupted()
        if self.on_cancel_stage is not None:
            self.on_cancel_stage('saving turn')
        try:
            with move_on_after(5, shield=True):
                self._messages, self.unknown_outcome_calls = await self._close_stopped_calls(
                    self._messages,
                    run_id=run_id,
                    response_ran=False,
                    not_run=await self._checkpoint.calls_not_run(run_id),
                )
                # In the history, so every later commit, run and restart carries it. Every cancel comes from the
                # user or a supervisor today (Esc, Ctrl+C, `host.interrupt`, closing Pax): a new source that
                # isn't, such as a timeout, should skip the note.
                self._messages = with_interrupt_note(self._messages, self.interrupt_note)
                await self._save_turn(outcome='cancelled')
        except Exception as exc:  # noqa: BLE001 -- persistence failure must not swallow cancellation.
            cancelled.add_note(f'Could not save cancelled turn: {exc}')
            logging.getLogger(__name__).error('Could not save cancelled turn: %s', exc)

    async def _save_failed_turn(
        self, exc: Exception, messages: list[ModelMessage], *, run_id: str, model_name: str | None
    ) -> None:
        """Report a failed turn's setup errors, keep what it produced, and save it as `failed` in a stored session."""
        self._close_steering()
        self._report_setup_errors(exc)
        if self.model_cooldowns is not None:
            self.model_cooldowns.record_error(model_name, exc)
        # Read first: `clear` deletes the row that vouches for them.
        not_run = await self._checkpoint.calls_not_run(run_id)
        await self._checkpoint.clear()
        # A stored session keeps every failed turn. Without a store, keep one only once the model answered
        # (any tool it ran follows an answer), so a request that fails outright (a 400, an auth error) is
        # not resent with the next prompt.
        if self.conversations is not None or any(
            isinstance(message, ModelResponse) and message.parts and message.run_id == run_id for message in messages
        ):
            self._messages = messages or self._messages
            self._mark_interrupted()
            # A call the turn left running may have had its effect: it gets a result saying so, never a second run.
            self._messages, self.unknown_outcome_calls = await self._close_stopped_calls(
                self._messages, run_id=run_id, response_ran=False, not_run=not_run
            )
            # A kept refusal (`_with_skip_response`) already ends the history with why the turn stopped.
            if not (isinstance(exc, SkipModelRequest) and isinstance(self._messages[-1], ModelResponse)):
                self._messages = _append_turn_failure(self._messages, exc, model_name=model_name, run_id=run_id)
        if self.conversations is not None:
            await self._save_turn(outcome='failed')

    def _reselect_for_override(self, active_models: Sequence[str]) -> object | None:
        """The bound fallback's reselect token when an override run names part of its selection.

        Decided from the override's expanded members, not the raw override word: `$chain:other` expands
        to members that may share the session selection even though the word itself never appears in it.
        The bound fallback then stays off for the parent run (see `_SUPPRESSED_FALLBACK`), so a chain
        override whose members all fail never falls back onto a session model the prompt never named.
        Delegated tasks keep it: they run under a child id, where the suppression does not apply.
        """
        return self._bound_fallback.suppression_token(active_models) if self._bound_fallback is not None else None

    async def _run_prompt_turn(
        self,
        content: str | Sequence[UserContent] | None,
        *,
        previous: Sequence[ModelMessage],
        run_model: str | None,
        active_models: Sequence[str],
        model: str | None,
        override_active: bool,
        model_settings: AgentModelSettings[DepsT] | None,
        run_id: str,
        capabilities: list[AgentCapability[DepsT]],
        workspace: Literal['new'] | None,
        deferred_results: DeferredToolResults | None,
    ) -> AgentRunResult[OutputT]:
        """Run one turn, suppressing the bound session fallback while an override runs."""
        suppressed: frozenset[object] = frozenset()
        if model is not None and (token := self._reselect_for_override(active_models)) is not None:
            suppressed = frozenset({token})
        override_fallback: SelectionFallback[object] | None = next(
            (c.for_delegate() for c in capabilities if isinstance(c, SelectionFallback)), None
        )
        delegate_fallback = (
            override_fallback
            if override_fallback is not None
            else self._bound_fallback.for_delegate()
            if self._bound_fallback is not None
            else None
        )
        with _suppressed_fallback(suppressed), _active_fallback(delegate_fallback):
            return await self.agent.run(
                content,
                deps=self.deps,
                model=run_model,
                model_settings=self._run_settings(
                    active_models, model_settings=model_settings, override_active=override_active, turn_model=model
                ),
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
        """Persist the running turn head, strictly deleting any restored checkpoint before the run."""
        if pending is None or content is not None:
            await self._checkpoint.clear()
        # A prompt submitted over a restored pause is kept in the running head: if run setup fails before
        # core incorporates it, the failure handler still has it (and a crash keeps it) instead of dropping it.
        await self._save_running_turn(run_id=run_id, text=text, previous=previous, submitted=submitted)
        # A restored pause carries its results straight into the run (no results event on this
        # path), so strictly delete its checkpoint here, before any restored call executes; a lock
        # error stops the run. An early cancel before execution then finds no row to settle: the
        # pause is gone, so restart still falls back interrupted and never re-asks it.
        # `_restore_messages` flags cancelled rows for cleanup without restoring them, so only a
        # live restored pause (`pending is not None`) reaches this delete.
        if pending is not None and content is None:
            await self._checkpoint.delete_strict()

    def _close_steering(self) -> None:
        """Stop taking steering: the run has ended, so input for it waits for the next prompt."""
        self._accepting_steering = False
        self._steering_closed = True

    def _take_held_steering(
        self, typed_parts: Sequence[UserPromptPart], *, pending: DeferredToolRequests | None
    ) -> list[ModelRequest]:
        """The held steering this turn's prompt sends first, so it is no longer held.

        A turn without a typed prompt sends none, and neither does one resuming a pause for deferred tools, whose
        first request carries the calls' results.
        """
        if not typed_parts or pending is not None:
            return []
        held, self._held_steering = self._held_steering, []
        self.unread_steering = []
        return held

    def _hold_unsaved_steering(
        self, carried: Sequence[ModelRequest], *, run_id: str, submitted: Sequence[ModelRequest]
    ) -> None:
        """Hold for the next prompt each steering request the turn carried or accepted that its saved history lacks.

        Carried steering opens the turn's prompt, so the history holds it when it holds a message of the run, or the
        prompt saved before the run began. Delivered steering is consumed once the turn completed, even if a capability
        such as compaction rebuilt its parts. Other accepted steering is held unless the saved history holds every part
        of it: the parts its delivery put in the run's history, or its own when no delivery was seen, as when a cancel
        lands between delivery and its event. So a run cancelled after taking it off its queue, or a turn not kept,
        doesn't lose it, and steering the saved history holds isn't sent twice.
        """
        saved = {id(part) for message in self._messages for part in message.parts}
        sent = [part for request in submitted for part in request.parts]
        kept = any(message.run_id == run_id for message in self._messages) or any(id(part) in saved for part in sent)
        delivered = self._delivered_steering_parts
        completed = self._completed_run == run_id
        self._held_steering.extend([] if kept else carried)
        self._held_steering.extend(
            request
            for request in self._accepted_steering
            if not (completed and id(request) in delivered)
            and not all(id(part) in saved for part in delivered.get(id(request), request.parts))
        )
        self._accepted_steering.clear()
        delivered.clear()
        self.unread_steering = _steering_texts(self._held_steering)

    def _drop_held_steering(self) -> None:
        """Drop the steering held for the next prompt, as its conversation is gone, telling `on_unread_steering`."""
        if self.unread_steering and self.on_unread_steering is not None:
            self.on_unread_steering(self.unread_steering)
        self._held_steering = []
        self.unread_steering = []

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
            name = requested_model(ctx)
            if saved := await to_thread.run_sync(self.saved_context_window, name, abandon_on_cancel=True):
                return saved
        return ctx.model.context_window

    async def _stream(self, ctx: RunContext[DepsT], events: AsyncIterable[AgentStreamEvent]) -> None:
        self._accepting_steering = True
        self._run_context = self._last_context = ctx
        for request in self._pending_steering:
            enqueue_id = ctx.enqueue(request, priority='asap')
            assert enqueue_id is not None
            self._steering_requests[enqueue_id] = request
        self._pending_steering.clear()
        try:
            await self._stream_events(ctx, events)
        finally:
            self._run_context = None

    async def _stream_events(self, ctx: RunContext[DepsT], events: AsyncIterable[AgentStreamEvent]) -> None:
        """Stream `events` to the observers without taking steering, as for a Monty cell."""
        if self.on_context_window is not None and (window := await self._context_window(ctx)):
            self.on_context_window(window)
        # Preserve a supplied agent's handler instead of replacing its observers.
        handler = self.agent.event_stream_handler
        if handler is not None:
            await handler(ctx, self._observed(ctx, events))
        else:
            async for _ in self._observed(ctx, events):
                pass

    def _record_write_diff(self, event: AgentStreamEvent) -> None:
        if self.write_diffs is not None:
            self.write_diffs.record(event)

    async def _observed(
        self, ctx: RunContext[DepsT], events: AsyncIterable[AgentStreamEvent]
    ) -> AsyncIterable[AgentStreamEvent]:
        """`events` as they pass, reported to the observers the shell set.

        `on_usage` and `on_context_usage` hear of each new response, `on_stream_event` of each event.
        """
        reported: ModelResponse | None = None
        async for event in events:
            if isinstance(event, EnqueuedMessagesEvent) and event.enqueue_id in self._steering_requests:
                request = self._steering_requests.pop(event.enqueue_id)
                self._delivered_steering_parts[id(request)] = event.parts or tuple(
                    part for message in event.messages if isinstance(message, ModelRequest) for part in message.parts
                )
                self._delivered_steering += 1
                self._steering_delivered_at = monotonic()
            reported = self._report_new_response(ctx.messages, reported)
            await self._checkpoint.observe(ctx.run_id, ctx.messages, event)
            self._record_write_diff(event)
            if self.on_stream_event is not None:
                await self.on_stream_event(event)
            yield event
        self._run_context = None

    def _report_new_response(
        self, messages: list[ModelMessage], reported: ModelResponse | None
    ) -> ModelResponse | None:
        """Tell `on_usage` and `on_context_usage` of a newly-seen latest response, returning the newest seen."""
        latest = next((m for m in reversed(messages) if isinstance(m, ModelResponse)), None)
        if latest is None or latest is reported:
            return reported
        if self.on_usage is not None:
            self.on_usage(messages)
        if self.on_context_usage is not None:
            _report_context_usage(messages, self.on_context_usage)
        return latest
