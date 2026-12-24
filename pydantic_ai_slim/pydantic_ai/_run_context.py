from __future__ import annotations as _annotations

import asyncio
import dataclasses
import sys
import warnings
from collections import Counter
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Generator,
    Mapping,
    Sequence,
)
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    asynccontextmanager,
    contextmanager,
    nullcontext,
)
from contextvars import ContextVar, Token
from copy import copy
from dataclasses import field, replace
from datetime import datetime
from functools import wraps
from typing import TYPE_CHECKING, Any, Generic, ParamSpec, Protocol, TypeAlias, overload

import anyio
from opentelemetry.trace import NoOpTracer, Tracer
from typing_extensions import TypeVar, deprecated

from pydantic_ai._instrumentation import DEFAULT_INSTRUMENTATION_VERSION

from . import _utils, messages as _messages
from ._appended_messages import AppendedMessages
from ._cancel import current_run_clock
from ._capability_code import UnownedCapabilityId, capability_code, operator_scope, running_capability
from ._capability_state import CapabilityStateValues
from ._compaction_requests import CompactionRequests, RequestedCompaction
from ._context_size import context_tokens
from ._deferred_capabilities import CodeUnloadedCache
from ._enqueue import (
    EnqueueContent,
    EnqueueGuard,
    PendingMessage,
    PendingMessagePriority,
    PendingMessageQueue,
    QueueChangeMethod,
    delivers_unit_events_live,
    hand_built_capability_speech,
    record_hook_enqueue,
    recorded_unit_side_effects,
    remove_pending,
    set_pending_priority,
    stamp_capability_parts,
)
from ._run_durability import RunDurability
from ._telemetry import RunInstrumentation, SpanReference
from ._warnings import PydanticAIDeprecationWarning
from .exceptions import UserError
from .messages import PendingMessagePlacement

_DurableOperationDispatch = Callable[
    ['RunContext[Any]', tuple[Any, ...], dict[str, Any]],
    Awaitable[Any],
]
"""Dispatches one durable capability operation on behalf of the calling `RunContext`."""

if TYPE_CHECKING:
    from ._cancel import RunCancellation
    from .agent import Agent
    from .capabilities.abstract import AbstractCapability, _CapabilityHook  # pyright: ignore[reportPrivateUsage]
    from .durable_exec._base import BaseDurabilityCapability
    from .durable_exec._toolset import RunHeldToolset
    from .in_flight import InFlightRegistry
    from .models import AbstractModel, ModelRequestParameters
    from .realtime import RealtimeModelSettings, RealtimeSession
    from .settings import ModelSettings
    from .tool_manager import ToolManager
    from .tools import ToolDefinition
    from .usage import RunUsage, UsageLimits
    from .workspaces import Workspace, WorkspaceRef

AgentDepsT = TypeVar('AgentDepsT', default=object, contravariant=True)
"""Type variable for agent dependencies."""

RunContextAgentDepsT = TypeVar('RunContextAgentDepsT', default=object, covariant=True)
"""Type variable for the agent dependencies in `RunContext`."""

CustomEventT = TypeVar('CustomEventT', bound=_messages.CustomEvent)
CapabilityEventT = TypeVar('CapabilityEventT', bound=_messages.CapabilityEvent)
_EnteredT = TypeVar('_EnteredT')
_HandlerP = ParamSpec('_HandlerP')
_HandlerT = TypeVar('_HandlerT')


class OutputSubmitter(Protocol):
    """Backs [`RunContext.submit_output`][pydantic_ai.tools.RunContext.submit_output] for one agent run."""

    @property
    def tools(self) -> dict[str, ToolDefinition]: ...

    async def submit(self, ctx: RunContext[Any], tool_name: str, args: dict[str, Any]) -> None: ...

    def record_prepared_tool_defs(self, tool_defs: list[ToolDefinition]) -> None:
        """Record the output tools as this step's `prepare_output_tools` hooks left them."""
        ...

    def discard_submission(self, tool_call_id: str) -> None:
        """Drop the output the tool call submitted, since a hook skipped its execution."""
        ...


class EventStreamBuffer(list[_messages.AgentStreamEvent]):
    """The run's event buffer, notifying waiting stream mergers as soon as an event lands.

    Extends `list` so graph-state persistence serializes it transparently; a buffer revived as a
    plain list degrades to draining at stream position instead of waking a blocked stream merger.
    """

    __slots__ = ('waiters',)

    def __init__(self, iterable: Sequence[_messages.AgentStreamEvent] = ()):
        super().__init__(iterable)
        self.waiters: list[asyncio.Event] = []  # noqa: TID251  (not converted to anyio yet)

    def append(self, event: _messages.AgentStreamEvent) -> None:
        super().append(event)
        for waiter in self.waiters:
            waiter.set()


def dispatched_immediately(event: _messages.AgentStreamEvent) -> bool:
    """Whether listeners receive `event` when it's emitted, before its emitter goes on, rather than at its stream position."""
    return (
        isinstance(event, _messages.CapabilityEvent | _messages.CompactionStartEvent)
        and event.event_dispatch == 'immediate'
    )


class RealtimeEventBuffer(list[_messages.AgentStreamEvent]):
    """A realtime run's `RunContext.emit` buffer, which hands emitted events to the live session's stream.

    Created with the run's context, so events emitted before the session connects (from `before_run`, say)
    are held until the session binds the buffer and then lead its stream, as they lead a graph run's. While
    bound, each event goes straight onto the session's event queue, in emission order relative to the
    session's own events, as a graph run streams them the moment they're emitted. Events emitted once the
    session has closed (from `after_run`, say) stay here undelivered, as a graph run's do once its stream
    has ended.
    """

    __slots__ = ('_sink',)

    def __init__(self) -> None:
        super().__init__()
        self._sink: Callable[[_messages.AgentStreamEvent], None] | None = None

    def bind(self, sink: Callable[[_messages.AgentStreamEvent], None]) -> None:
        self._sink = sink
        held = self[:]
        self.clear()
        for event in held:
            sink(event)

    def unbind(self) -> None:
        self._sink = None

    def append(self, event: _messages.AgentStreamEvent) -> None:
        if self._sink is None:
            super().append(event)
        else:
            self._sink(event)


async def dispatch_event_immediate(ctx: RunContext[Any], event: _messages.AgentStreamEvent) -> None:
    """Dispatch an immediately dispatched event and mark it for stream deduplication."""
    if not dispatched_immediately(event):
        return
    await dispatch_event_ahead(ctx, event)


async def dispatch_event_ahead(ctx: RunContext[Any], event: _messages.AgentStreamEvent) -> None:
    """Dispatch a buffered event to its listeners before the stream reaches it, and mark it for stream deduplication."""
    # Mark before awaiting listeners: awaiting yields the event loop, and a concurrent stream
    # consumer (e.g. the `run_stream_events` reader task) could drain the buffered event in that
    # window and dispatch it a second time if it weren't already marked. Each marker carries a
    # settlement signal the stream consumer awaits before yielding the event, so consumers never
    # observe a decision event whose listeners are still mutating it. A list per id keeps repeated
    # emissions of one object (a capability re-emitting on behalf of another) exactly-once each.
    settled = anyio.Event()
    ctx._pending_immediate_dispatches.setdefault(id(event), []).append(settled)  # pyright: ignore[reportPrivateUsage]
    try:
        capability = ctx.root_capability
        if capability is not None and capability.listens_to(event):
            await capability.on_event(ctx, event=event)
    finally:
        # Settle even when a listener raises (the exception propagates to the emitter): the
        # buffered event must not wedge the stream of a run that is already failing.
        settled.set()


async def dispatch_event_stream(
    ctx: RunContext[Any], stream: AsyncIterable[_messages.AgentStreamEvent]
) -> AsyncIterator[_messages.AgentStreamEvent]:
    """Dispatch events at their stream positions and deduplicate immediately dispatched events."""
    capability = ctx.root_capability
    try:
        async for event in stream:
            event_id = id(event)
            if pending := ctx._pending_immediate_dispatches.get(event_id):  # pyright: ignore[reportPrivateUsage]
                settled = pending.pop(0)
                if not pending:
                    del ctx._pending_immediate_dispatches[event_id]  # pyright: ignore[reportPrivateUsage]
                await settled.wait()
            elif capability is not None and capability.listens_to(event):
                await capability.on_event(ctx, event=event)
            yield ctx._event_stream_replacements.pop(event_id, event)  # pyright: ignore[reportPrivateUsage]
    finally:
        await _utils.aclose_if_supported(stream)


def no_workspace() -> Workspace:
    # Imported lazily to keep the run-context module independent of the workspace facade during
    # package initialization. This factory runs only when a `RunContext` is constructed.
    from .workspaces import Workspace
    from .workspaces.unavailable import NO_WORKSPACE

    return Workspace(NO_WORKSPACE)


def recorded_workspace_ref(workspace: Workspace, carried: WorkspaceRef | None) -> WorkspaceRef | None:
    """The `workspace_ref` a run records on its responses.

    A run without an attached workspace (none selected, or an `UnavailableWorkspace`) records `carried`, the
    conversation's ref, so a turn that couldn't touch the workspace doesn't lose it for the next one.
    """
    return workspace.ref if workspace.attached else carried


@dataclasses.dataclass(frozen=True)
class AnchoredEvidence:
    """Reveal and load evidence the provider that served a response could still see.

    `RunContext.discovered_tool_names` and `loaded_capability_ids` are cut at any `CompactionPart`,
    because the consumer that matters for them is the *next* request, whose provider isn't knowable
    when history is parsed. A call the model already made is a different question with a different
    answer: the response records which provider served it, so a boundary that provider would have
    skipped on the wire — another provider's, or one whose payload it doesn't render — hid nothing
    from it. This holds what those parts of history still evidence.

    Additive, never a replacement: the sets it widens are shared mutable run state that tool
    execution writes in-step reveals into, so the widened view has to be a separate object.
    """

    discovered_tool_names: frozenset[str] = frozenset()
    """Deferred tools revealed inside the anchored window but not in `discovered_tool_names`."""

    loaded_capability_ids: frozenset[str] = frozenset()
    """Capabilities loaded inside the anchored window but not in `loaded_capability_ids`."""


ToolNamePath: TypeAlias = tuple[str | Mapping[str, str], ...]
"""The name-changing wrappers a tool listing passes through: a prefix, or a map from inner to exposed names."""


def context_window_fraction(messages: Sequence[_messages.ModelMessage], context_window: int | None) -> float | None:
    """The latest response's context size over `context_window`, or `None` when it can't be calculated.

    The context size is the response's `context_tokens`.
    Shared by [`RunContext.context_window_used`][pydantic_ai.tools.RunContext.context_window_used] and
    [`RealtimeSession.context_window_used`][pydantic_ai.realtime.RealtimeSession.context_window_used].
    """
    if context_window is None or context_window <= 0:
        return None
    for message in reversed(messages):
        if isinstance(message, _messages.ModelResponse):
            tokens = context_tokens(message)
            return tokens / context_window if tokens else None
    return None


@dataclasses.dataclass
class _PermissionLayers:
    """Private implementation detail -- not part of the public API.

    The managed permission layers one tool call carries into the durable units it starts, as JSON-able data set by
    the harness `Permissions` and `SubAgents` capabilities. A dedicated type rather than a general bag, so no other
    capability's value can pass for a permission layer.
    """

    layers: list[dict[str, Any]] | None = None


@dataclasses.dataclass(repr=False, kw_only=True)
class RunContext(Generic[RunContextAgentDepsT]):
    """Information about the current call."""

    deps: RunContextAgentDepsT
    """Dependencies for the agent."""
    model: AbstractModel
    """The active model, which is a `RealtimeModel` during a realtime session."""
    usage: RunUsage
    """LLM usage associated with the run."""
    _model_id: str | None = field(default=None, repr=False)
    """The model selection token used to resolve `model`, for internal durable transport."""
    usage_limits: UsageLimits | None = None
    """The [`UsageLimits`][pydantic_ai.usage.UsageLimits] enforced for this run.

    During a run this is always set: if no limits were passed, the run enforces the default
    [`UsageLimits()`][pydantic_ai.usage.UsageLimits] (e.g. `request_limit=50`). It is only `None` on a
    bare/synthetic `RunContext` that isn't backed by a run.

    This reflects the limits the run is already enforcing, so tools and capabilities can disclose or
    adapt to the run's budget (e.g. a budget-disclosure capability) without having to be configured
    with a duplicate copy. Combine it with [`usage`][pydantic_ai.tools.RunContext.usage] to compute
    how much budget remains. Treat it as read-only: it is the live object the run enforces against, so
    mutating a field here *would* change what the run enforces on subsequent requests.
    """
    deadline: datetime | None = None
    """The time (timezone-aware, in UTC) by which this run must finish, or `None` if it has no deadline.

    Set from `timeout=` on the agent run methods, such as [`Agent.run()`][pydantic_ai.agent.AbstractAgent.run].
    A run started from inside another run, like an agent delegated to from a tool, inherits that run's
    deadline, and its own `timeout=` can only make it earlier. When the deadline passes, the run is
    cancelled and raises [`RunTimedOut`][pydantic_ai.exceptions.RunTimedOut]. Use
    [`remaining_time()`][pydantic_ai.tools.RunContext.remaining_time] to budget work against it.
    """
    agent: Agent[RunContextAgentDepsT, Any] | None = field(default=None, repr=False)
    """The agent running this context, or `None` if not set."""

    prompt: str | Sequence[_messages.UserContent] | None = None
    """The original user prompt passed to the run."""
    messages: list[_messages.ModelMessage] = field(default_factory=list[_messages.ModelMessage])
    """Persistent messages exchanged in the conversation so far.

    Mutating this list rewrites the run's message history. Model request hooks that only need to
    change the current request should instead assign a new sequence to
    [`ModelRequestContext.messages`][pydantic_ai.models.ModelRequestContext.messages].
    """
    validation_context: Any = None
    """Pydantic [validation context](https://docs.pydantic.dev/latest/concepts/validators/#validation-context) for tool args and run outputs."""
    tracer: Tracer = field(default_factory=NoOpTracer)
    """The tracer to use for tracing the run."""
    trace_include_content: bool = False
    """Whether to include the content of the messages in the trace."""
    instrumentation_version: int = DEFAULT_INSTRUMENTATION_VERSION
    """Instrumentation settings version, if instrumentation is enabled."""
    retries: dict[str, int] = field(default_factory=dict[str, int])
    """Number of retries for each tool so far, keyed by the name the model calls the tool by."""
    tool_call_id: str | None = None
    """The ID of the tool call."""
    tool_name: str | None = None
    """Name of the tool being called."""
    retry: int = 0
    """Number of retries so far.

    For tool calls, this is the number of retries of the specific tool.
    For output validation, this is the number of output validation retries.
    """
    max_retries: int = 0
    """The maximum number of retries allowed.

    For tool calls, this is the maximum retries for the specific tool.
    For output validation, this is the maximum output validation retries.
    """
    run_step: int = 0
    """The current step in the run."""
    tool_call_approved: bool = False
    """Whether a tool call that required approval has now been approved."""
    tool_call_metadata: Any = None
    """Metadata from `DeferredToolResults.metadata[tool_call_id]`, available when `tool_call_approved=True`."""
    partial_output: bool = False
    """Whether the output passed to an output validator is partial."""
    run_id: str | None = None
    """Unique identifier for the agent run.

    The `run_id` argument to `Agent.run` (etc.), or a fresh UUID7. Inside a durable workflow or flow,
    the default is derived from the workflow or flow run instead, so it stays the same when the engine
    re-executes the run.
    """
    conversation_id: str | None = None
    """Unique identifier for the conversation this run belongs to.

    A conversation spans potentially multiple agent runs that share message history.
    Resolved at the start of `Agent.run` (etc.) from the explicit `conversation_id`
    argument, the most recent `conversation_id` on `message_history`, or a fresh UUID7
    (inside a durable workflow or flow, a UUID derived from `run_id`).
    """
    metadata: dict[str, Any] | None = None
    """Metadata associated with this agent run, if configured."""
    model_settings: ModelSettings | RealtimeModelSettings | None = None
    """The resolved model settings for the current run step.

    Populated before each model request, after all model settings layers
    (model defaults, agent-level, capability, and run-level) have been merged.
    Available throughout the model-request lifecycle. A `wrap_model_request` hook's `ctx` keeps the
    initially resolved value, also after its handler returns; read `request_context.model_settings`
    there for the settings the last attempt passed to the model. Currently `None` in tool hooks,
    output validators, and during agent construction.

    During a realtime session this holds the merged
    [`RealtimeModelSettings`][pydantic_ai.realtime.RealtimeModelSettings] the session was opened
    with, for the whole session (realtime settings are fixed at connect time).
    """
    model_request_parameters: ModelRequestParameters | None = field(default=None, repr=False)
    """The parameters of the model request in progress, read-only. Set only while
    [`process_history`][pydantic_ai.capabilities.AbstractCapability.process_history] runs for a request step, and
    `None` elsewhere, including when a realtime session processes the history it was seeded with.

    With [`model`][pydantic_ai.tools.RunContext.model] and
    [`model_settings`][pydantic_ai.tools.RunContext.model_settings] it describes the request the history is
    processed for, before any [`before_model_request`][pydantic_ai.capabilities.AbstractCapability.before_model_request]
    hook has changed it. Treat it as read-only: it's the object the request is built from, so a change made here
    would change the request.

    In a `process_history` that is itself a [`durable_operation`][pydantic_ai.capabilities.durable_operation], an
    engine that serializes the run context into the durable unit, such as Temporal, doesn't carry it, so reading it
    there raises a [`UserError`][pydantic_ai.exceptions.UserError].
    """
    workspace: Workspace = field(default_factory=no_workspace)
    """The run's [`Workspace`](../workspace.md): the one passed as `workspace=`, else the first a capability supplies.

    Without one, a placeholder whose operations explain how to attach one.
    """
    pending_messages: list[PendingMessage] | None = field(default=None, repr=False)
    """Queue read and mutated by the internal `PendingMessageDrainCapability`.

    Set to the run's live queue during an agent run; `None` in synthetic contexts that aren't
    backed by a running agent (e.g. the `RunContext` built by `Agent.system_prompt_parts`), where
    [`enqueue`][pydantic_ai.tools.RunContext.enqueue] would have nowhere to drain to and so raises.
    Managed by the framework: read it if useful, but use [`enqueue`][pydantic_ai.tools.RunContext.enqueue]
    to add messages, and [`dequeue`][pydantic_ai.tools.RunContext.dequeue] or
    [`set_enqueue_priority`][pydantic_ai.tools.RunContext.set_enqueue_priority] to change them, rather than mutating it directly.
    """

    _cancellation: RunCancellation | None = field(default=None, repr=False)
    """Private implementation detail — not part of the public API; do not read or write.

    The run's cancellation controller, used by [`cancel`][pydantic_ai.tools.RunContext.cancel].
    Holds a live task reference, so it is runtime-only: `None` in synthetic contexts that aren't
    backed by a running agent, and not available across durable-execution serialization boundaries
    (e.g. inside a Temporal activity).
    """

    _event_stream_buffer: list[_messages.AgentStreamEvent] | None = field(default=None, repr=False)
    """Private implementation detail — not part of the public API; do not read or write.

    The run's shared event buffer (the same list held by `GraphAgentState`). Framework code appends
    events to it via [`_emit_event`][pydantic_ai._run_context.RunContext._emit_event]; the agent graph
    drains it into the agent event stream so consumers (`event_stream_handler`, `agent.run_stream_events`,
    `agent.iter` streaming) observe them. `None` in synthetic contexts not backed by a running agent,
    where [`emit`][pydantic_ai.tools.RunContext.emit] raises.
    """

    _in_flight: InFlightRegistry | None = field(default=None, repr=False)
    """Private implementation detail — not part of the public API; do not read or write.

    The run's registry of in-flight work, exposed as [`in_flight`][pydantic_ai.tools.RunContext.in_flight].
    Holds live tasks, so it is runtime-only: `None` in synthetic contexts that aren't backed by a running
    agent, and not available across durable-execution serialization boundaries.
    """

    _pending_immediate_dispatches: dict[int, list[anyio.Event]] = field(
        default_factory=dict[int, list[anyio.Event]], repr=False
    )
    """Per-event-id settlement signals for buffered events dispatched immediately, shared across the run.

    Keyed by `id(event)` and held only while the event sits in the buffer, so ids can't collide with
    later objects. Kept out of persisted graph state: raw ids are meaningless in a revived process
    (a revived buffer degrades to dispatching at stream position, like a plain-list buffer)."""

    _event_stream_replacements: dict[int, _messages.AgentStreamEvent] = field(
        default_factory=dict[int, _messages.AgentStreamEvent], repr=False
    )
    """Legacy `hooks.on.event` replacements, shared across the run."""

    _compaction_requests: CompactionRequests | None = field(default=None, repr=False)
    """Private implementation detail — not part of the public API; do not read or write.

    The run's pending [`request_compaction`][pydantic_ai.tools.RunContext.request_compaction], the same object
    `GraphAgentState` holds. `None` in synthetic contexts not backed by a running agent; inside a durable unit, a
    guard that makes `request_compaction` raise.
    """

    _durable_operations: dict[tuple[str, str], _DurableOperationDispatch] | None = field(default=None, repr=False)
    """Per-run durable capability operation dispatchers, for internal use only.

    Keyed by `(capability id, operation name)`, shared by reference with every other `RunContext`
    this run and populated in place at run setup, so an operation called from a per-request hook
    dispatches durably like one called from `before_run`.
    """

    _run_capabilities_by_id: dict[str, AbstractCapability[Any]] | None = field(default=None, repr=False)
    """Per-run capability instances used for durable recovery, for internal use only."""

    _capability_resolutions: Mapping[int, tuple[AbstractCapability[Any], AbstractCapability[Any]]] = field(
        default_factory=lambda: {}, repr=False
    )
    """What binding and `for_run` replaced each configured capability with, for the agent run span; internal only."""

    _output_submitter: OutputSubmitter | None = field(default=None, repr=False)
    """Private implementation detail — not part of the public API; do not read or write.

    Backs [`output_tools`][pydantic_ai.tools.RunContext.output_tools] and
    [`submit_output`][pydantic_ai.tools.RunContext.submit_output]. `None` in synthetic contexts that
    aren't backed by a running agent.
    """

    _run_held_toolsets: dict[str, RunHeldToolset[Any]] | None = field(default=None, repr=False)
    """Private implementation detail — not part of the public API; do not read or write.

    Toolsets the run holds entered, keyed by toolset `id`, attached by the durable-execution toolset
    wrappers so their durable units reuse the toolset (and the MCP server session) the run already
    holds instead of entering a fresh one each time. Holds live objects, so it only survives where
    the durable unit runs in the same process as the durable container; engines that serialize the
    run context across the boundary (Temporal) leave it `None` and the units fall back to entering
    their own, which is what they have always done.
    """

    _appended_messages: AppendedMessages = field(default_factory=AppendedMessages, repr=False)
    """Private implementation detail — not part of the public API; do not read or write.

    The record of the messages the run appended to [`messages`][pydantic_ai.tools.RunContext.messages], the same
    object `GraphAgentState` holds, so framework code appending to the history from a hook records them with
    `append_to_history`.
    """

    _mcp_tool_defs_cache: dict[str, dict[str, ToolDefinition]] = field(default_factory=lambda: {}, repr=False)
    """Private implementation detail — not part of the public API; do not read or write.

    Per-run cache of MCP tool definitions, keyed by toolset `id`, read and written only by the
    durable-execution MCP toolset wrappers (Temporal/DBOS) so a toolset's tool definitions are
    fetched at most once per run rather than before every model request. It lives on the run —
    recreated for each agent run and reconstructed identically on durable replay/recovery — not on
    the process-shared toolset instance, so whether a wrapper schedules its `get_tools` activity/step
    depends only on the run's own history and stays replay-deterministic.
    """

    _code_unloaded_cache: CodeUnloadedCache = field(default_factory=CodeUnloadedCache, repr=False, compare=False)
    """Private implementation detail — not part of the public API; do not read or write.

    The capabilities unloaded from code in `messages`, folded once per history for the step this context belongs to
    and the copies made from it; read through `context_code_unloaded_capability_ids`.
    """

    tool_manager: ToolManager[RunContextAgentDepsT] | None = None
    """The tool manager for the current run step.

    Provides access to tool validation and execution, including tracing and
    capability hooks. Useful for toolsets that need to dispatch tool calls
    programmatically (e.g. code execution sandboxes).

    Not available in `TemporalRunContext` — it is not serializable across
    Temporal activity boundaries.
    """

    realtime_session: RealtimeSession | None = field(default=None, repr=False)
    """The [`RealtimeSession`][pydantic_ai.realtime.RealtimeSession] this run is, once it is connected.

    `None` in classic runs, during setup (`before_run` and instruction resolution), and throughout
    `wrap_run`: that hook keeps the context copy captured before the session exists, including after
    `handler()` returns. Use [`realtime`][pydantic_ai.tools.RunContext.realtime] to detect a realtime
    run in those stages. Tools and `on_event` hooks that run during the live session can use it to e.g.
    [`interrupt()`][pydantic_ai.realtime.RealtimeSession.interrupt] playback or
    [`send()`][pydantic_ai.realtime.RealtimeSession.send] follow-up content, or call
    [`close()`][pydantic_ai.realtime.RealtimeSession.close] to hang up.
    """

    root_capability: AbstractCapability[RunContextAgentDepsT] | None = None
    """The effective root capability for this run.

    Reflects the merged capability chain (agent-level + per-run extras) that
    is driving model requests, hooks, and toolsets for the current run.
    Capability implementations can use this to validate per-run additions
    (e.g. detect runtime-added capabilities that require worker registration).

    Not part of the Temporal activity-boundary serialization (capabilities
    don't round-trip), but populated on the activity side from the bound
    agent's `root_capability`.
    """

    capabilities: dict[str, AbstractCapability[RunContextAgentDepsT]] = field(default_factory=lambda: {})
    """All capabilities registered for the current run, including deferred ones.

    A capability that declares an `id` is keyed by it. One that does not is keyed by a synthetic
    handle the framework mints for this run — `'<thinking:4f3a9c>'` — which is not an `id`, is not
    the same from one run to the next, and must not be written down anywhere. Match on the values
    instead, or give the capability an explicit `id`; a capability that needs a stable name across
    runs (any `defer_loading=True` one) is already required to have one.
    """

    loaded_capability_ids: set[str] = field(default_factory=set[str])
    """IDs of the deferred capabilities that have been explicitly loaded, by the model via the `load_capability` tool or from code via [`load_capability`][pydantic_ai.tools.RunContext.load_capability].

    The capability-side mirror of `discovered_tool_names`: the runtime-revealed subset.
    Derived from message history (`parse_loaded_capabilities`) before each request, so a capability
    loaded during a step appears from the *next* one — the same step that first carries its
    instructions to the model, and therefore the first on which its tools can be called. Use
    `active_capability_ids` for the full set of currently-active capabilities (auto/always-on
    plus these). Managed by the framework: safe to read, but don't mutate it directly.
    """

    capability_active: bool | None = None
    """Whether the capability whose hook or callback is currently running is active right now.

    *Active*, not *available* and not *loaded*: see
    [`active_capability_ids`][pydantic_ai.tools.RunContext.active_capability_ids] for why
    capabilities use "active" while tools use "available".

    An always-on capability is active for the whole run, so this reads `True` inside its hooks
    although nothing ever loaded it. A deferred capability has to be loaded before it becomes
    active, and its hooks are skipped until then, except
    [`prepare_tools`][pydantic_ai.capabilities.AbstractCapability.prepare_tools], which runs before the
    load over a tool listed outside the capability that claims it through `capability_id`, with this set
    to `False`. What it answers is
    "may this capability act now?", not "was it selected?"; for the latter, look an id up in
    [`loaded_capability_ids`][pydantic_ai.tools.RunContext.loaded_capability_ids].

    This is `None` outside capability dispatch, where there is no current capability.
    """

    discovered_tool_names: set[str] = field(default_factory=set[str])
    """Names of deferred function tools named by durable message history.

    Raw evidence, not a verdict: it collects every name tool-search returns and
    `ToolAvailabilityDeltaPart`s mention — including deltas from any tool's `ToolReturn.tools` and
    from `load_capability` — without checking that the tool still exists or that its owner is
    loaded. Read by `is_tool_available` and the reveal builders, which apply those checks.
    Populated during run preparation from message history. Use `available_tool_names` for the full
    set of currently-callable tools (always-visible plus these).
    Managed by the framework: safe to read, but don't mutate it directly.
    """

    _anchored_evidence: AnchoredEvidence = field(default_factory=lambda: AnchoredEvidence(), repr=False)
    """Evidence the serving provider could still see that the conservative window dropped.

    Set at tool-call dispatch and read only through `_dispatch_active_capability_ids` (plus the
    reveal half, read by `is_tool_available` directly). Private because the sets above
    stay the answer for everything that feeds a *future* request, whose provider isn't knowable yet;
    this one is the answer for a call the model has already made, where it is. See `AnchoredEvidence`.
    """

    _activated_capabilities: dict[int, AbstractCapability[RunContextAgentDepsT]] = field(
        default_factory=lambda: {}, repr=False
    )
    """The capabilities `on_activate` ran for in this run, in order of activation, keyed by `id()`.

    What guarantees each is deactivated exactly once. Shared by reference by every copy of the run's context, like
    `loaded_capability_ids`.
    """

    _run_state: CapabilityStateValues | None = field(default=None, repr=False)
    """The run's [`CapabilityState`][pydantic_ai.capabilities.CapabilityState] values, for internal use only.

    Shared by reference by every copy of the run's context, like `_activated_capabilities`. `None` outside a run, and
    inside a durable unit a `UnitCapabilityState` that works on a copy of `tool_access='copy'` state and refuses the
    rest.
    """

    _capability: AbstractCapability[RunContextAgentDepsT] | None = field(default=None, repr=False)
    """The capability whose hook is currently being dispatched, if any."""

    _dispatched_capability: AbstractCapability[RunContextAgentDepsT] | None = field(
        default=None, repr=False, compare=False
    )
    """Private implementation detail — not part of the public API; do not read or write.

    The capability that owned the current tool when its call was dispatched. A realtime session's per-step refresh can
    take it out of `capabilities` while the call still runs; what the call enqueues or emits after that is still its.
    """

    _dispatched_tool_name: str | None = field(default=None, repr=False, compare=False)
    """Private implementation detail — not part of the public API; do not read or write.

    The name the executing `ToolManager` holds the current tool under, set when it builds the tool
    call's context. `tool_name` can differ: `PrefixedToolset` and `RenamedToolset` hand the wrapped
    tool its own name. `emit` resolves the tool's owning capability by this name.
    """

    _tool_call: _messages.ToolCallPart | None = field(default=None, repr=False, compare=False)
    """Private implementation detail — not part of the public API; do not read or write.

    The current tool call, whose arguments are as the model or a dispatcher such as Code Mode sent them, before
    validation, set when the executing `ToolManager` builds the call's context. A durable tool call passes them to an
    engine that asks for them as `args_as_sent`.
    """

    _run_error: BaseException | None = field(default=None, repr=False, compare=False)
    """Private implementation detail — not part of the public API; do not read or write.

    The error the run is ending with, set only on the context `on_deactivate` gets when the run ends. Read through
    `run_error`.
    """

    _answered_by: str | None = field(default=None, repr=False, compare=False)
    """Private implementation detail — not part of the public API; do not read or write.

    Who approved the current tool call, from `DeferredToolResults.answered_by`, set when a resumed call is
    approved. The `Instrumentation` capability records it on the call's `execute_tool` span.
    """

    _run_span: SpanReference | None = field(default=None, repr=False, compare=False)
    """Private implementation detail — not part of the public API; do not read or write.

    The run's span, stored when the context is built so it travels with the context, also into a durable unit.
    Read through `RunInstrumentation.run_span`. Excluded from equality because span ids differ on every attempt.
    """

    _tool_call_span: SpanReference | None = field(default=None, repr=False, compare=False)
    """Private implementation detail — not part of the public API; do not read or write.

    The `execute_tool` span of the tool call a durable unit's context belongs to, carried in from the dispatching
    process, where the span is bound for the call instead. Read through `RunInstrumentation.tool_call_span`.
    """

    _tool_refusal: str | None = field(default=None, repr=False, compare=False, kw_only=True)
    """Private implementation detail — not part of the public API; do not read or write.

    A refusal decided by the workflow for a tool whose unit must still run on an older journal. Read only by the
    harness `SubAgentToolset`, on runs recorded before `pydantic_ai_harness.sub_agents.refuse_over_budget_in_workflow`;
    remove it once those runs are gone.
    """

    _enclosing_runs: tuple[RunContext[Any], ...] = field(default=(), repr=False, compare=False)
    """Private implementation detail — not part of the public API; do not read or write.

    The contexts of the agent runs this run was started in, outermost first, such as the run whose capability started
    this one for a summary or a review. Their capabilities' `resolve_model_settings` add to this run's model requests
    too. Not carried into a durable unit: a run started there is started in the unit's context.
    """

    _permission_layers: _PermissionLayers = field(default_factory=_PermissionLayers, repr=False, compare=False)
    """Private implementation detail — not part of the public API; do not read or write.

    Fresh for every tool call's execution context, so a layer set while one call runs never reaches another; the
    `dataclasses.replace` copies made within one call share it, as intended. Read through `permission_layers`, also
    inside a durable unit, where it arrives only when it was set.
    """

    _tool_name_path: ToolNamePath = field(default=(), repr=False, compare=False)
    """Private implementation detail — not part of the public API; do not read or write.

    The name-changing wrappers a tool listing has passed through, outermost first: a
    `PrefixedToolset`'s prefix, or a `RenamedToolset`'s map from inner to exposed names. `retries`
    is keyed by the name the model calls a tool by, while `FunctionToolset` holds the tool under
    its own name, so `FunctionToolset.get_tools` applies this path to find the count its tool's
    `prepare` reads as `retry`.

    `PrefixedToolset.get_tools` and `RenamedToolset.get_tools` push it, and `DurableDynamicToolset`
    attaches the path it was listed under to its validate and call units, which list the toolset
    again. The built-in sites that hand the context to user code strip it first (see
    `without_tool_name_path`): a tool's `prepare`, `.prepared()` and `.filtered()` callbacks,
    `DynamicToolset` factories, durable tool validators and bodies, and a dynamic toolset's
    instructions during durable discovery. That keeps a context handed to an unrelated toolset from
    attributing its counts to the wrong names. A custom toolset's own `get_tools` under a wrapper
    still receives it, so an unrelated toolset it lists with that context reads its tools' counts
    under the wrapper's names. Excluded from equality because it is listing bookkeeping, not run
    state.
    """

    user_id: str | None = None
    """Identifier of the end user this run is for, if the application set one.

    The `user_id` argument to `Agent.run` (etc.), or the one inherited from the run that started this one
    (for example a tool or delegate calling `agent.run(...)` without its own `user_id`), fixed for the run.
    It is only ever set by the application: never read from message history, run metadata or client input.
    It names the user; it doesn't change what anyone, user or model, is allowed to do.
    """

    @property
    def instrumentation(self) -> RunInstrumentation:
        """What a capability adds to the run's trace: spans, decisions and attributes on the tool call's span.

        For capabilities only, so every span carries the capability's `pydantic_ai.capability.id`; application code
        should use `logfire.span` or its own tracer. See [`RunInstrumentation`][pydantic_ai.tools.RunInstrumentation].
        """
        return RunInstrumentation(self)

    @property
    def run_error(self) -> BaseException | None:
        """The error the run is ending with, for `on_deactivate` to read.

        Set only on the context [`on_deactivate`][pydantic_ai.capabilities.AbstractCapability.on_deactivate] gets
        when the run (or realtime session) ends: the exception it is ending with, the one its body failed or was
        cancelled with or one raised while ending it, or `None` when it succeeded. `on_deactivate` runs before
        [`on_run_error`][pydantic_ai.capabilities.AbstractCapability.on_run_error] and the rest of `wrap_run`, which
        can still recover the run from this error. It's `None` everywhere else, including for a capability
        deactivated mid-run because it was unloaded or a per-step factory stopped returning it. A capability that
        releases a resource there can use it the way `wrap_run` uses the exception it sees, for instance to drop a
        cleanup error when the run already failed, so the run's own error is the one reported.
        """
        return self._run_error

    @property
    def model_id(self) -> str | None:
        """The identifier from which the run's active `model` was resolved.

        This is `None` when the model was passed as an instance instead of being resolved from an
        identifier. The property is read-only; Pydantic AI manages the selection token internally.
        """
        return self._model_id

    @property
    @deprecated(
        '`capability_loaded` is deprecated, use `capability_active` instead: the value is `True` for an '
        'always-on capability that was never loaded.',
        category=PydanticAIDeprecationWarning,
    )
    def capability_loaded(self) -> bool | None:
        """Whether the capability whose hook or callback is currently running is active right now.

        Deprecated: use [`capability_active`][pydantic_ai.tools.RunContext.capability_active]. This
        never meant "loaded" — it is `True` for an always-on capability nothing ever loaded.
        """
        return self.capability_active

    @capability_loaded.setter
    @deprecated(
        '`capability_loaded` is deprecated, use `capability_active` instead: the value is `True` for an '
        'always-on capability that was never loaded.',
        category=PydanticAIDeprecationWarning,
    )
    def capability_loaded(self, value: bool | None) -> None:
        # A plain dataclass field until this rename, so assignment used to work; a read-only property
        # would turn that into an `AttributeError` at runtime rather than a deprecation.
        self.capability_active = value

    @property
    def realtime(self) -> bool:
        """Whether this run is a realtime session, i.e. `model` is the connected `RealtimeModel`.

        Reliable from `before_run` through session close, including instruction resolution — unlike
        [`realtime_session`][pydantic_ai.tools.RunContext.realtime_session], which is only set once
        the session is connected. The class is looked up through `sys.modules` rather than imported:
        if the realtime package was never imported, no realtime model can exist, and a classic run
        should not pay for (or cycle into) that import.
        """
        realtime = sys.modules.get('pydantic_ai.realtime')
        return realtime is not None and isinstance(self.model, realtime.RealtimeModel)

    @property
    def in_durable_context(self) -> bool:
        """Whether this code runs inside a durable container, like a Temporal workflow, DBOS workflow, or Prefect flow.

        Code running there must be deterministic, since the engine replays it on recovery. This is `False`
        inside a Temporal activity or DBOS step, where tools and model requests run, and when the agent has no
        durability capability or is run outside a durable container. A Prefect task inherits its flow's
        context, so it is `True` there.
        """
        durability = self._durability
        return durability is not None and durability.in_durable_context

    @property
    def _in_durable_unit(self) -> bool:
        """Whether this code runs inside a durable unit, like a step or task, whose result the engine records.

        This includes units the user created, like a tool wrapped in its own DBOS step or Prefect task.
        """
        durability = self._durability
        return durability.in_durable_unit if durability is not None else in_durable_unit()

    @property
    def _durability(self) -> BaseDurabilityCapability[object] | None:
        return find_durability(self.agent.root_capability if self.agent is not None else None)

    @property
    def durability(self) -> RunDurability:
        """How the durable engine running this code runs it, for a capability that adapts to durable execution.

        Always set: outside a durable workflow or flow, [`active`][pydantic_ai.tools.RunDurability.active] is `False`.
        Its properties say what the engine does, such as whether it replays this code or runs function tools in it, so a
        capability can adapt without checking which engine it is. See
        [`RunDurability`][pydantic_ai.tools.RunDurability].
        """
        return RunDurability(self._run_durability)

    @property
    def _run_durability(self) -> BaseDurabilityCapability[object] | None:
        # Searches the run's own capability tree, so an engine passed to `run(capabilities=...)` counts too. A run has
        # at most one: the agent refuses a second before the run starts.
        return find_durability(self.root_capability) if self.root_capability is not None else self._durability

    @property
    def last_attempt(self) -> bool:
        """Whether this is the last attempt at running this tool before an error is raised."""
        return self.retry == self.max_retries

    @property
    def context_window_used(self) -> float | None:
        """Fraction of the model's context window occupied as of the most recent model response.

        Computed as the latest response's reported input tokens (including cached tokens) plus output
        tokens over the active model's
        [`context_window`][pydantic_ai.models.AbstractModel.context_window]. For a response whose usage
        sums several model requests, the input is the one that measures the context: the first request's
        of a Google long decode, and the last sampling pass's of an Anthropic response that reported its
        passes, such as a server-side tool loop or a compaction. This estimates how full
        the next request may be; history processing and newly added content can change its actual
        size, and the value can exceed `1.0` when the last response came from a model with a larger
        window. Useful to trigger history compaction, e.g. in a
        [history processor](https://pydantic.dev/docs/ai/message-history#processing-message-history).

        Returns `None` — never a misleading `0.0` — when the ratio cannot be calculated: when the
        context window, usage, or message history is unavailable, or before the first model response.
        A [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] measures against the smallest
        of its candidates' windows.

        Inside a [realtime session](https://pydantic.dev/docs/ai/realtime/history#context-window), this is
        the session's [`context_window_used`][pydantic_ai.realtime.RealtimeSession.context_window_used].
        """
        if self.realtime_session is not None:
            return self.realtime_session.context_window_used
        try:
            model, messages = self.model, self.messages
        except UserError:
            # A durable run context can omit live model state and message history at an activity boundary.
            return None
        return context_window_fraction(messages, model.context_window)

    def _emit_event(self, event: _messages.AgentStreamEvent) -> None:
        """Append an event to the run's event buffer for the agent graph to drain into the event stream.

        Private framework plumbing — not public API. Only valid during an agent run, where the buffer
        is set (`_event_stream_buffer is not None`).
        """
        assert self._event_stream_buffer is not None, 'events are only emitted during an agent run, which has a buffer'
        self._event_stream_buffer.append(event)

    @property
    def active_capability_ids(self) -> set[str]:
        """IDs of the capabilities whose contributions are live to the model right now.

        *Active*, deliberately not *available*: a capability is not something the model calls, so
        "available" would read as "offered in the catalog, there for the loading" — which is the
        opposite set, the deferred ones that are **not** yet contributing. Active means the
        capability's instructions, tools, settings and hooks are in force on this step:
        non-deferred capabilities (`defer_loading` not `True`) plus the deferred ones the model has
        loaded, so `active_capability_ids - loaded_capability_ids` is the auto/always-on subset.

        Tools keep the word *available* because for them there is only one question — may the model
        call this now? — and no catalog sense to collide with. So `is_tool_available` reads "revealed,
        and its owning capability is active".

        Two axes, deliberately not mixed. *Configuration* is set once by the author: a capability is
        either **deferred** (`defer_loading=True`) or **always-on**. *Runtime* is derived per step:
        **loaded** records what the model asked for, **active** what is in force. So "always-on" is
        the antonym of "deferred", never of "active" — an always-on capability is always active, and
        a deferred one becomes active once loaded.

        Distinct from `capabilities`, the full registry (including deferred ones not yet
        loaded). See `loaded_capability_ids` for the subset the model explicitly loaded.

        Reliable from `before_run` onwards: the `capabilities` registry is seeded once at
        run start, and `loaded_capability_ids` is refreshed from history before each model
        request, so the loaded subset grows across steps as the model loads capabilities.
        Because it grows step by step, where you read it in the
        [hook order](../hooks.md#hook-ordering) determines what you see — e.g. a capability
        loaded during one step is not reflected until the next step's hooks.

        A capability inside a deferred group (a `CombinedCapability` with an `id` and
        `defer_loading=True`) is active only once the group is loaded.
        """
        # The registry first: a Temporal run context without it raises an error that names it.
        registry = self.capabilities
        loaded = self.loaded_capability_ids
        # How often each object occurs beneath an unloaded deferred capability.
        hidden: Counter[int] = Counter()
        for capability_id, cap in registry.items():
            if cap.defer_loading is True and capability_id not in loaded:
                # `apply` visits the capability itself first, then what is registered beneath it.
                beneath: list[AbstractCapability[RunContextAgentDepsT]] = []
                cap.apply(beneath.append)
                hidden.update(map(id, beneath[1:]))
        # The registry holds one id per occurrence, so an object that also occurs elsewhere stays active.
        occurrences = Counter(map(id, registry.values()))
        return {
            capability_id
            for capability_id, cap in registry.items()
            if cap.defer_loading is not True and hidden[id(cap)] < occurrences[id(cap)]
        } | loaded

    @property
    def _dispatch_active_capability_ids(self) -> set[str]:
        """`active_capability_ids`, widened by the anchored evidence for the response being dispatched.

        The single answer to "may this capability act on the call being dispatched right now?", and
        it has to be single: `is_tool_available` authorizes the call from it, and the `prepare_tools`
        dispatch gate decides from it whether the owning capability's filter runs over that tool. If
        only the first consulted the evidence, a tool authorized through a load the conservative
        window dropped would execute with its owner's `prepare_tools` never having run — the
        capability is not active, so nothing dispatched to it.

        The evidence is narrowed to the run's configured deferred ids — the shape every load record
        has, since only a deferred capability can be loaded. Inert for both predicates above, which
        look up an id that came from a registered capability either way; it is there so that a
        history naming a capability this run no longer configures doesn't leave a permanent
        difference in `ToolManager.resolved_capability_ids` and rebuild the tools every dispatch.
        `_deferred_capability_ids` rather than `capabilities` deliberately: it crosses the Temporal
        activity boundary, where reading the live registry raises.

        Outside tool-call dispatch `_anchored_evidence` is empty, so this is exactly
        `active_capability_ids`.
        """
        return self.active_capability_ids | (
            self._anchored_evidence.loaded_capability_ids & self._deferred_capability_ids
        )

    def _is_deferred_capability_dispatch_active(self, capability_id: str) -> bool:
        """`capability_id in self._dispatch_active_capability_ids` for a configured deferred capability.

        Answers without building the set, which hook dispatch would otherwise do once per capability. A
        deferred id is never in the always-on part of that set, since ids are unique once duplicates are
        combined, so it is in the set exactly when a load record or the anchored evidence names it.
        """
        return (
            capability_id in self.loaded_capability_ids
            or capability_id in self._anchored_evidence.loaded_capability_ids
        )

    @property
    @deprecated(
        '`available_capability_ids` is deprecated, use `active_capability_ids` instead: for a '
        'capability, "available" reads as "there for the loading", which is the opposite set.',
        category=PydanticAIDeprecationWarning,
    )
    def available_capability_ids(self) -> set[str]:
        """IDs of the capabilities whose contributions are live to the model right now.

        Deprecated: use [`active_capability_ids`][pydantic_ai.tools.RunContext.active_capability_ids].
        """
        return self.active_capability_ids

    @property
    def _deferred_capability_ids(self) -> set[str]:
        """IDs of the capabilities configured to load on demand.

        Private, and read only by `is_tool_available` and `_dispatch_active_capability_ids`, which
        need the *configured* shape rather than the runtime one: `loaded_capability_ids` records what history says was loaded, which
        can name a capability that has since been reconfigured as always-on. Overridden in
        `TemporalRunContext` with the snapshot serialized at activity dispatch, since the
        `capabilities` registry this reads does not cross that boundary.
        """
        return {id for id, cap in self.capabilities.items() if cap.defer_loading is True}

    @property
    def _model_call_args(self) -> dict[str, Any]:
        """The arguments of the model's call being run, or `{}` when the message history doesn't identify that call."""
        try:
            history = self.messages
        except UserError:  # A durable unit's context may carry no history.
            history = []
        # The call is in the latest response with its ID, as an ID may repeat across responses. If that response
        # repeats it too, the call can't be told apart.
        calls = next(
            (
                matches
                for message in reversed(history)
                if isinstance(message, _messages.ModelResponse)
                and (matches := [part for part in message.tool_calls if part.tool_call_id == self.tool_call_id])
            ),
            list[_messages.ToolCallPart](),
        )
        return calls[0].args_as_dict() if len(calls) == 1 else {}

    @property
    def available_tool_names(self) -> set[str]:
        """Names of function tools the model can call on the current turn.

        The visible subset of [`tools`][pydantic_ai.tools.RunContext.tools]: always-visible
        tools, tools revealed via [tool search](../tools-advanced.md#tool-search), and tools
        owned by loaded deferred capabilities.

        Only fully populated once the turn's tools have been resolved during model-request
        preparation, so it is reliable throughout the wrapped model-request lifecycle and in
        tool hooks. In earlier hooks like
        `before_run` it falls back to `discovered_tool_names` (reconstructed from history).
        See [hook ordering](../hooks.md#hook-ordering) for how timing affects what you see.
        """
        if self.tool_manager is None or self.tool_manager.tools is None:
            return set[str]() | self.discovered_tool_names
        return {name for name, tool_def in self.tools.items() if self.is_tool_available(tool_def)}

    def is_tool_available(self, tool: str | ToolDefinition) -> bool:
        """Whether a function tool is currently available to the model.

        Pass a [`ToolDefinition`][pydantic_ai.tools.ToolDefinition] when checking a definition
        held by a toolset, especially inside `get_tools`. This form evaluates the definition's
        own fields against the reveal state recorded in history, so it remains
        reliable when a wrapping toolset has removed the definition from the resolved tool set.

        Pass a tool name where [`tools`][pydantic_ai.tools.RunContext.tools] is reliable, such as
        model-request hooks or ordinary tool execution. The name form looks up the current definition
        in `tools`; when live tool state is unavailable (including inside a Temporal activity), it
        falls back to `available_tool_names`. An unknown name returns `False`. See
        [`available_tool_names`][pydantic_ai.tools.RunContext.available_tool_names] for the timing
        caveat, and [`ModelRequestParameters.revealed_tool_names`][pydantic_ai.models.ModelRequestParameters.revealed_tool_names]
        for the reveal state sent through the model-request pipeline.
        """
        if isinstance(tool, str):
            if self.tool_manager is None or self.tool_manager.tools is None:
                # Same live-state condition as `available_tool_names`: mid-`get_tools` the
                # manager exists but its tool set isn't resolved yet, so fall back to history.
                return tool in self.available_tool_names
            tool_def = self.tools.get(tool)
            if tool_def is None:
                return False
        else:
            tool_def = tool

        # Local import avoids a module-level cycle: `native_tools._tool_search` imports
        # `RunContext` for tool-search strategy callables.
        from .native_tools._tool_search import ToolSearchTool

        # "Always available" deliberately checks `defer_loading`, not only `with_native`: a deferred
        # definition can be observed before tool search stamps `with_native='tool-search'` on it.
        if tool_def.with_native != ToolSearchTool.kind and not tool_def.defer_loading:
            return True
        capability_id = tool_def.capability_id
        # Loading a deferred capability discloses its tools as a bundle — the load exchange carries
        # the instructions *and* the schemas — so for its own tools the load already is the reveal.
        # Demanding a separate reveal marker on top would strand a tool permanently: history
        # processing can drop the reveal while keeping the load, and from there the model has no way
        # back, because a capability-owned tool is not in the search corpus and reloading an
        # already-active capability is a no-op that reveals nothing.
        #
        # Both halves are load-bearing. The capability must still be *configured* deferred, not just
        # named by a load record in history: a capability that has since been reconfigured as
        # always-on never announced its tools as a bundle, so a stale record must not reveal them.
        if (
            capability_id is not None
            and capability_id in self._deferred_capability_ids
            and self._is_deferred_capability_dispatch_active(capability_id)
        ):
            return True
        if tool_def.name not in self.discovered_tool_names | self._anchored_evidence.discovered_tool_names:
            return False
        # A run holds to load, then reveal, then call. `discovered_tool_names` is raw history
        # evidence and only answers the middle step, so it can name a tool whose capability was
        # never loaded — a history no real run produces, and one that would skip the instructions
        # written to be read first. Checking the owner here keeps this predicate in step with what
        # `ToolManager` will run, so "available" means one thing everywhere it is asked.
        return capability_id is None or capability_id in self._dispatch_active_capability_ids

    @property
    def tools(self) -> dict[str, ToolDefinition]:
        """All tool definitions present this turn, keyed by name (includes still-deferred ones). Index `available_tool_names` into this for the callable subset."""
        if self.tool_manager is None or self.tool_manager.tools is None:
            return {}
        return {name: tool.tool_def for name, tool in self.tool_manager.tools.items()}

    @property
    def output_tools(self) -> dict[str, ToolDefinition]:
        """The outputs a tool can submit with [`submit_output`][pydantic_ai.tools.RunContext.submit_output], one per output type, keyed by name.

        With tool output they're the agent's output tools, as this step's
        [`prepare_output_tools`][pydantic_ai.capabilities.AbstractCapability.prepare_output_tools] hooks left
        them, or before the run's first step, as they're declared. With native or prompted output they're
        the output tools tool output would have used, so they have the same names and parameter schemas
        whatever the output mode. Plain text output has one that takes the text as `response`. Image output
        and [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] can't be submitted.

        Empty when this `RunContext` isn't backed by a running agent in this process, such as inside a
        Temporal activity.
        """
        submitter = self._live_output_submitter
        return {} if submitter is None else submitter.tools

    async def submit_output(self, tool_name: str, args: dict[str, Any]) -> None:
        """Submit the agent run's output, as if the model had called that output tool.

        `args` goes through the same validation, output hooks, output functions and output validators as
        output the model produces in the run's output mode.

        From a tool, or a capability's `before_tool_execute`, `after_tool_execute` or `wrap_tool_execute`
        hook for its call, the submission belongs to that tool call. When it's accepted, the tool still
        returns as usual and its result is recorded in message history, and its call then counts as the
        final output tool call of the model response it belongs to: the run ends after this step's tool
        calls, the same way [`end_strategy`][pydantic_ai.agent.Agent.end_strategy] decides for an output
        tool call at that position. If the tool fails or asks for a retry after submitting, the submission
        is dropped. A rejected submission uses up one output retry, like a rejected output from the model,
        and raises [`ToolRetryError`][pydantic_ai.exceptions.ToolRetryError] carrying the feedback. Let it
        propagate, re-raising it if the tool catches exceptions broadly: the calling tool call is then
        answered with that feedback, without counting against the tool's own retries. A tool that swallows
        it returns as if it succeeded, so the model never sees the feedback.

        From anywhere else in the run, such as another capability hook, the run ends with an accepted
        submission at the next point it would otherwise continue: before the next model request is sent,
        in which case that request isn't sent, or, from `after_model_request`, as an output tool call at
        the start of the model response, so `end_strategy` decides what happens to its tool calls. A
        rejected submission raises [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] carrying the feedback,
        and doesn't use up an output retry, as there's no tool call to answer: catch it to try again, or
        let it propagate to have the hook's own `ModelRetry` behavior apply, such as a model retry from a
        model request hook. A run can then submit again, but only one submission outside a tool call can
        be accepted.

        Args:
            tool_name: The name of one of [`output_tools`][pydantic_ai.tools.RunContext.output_tools].
            args: The arguments, matching that definition's `parameters_json_schema`.

        Raises:
            UserError: If this isn't called during an agent run in the same process as the run itself (so not
                inside a Temporal activity), if it's called from a durable step or task (such as a DBOS step or
                Prefect task, including one the tool's own code runs), if it's called while output is being
                validated or processed (from an output function, output validator or output hook), if the tool
                call or, outside a tool call, the run already submitted an output, or if the run already has its
                final result.
            ToolRetryError: If a submission from a tool call was rejected, carrying the feedback for the model.
                If the output retries have run out, the run then fails with
                [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior], unless another output
                in the same response becomes the final result.
            ModelRetry: If a submission from outside a tool call was rejected, carrying the feedback.
        """
        if self._in_unit() is not self:
            raise UserError(
                '`submit_output` cannot be called from a tool call that runs in a durable unit of its own: replaying '
                'the unit restores its result but not the submission. Mark the tool `sequential=True` or '
                '`durable=False` to run it in the run itself.'
            )
        submitter = self._live_output_submitter
        if submitter is None:
            raise UserError(
                '`submit_output` can only be called during an agent run, in the same process as the run itself.'
            )
        await submitter.submit(self, tool_name, args)

    @property
    def _live_output_submitter(self) -> OutputSubmitter | None:
        # Read via `__dict__`, like `cancel`: `TemporalRunContext.__getattribute__` raises a
        # serialize-it-yourself error for absent fields, but the submitter is a live view of the
        # run's graph state that can never cross an activity boundary.
        return self.__dict__.get('_output_submitter')

    def tool_name_for_kind(self, kind: _messages.ToolKindLike) -> str | None:
        """The name of the tool with this [`tool_kind`][pydantic_ai.tools.ToolDefinition.tool_kind] in the current run step, or `None` if there is none.

        Instructions and tool results can use it to name a tool without hard-coding a name that
        may have been changed or prefixed (for example by [`PrefixTools`][pydantic_ai.capabilities.PrefixTools]).

        It reads the same tools as [`tools`][pydantic_ai.tools.RunContext.tools], so a tool hidden by
        deferred loading counts, keeping instructions that name it stable when it is revealed, and a
        tool left out by [`unless_tool_kind`][pydantic_ai.tools.ToolDefinition.unless_tool_kind] doesn't.
        When several tools have the kind, it returns the first in the order of
        [`tools`][pydantic_ai.tools.RunContext.tools], which is the order the step's toolsets list
        them in, so the answer is stable from step to step; iterate `tools` to see them all.

        The step's tools are resolved before its instructions are rendered, so instruction functions,
        model request hooks and tools all see the current step. Inside `get_tools` or a `prepare_tools`
        hook they are still being resolved: there it answers from the previous step, or returns `None`
        on the first. Inside a Temporal activity, where the tool manager isn't attached, it answers from a
        snapshot taken when the activity was dispatched; anywhere else without a tool manager it returns `None`.

        Args:
            kind: The [`ToolKind`][pydantic_ai.messages.ToolKind], or its id.
        """
        kind_id = _messages._tool_kind_id(kind)  # pyright: ignore[reportPrivateUsage]
        return next((name for name, tool_def in self.tools.items() if tool_def.tool_kind == kind_id), None)

    @overload
    async def emit(self, event: CustomEventT, /) -> CustomEventT: ...

    @overload
    async def emit(self, event: CapabilityEventT, /) -> CapabilityEventT: ...

    async def emit(
        self, event: _messages.CustomEvent | _messages.CapabilityEvent, /
    ) -> _messages.CustomEvent | _messages.CapabilityEvent:
        """Emit a custom or capability event into the current run's event stream.

        Application code emits an instance of an application-defined
        [`CustomEvent` subclass](../agent.md#custom-events) with typed payload fields.
        Capability hooks, capability-contributed tools and the toolset a capability's
        [`get_wrapper_toolset`][pydantic_ai.capabilities.AbstractCapability.get_wrapper_toolset] returns instead emit
        a typed [`CapabilityEvent`][pydantic_ai.messages.CapabilityEvent].

        This method must be awaited, so it's available from async tools, capability hooks, history
        processors, and async output validators. Sync tools cannot emit events; write async tools instead.
        It's async rather than sync like [`enqueue`][pydantic_ai.tools.RunContext.enqueue] because
        immediate dispatch (below) awaits listeners before returning, and because widening a sync
        signature to async later would break every caller.
        The event reaches the run's `event_stream_handler`,
        [`Agent.run_stream_events`][pydantic_ai.agent.AbstractAgent.run_stream_events],
        [`Agent.iter`][pydantic_ai.agent.AbstractAgent.iter] streaming, the UI adapters, and the event stream
        of a [realtime session](../realtime/capabilities.md#the-event-stream).

        When emitted from within a tool call and the event doesn't already set a
        [`tool_call_id`][pydantic_ai.messages.CustomEvent.tool_call_id], the current
        [`tool_call_id`][pydantic_ai.tools.RunContext.tool_call_id] and
        [`tool_name`][pydantic_ai.tools.RunContext.tool_name] are stamped on the event in place so
        consumers can attribute it to the originating tool call.

        By default, capability and application listeners run when the event's stream position is
        consumed, and this method returns without awaiting them. For tool-execution emissions this
        happens before the next model request. An event emitted during `before_model_request` may
        reach listeners only after that request begins, with the same as-soon-as-possible timing as
        [`RunContext.enqueue`][pydantic_ai.tools.RunContext.enqueue]. That is a statement about *when*
        listeners run, not about order: every consumer sees events in emission order either way.

        See [durable execution](../durable_execution/overview.md) for durable event delivery semantics.

        A [`CapabilityEvent`][pydantic_ai.messages.CapabilityEvent] class declared with
        `dispatch='immediate'` changes one thing — listeners are awaited before this method returns,
        so the emitter can read decision fields they set (this is what makes a cancelable event
        possible). Everything else is the same: the event still takes the stream position it would
        have taken, the same listeners run in the same order, and it is delivered exactly once. What
        stream consumers gain is that they never observe such an event mid-decision — the stream waits
        for its listeners to settle before yielding it, so the values they read are final.

        Args:
            event: The [`CustomEvent`][pydantic_ai.messages.CustomEvent] or
                [`CapabilityEvent`][pydantic_ai.messages.CapabilityEvent] to emit.

        Returns:
            The same event instance, with any attribution fields stamped. For an immediately dispatched
            decision event, both the return value and the passed reference reflect listener decisions.

        Raises:
            UserError: If this `RunContext` isn't backed by a running agent's event stream, or the event
                family doesn't belong to the current emitter.
        """
        if self._event_stream_buffer is None:
            raise UserError(
                '`emit` is only available during an agent run (from tools, capability hooks, or '
                '`AgentRun.emit`). This `RunContext` has no event stream to emit into.'
            )
        capability = self._capability
        capability_id = self._calling_capability_id()

        if isinstance(event, _messages.CapabilityEvent):
            if capability_id is None:
                raise UserError(
                    'Capability events belong to capabilities and can only be emitted from a capability hook, '
                    "capability-contributed tool or capability's wrapper toolset. Application code should emit a "
                    '`CustomEvent`; it can re-emit a received capability event as one.'
                )
            if event.capability_id is None:
                event.capability_id = capability_id
        # This private property is the intentional in-tree opt-out for app-facing callback capabilities.
        # It gates hooks and capability-contributed tools alike, resolved through the owning capability.
        elif (
            owner := capability if capability is not None else self.capabilities.get(capability_id or '')
        ) is not None and not owner._emits_app_events:  # pyright: ignore[reportPrivateUsage]
            raise UserError(
                'Capabilities should define and emit `CapabilityEvent` subclasses instead of application '
                '`CustomEvent`s.'
            )
        if event.tool_call_id is None and self.tool_call_id is not None:
            event.tool_call_id = self.tool_call_id
            event.tool_name = self.tool_name
        # Attribution is stamped on the event in place (never on a copy): listeners of an immediately dispatched
        # decision event mutate the dispatched object, and the emitter must be able to read those
        # decisions off its own reference as well as off the returned one.
        # Inside a durable unit the event is recorded for replays, and still delivered live when the unit's body runs
        # where its container waits, as outside durable execution.
        if self._record_in_durable_unit(event, attributed=True) and not delivers_unit_events_live():
            return event
        await self._publish_event(event)
        return event

    def _record_in_durable_unit(
        self, event: _messages.CustomEvent | _messages.CapabilityEvent, *, attributed: bool
    ) -> bool:
        """Record an event emitted through a durable unit's own context in the unit's result, returning whether it did.

        The container publishes it when it gets the result, unless the body ran in the container's process and
        already delivered it live, so it reaches the run's event stream once per recorded result, on the first run and
        on every replay alike. Only the unit's own guarded context records: a
        sub-agent run inside the unit emits into its own stream as before. An event dispatched immediately isn't
        recorded: its listeners have to decide before `emit` returns, which a recording can't wait for.

        `attributed` says whether `emit` already checked the event against its emitter and stamped its capability,
        which a context rebuilt outside the run can't do; the container does it then.
        """
        effects = recorded_unit_side_effects()
        if (
            effects is None
            or not isinstance(self._in_unit().pending_messages, EnqueueGuard)
            or (isinstance(event, _messages.CapabilityEvent) and event.event_dispatch == 'immediate')
        ):
            return False
        if event.tool_call_id is None and self.tool_call_id is not None:
            event.tool_call_id = self.tool_call_id
            event.tool_name = self.tool_name
        effects.emitted.append(event)
        if not attributed:
            effects.events_attributed = False
        return True

    async def _publish_event(self, event: _messages.AgentStreamEvent) -> None:
        """Put an event in the run's event stream, awaiting its listeners first if it's dispatched immediately.

        Private framework plumbing, shared by `emit` and the events core emits itself.
        """
        self._emit_event(event)
        if (root_capability := self.root_capability) is not None:
            root_capability._prepare_event_dispatch(self, event)  # pyright: ignore[reportPrivateUsage]
        # `dispatch_event_immediate` installs its stream-deduplication marker before its first
        # `await`, so no event-loop yield separates the buffer append above from the marker.
        # An `await` inserted between the two would open a window for a concurrent stream
        # consumer to drain the buffered event and dispatch it a second time.
        await dispatch_event_immediate(self, event)

    def with_capability_state(self) -> RunContext[RunContextAgentDepsT]:
        """Return a copy of a hand-built context with fresh capability state for testing hooks.

        Reuse the returned context across calls that belong to one test run. Copies made with
        [`attributed_to`][pydantic_ai.tools.RunContext.attributed_to] share its state. This doesn't run
        activation or teardown hooks. An agent run already supplies its own state.
        """
        if self._run_state is not None:
            raise UserError('This context already has capability state. Use a hand-built `RunContext` instead.')
        return replace(self, _run_state=CapabilityStateValues())

    def attributed_to(self, capability: AbstractCapability[RunContextAgentDepsT]) -> RunContext[RunContextAgentDepsT]:
        """A copy of this context that acts as `capability`'s own, as the context its hooks receive during a run does.

        Use it to call a capability's hook directly, as in a unit test: on the copy,
        [`instrumentation`][pydantic_ai.tools.RunContext.instrumentation] records the hook's spans for the capability,
        stamped with its `telemetry_namespace` and its `id` if it has one, instead of raising a `UserError`. During a
        run, what the copy [`enqueue`s][pydantic_ai.tools.RunContext.enqueue] is held to the capability's
        [`authority`][pydantic_ai.capabilities.AbstractCapability.authority], and its
        [`emit`][pydantic_ai.tools.RunContext.emit] stamps the capability's id on events that don't already carry one.
        An event's `capability_id` records provenance, not proof: any capability can set it on an event it emits, so
        don't authorize on it. A context built outside a run has no event stream or message queue, so `emit` and
        `enqueue` still raise.

        Only a context application code holds can be attributed: a context a capability's hook or tool received already
        belongs to that capability. A durable unit's context whose payload doesn't say which capability its tool belongs
        to, such as one from an older worker or a custom serializer, or one for a unit that isn't a tool call, is refused
        too.

        Args:
            capability: The capability to attribute this context to. It doesn't have to be registered with the run.

        Returns:
            A new context; this one is unchanged.

        Raises:
            UserError: If this context belongs to a capability, or is a durable unit's that doesn't say whether it does.
        """
        # A hook's context names its capability; a capability's tool is stamped with its id, even one this run can't
        # find, which still makes the tool the capability's, not the application's. Named by its id or class, never
        # its repr, which could quote the capability's configuration.
        own = self._own_capability()
        owner = (own.id or type(own).__name__) if own is not None else self._dispatched_tool_capability_id()
        if owner is not None:
            raise UserError(
                f'This context already belongs to capability {owner!r}, and a capability cannot act as another one. '
                'Use the context as it is: it already records and enqueues for its own capability. To call a hook '
                'directly, as in a unit test, attribute a `RunContext` you built yourself.'
            )
        if self._tool_owner_unresolved():
            raise UserError(
                "This durable unit's context can't tell whether its tool belongs to a capability, so it can't be "
                'attributed to one. To call a hook directly, as in a unit test, attribute a `RunContext` you built '
                'yourself.'
            )
        return self._attributed_to(capability)

    def _attributed_to(
        self, capability: AbstractCapability[RunContextAgentDepsT] | None
    ) -> RunContext[RunContextAgentDepsT]:
        """This context as `capability`'s own, so what it enqueues is held to the capability's authority.

        For code a capability runs outside its hooks, such as its `for_run` or a `DynamicCapability` factory. The
        framework attributes top-down, so unlike `attributed_to` it may re-attribute a context a capability owns.
        `None` takes the attribution off again, for code beneath a capability's that isn't the capability's own.
        """
        if type(self) is RunContext:
            ctx = copy(self)
            ctx._capability = capability
            return ctx
        # Subclasses can rely on reconstruction, e.g. TemporalRunContext's field availability guards.
        return replace(self, _capability=capability)

    @property
    def attributed_capability_id(self) -> str | None:
        """The run id of the capability this context is attributed to: the one whose hook, tool or toolset is using it.

        During a run, that's the id the capability is registered under in
        [`capabilities`][pydantic_ai.tools.RunContext.capabilities]: its own `id`, or the one the run gave it. A
        capability that runs code it doesn't register, like a strategy it delegates to, can use it to attribute what
        that code records to the capability whose hook is running.

        A capability's toolsets include the one its
        [`get_wrapper_toolset`][pydantic_ai.capabilities.AbstractCapability.get_wrapper_toolset] returns, but not the
        toolset that one wraps. A capability the run registers only as the
        [`WrapperCapability`][pydantic_ai.capabilities.WrapperCapability] around it, such as the one in
        [`PrefixTools`][pydantic_ai.capabilities.PrefixTools], is attributed to the wrapper.

        If the run hasn't registered the capability, this property returns the capability's own `id`, which may be
        `None`. For example, you might call [`attributed_to`][pydantic_ai.tools.RunContext.attributed_to] in a unit
        test or read this property in [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run] before the run
        assigns an id. Check that the id is in `capabilities` before looking the capability up there.

        It records provenance, not proof: don't authorize on it.

        It's `None` in code the application calls directly, outside any capability's hook or tool. Inside a durable
        unit that rebuilds the run context outside the run, such as a Temporal activity, reading it raises a
        `UserError`. A unit that uses the run's own context, such as a DBOS step, reads it as outside durable execution.
        """
        return self._calling_capability_id()

    def _calling_capability_id(self) -> str | None:
        """The run id of the capability whose hook or tool is using this context, or `None` outside one."""
        capability = self._own_capability()
        registry = self._capability_registry()
        if capability is not None:
            return next((run_id for run_id, cap in registry.items() if cap is capability), capability.id)
        tool_capability_id = self._dispatched_tool_capability_id()
        # A tool whose capability a refresh took out of the run while it ran still names that capability.
        if tool_capability_id in registry or self._dispatched_capability is not None:
            return tool_capability_id
        return None

    def _held_ceiling(self, hook: _CapabilityHook | None = None) -> tuple[str, _messages.Authority] | None:
        """The capability this context is attributed to and its authority, when that's below `'operator'`.

        See `capability_ceiling`; the capability is named by its run id.
        """
        capability = self._own_capability()
        # The authority first: it's `'operator'` for most capabilities, which then need no run id.
        if capability is None or capability._effective_authority == 'operator':  # pyright: ignore[reportPrivateUsage]
            return None
        registry = self._capability_registry()
        capability_id = next((run_id for run_id, cap in registry.items() if cap is capability), capability.id)
        return capability_ceiling(capability, capability_id, hook)

    def _capability_registry(self) -> dict[str, AbstractCapability[Any]]:
        """The run's `capabilities`, or none in a durable unit's context, which doesn't carry the registry.

        Read via `__dict__`: such a context, like a `TemporalRunContext` in an activity, raises on regular attribute
        access, so attributing what a unit enqueues would fail there.
        """
        return self.__dict__.get('capabilities') or {}

    def _tool_owner_unresolved(self) -> bool:
        """Whether this context's tool may belong to a capability it can't name, so `attributed_to` must fail closed."""
        return False

    def _own_capability(self) -> AbstractCapability[RunContextAgentDepsT] | None:
        """The capability this context was attributed to, or `None`.

        Read so that a durable unit's context, which carries one only for a capability's own operation, doesn't raise.
        """
        return self.__dict__.get('_capability')

    def _dispatched_tool_capability_id(self) -> str | None:
        """The capability id stamped on the tool this context is for, whether or not the run has that capability."""
        if (
            # The tool manager first: a durable unit's context has none, and may not carry the tool's name either.
            self.tool_manager is not None
            and self.tool_manager.tools is not None
            and (tool_name := self._dispatched_tool_name or self.tool_name) is not None
            and (tool := self.tool_manager.tools.get(tool_name)) is not None
        ):
            # `CapabilityOwnedToolset` stamps the owning capability's run id on the tool definition,
            # covering capabilities that rely on an implicit (derived) id as well as explicit ones.
            return tool.tool_def.capability_id
        return None

    def enqueue(
        self,
        *content: EnqueueContent,
        priority: PendingMessagePriority = 'asap',
        placement: PendingMessagePlacement = 'append',
    ) -> str | None:
        """Enqueue content to be injected into the conversation.

        Safe to call directly from async tools, sync tools running in another
        thread, and capability hooks.

        Content made of parts and enqueued with `priority='asap'` during a tool call (from the tool or
        a capability hook wrapping the call) goes into the
        [`ModelRequest`][pydantic_ai.messages.ModelRequest] that carries that call's
        [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart], right after it, when that request is the
        next one sent. Content placed `'before_prompt'` goes into the request being sent, right before its
        [`UserPromptPart`][pydantic_ai.messages.UserPromptPart]. Anything else is added to the history as its
        own messages, and so is tool-call content enqueued after it.

        Called from a capability's hook or tool, except an app-facing callback capability such as
        [`Hooks`][pydantic_ai.capabilities.Hooks], whose functions are the application's, it stamps each
        [`CapabilityPart`][pydantic_ai.messages.CapabilityPart] that has no `capability_id` yet with the capability's
        run id, and warns on a bare [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] or user text that looks
        like a framework frame, which a capability part should say instead. Nothing it enqueues gets more authority than
        the capability's [`authority`][pydantic_ai.capabilities.AbstractCapability] ceiling: a part whose source has
        more is stored with the capability as its source, a `SystemPromptPart` below `'operator'` becomes an instruction
        part lowered to the ceiling, user content, a `UserPromptPart` or retry feedback at `'none'` becomes data framed
        as the capability's, and retry feedback at `'user'` becomes plain user text. Below `'operator'`, a request part
        with no such treatment, such as a framework state record, a `CompactionPart` or a typed tool return, raises
        `UserError`, as does a `SpeechPart` at `'none'`.

        Args:
            *content: One or more [`EnqueueContent`][pydantic_ai.run.EnqueueContent] items.
                Adjacent [`UserContent`][pydantic_ai.messages.UserContent] (a `str` or multi-modal
                content like an [`ImageUrl`][pydantic_ai.messages.ImageUrl]) is gathered into one
                [`UserPromptPart`][pydantic_ai.messages.UserPromptPart], and each
                [`ModelRequestPart`][pydantic_ai.messages.ModelRequestPart] (e.g. a
                [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart]) is coalesced with adjacent
                part-style items into one [`ModelRequest`][pydantic_ai.messages.ModelRequest]; a complete
                [`ModelRequest`][pydantic_ai.messages.ModelRequest] or
                [`ModelResponse`][pydantic_ai.messages.ModelResponse] is kept as its own message. The
                assembled sequence must end in a request. Calling with no positional args is a no-op.
            priority: When to deliver:
                `'asap'` (default) — at the earliest opportunity (next model request,
                    or a redirect if the agent would otherwise end; a run that pauses adds the
                    content to the history instead, or leaves it queued; see
                    [Injecting messages mid-run](../message-history.md#injecting-messages-mid-run)).
                    From a `before_model_request`
                    hook, that's the request being prepared. In a realtime session, an active
                    assistant response is allowed to finish before the content is sent; otherwise it
                    is sent immediately.
                `'when_idle'` — only when the agent would otherwise end, after `'asap'` messages.
                    In a realtime session, this means after the next response completes. Either way
                    the model gets a turn on the delivered content, a `SystemPromptPart` included: it
                    marks provenance, not silence.
            placement: Where the content lands when it's delivered into a model request:
                `'append'` (default) — after what the history already holds, as described above.
                `'before_prompt'` — inside the request being sent, right before its
                    [`UserPromptPart`][pydantic_ai.messages.UserPromptPart], after anything placed there
                    earlier. Use it for context the model should read before the user's question, such
                    as a snapshot of stored memory recorded at the start of a run. The request hasn't been
                    sent yet, so this doesn't change anything the provider has cached. When the request
                    being sent holds no user prompt, such as one carrying tool results, or the content
                    is delivered some other way (at the end of a run, when it pauses, or in a realtime
                    session), it lands as `'append'` would put it. Takes only
                    [`DataCapabilityPart`][pydantic_ai.messages.DataCapabilityPart] kinds: instructions and
                    system prompts keep `'append'`, since a model with sealed system blocks reads a
                    request's own system prompts after the user's words, and so does plain user content,
                    which ahead of the user's prompt would read as the user speaking.
                A [`StatePart`][pydantic_ai.messages.StatePart] can be placed `'before_prompt'` too. This
                argument decides where an enqueued one lands; its own
                [`placement`][pydantic_ai.messages.StatePart.placement] applies to the statements recorded from
                `get_state()` and the `state` decorators.

        Returns:
            The `enqueue_id` of the queued message, echoed on the
            [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent] emitted when it's
            delivered, or `None` when there was nothing to enqueue (an empty call).

        Raises:
            UserError: If the run or realtime session has ended, or this `RunContext` isn't backed
                by a running agent's queue (e.g. the synthetic context from
                `Agent.system_prompt_parts`), since there'd be nowhere to deliver the message; or if
                content placed `'before_prompt'` is anything but data capability parts.
        """
        if self.pending_messages is None:
            raise UserError(
                '`enqueue` is only available during an agent run (from tools, capability hooks, or '
                '`AgentRun.enqueue`). This `RunContext` has no pending-message queue to drain.'
            )
        pending = PendingMessage.from_content(
            *content,
            priority=priority,
            placement=placement,
            _tool_call=None if self.tool_call_id is None else (self.tool_call_id, self.run_step),
            _stated=lambda: self._enqueue_attribution()[0] is not None,
        )
        if pending is None:
            return None
        unit = self._in_unit()
        if isinstance(guard := unit.pending_messages, EnqueueGuard):
            # Inside a durable unit, where the run's state isn't all available: the guard records the message in
            # the unit's result, and the container queues it through `_queue_pending`, or it says why it can't. In a
            # tool call's unit of its own, the container queues it as that call, which isn't always this context's
            # caller (a capability hook, or a tool `ToolBridge` runs under the call's ID), so the message is held to
            # its caller's authority now. This context is then the live one, unlike one a unit rebuilt from its fields.
            if unit is not self:
                self._warn_if_hand_built(*self._stamp_as_caller(pending), stacklevel=2)
            guard.append(pending)
            return pending.enqueue_id
        # In a durable container, parallel tool calls complete in an order a replay doesn't reproduce, so what's
        # enqueued for a tool call, such as from an `after_tool_execute` hook, queues in call order with what the
        # call's durable unit carried, as `apply_unit_side_effects` queues that.
        call_order = self._tool_call_order() if self.in_durable_context else None
        self._queue_pending(pending, stacklevel=3, call_order=call_order)
        return pending.enqueue_id

    def _in_unit(self) -> RunContext[Any]:
        """The guarded context of the durable unit this tool call runs in (see `guarding_tool_call`), or `self`."""
        guarded = _GUARDED_TOOL_CALL.get()
        if guarded is not None and guarded.run_id == self.run_id and guarded.tool_call_id == self.tool_call_id:
            return guarded
        return self

    def _tool_call_order(self) -> tuple[int, int] | None:
        """The run step and the position in its model response of the tool call this context is for, or `None`.

        `None` outside a tool call, or for one the history doesn't hold, such as a nested call `CodeMode` makes.
        """
        if (tool_call_id := self.tool_call_id) is None:
            return None
        for message in reversed(self.messages):
            if isinstance(message, _messages.ModelResponse):
                call_ids = [call.tool_call_id for call in message.tool_calls]
                if tool_call_id in call_ids:
                    return self.run_step, call_ids.index(tool_call_id)
        return None

    def _enqueue_attribution(self) -> tuple[str | None, _messages.Authority]:
        """The capability id what this context enqueues is stamped with, and the authority it's held to.

        The id is `None` for the application's own content, which is held to `'operator'`. A tool stamped with a
        capability the run can't find is held to `'none'` under that capability's id. A capability that decides
        what to say by the authority it will be heard with reads it here, so it agrees with what `enqueue` applies:
        a wrapper such as `prefix_tools(...).with_authority(...)` is the owner of what the capability it wraps enqueues.
        """
        capability_id = self._calling_capability_id()
        owner = self._own_capability()
        if owner is None:
            owner = self._capability_registry().get(capability_id or '')
        if owner is None:
            # A tool whose capability a refresh took out of the run while it ran is still held to its authority.
            owner = self._dispatched_capability
        # An app-facing callback capability, such as `Hooks`, runs the application's own functions: what they enqueue
        # is the application's, as `emit` treats their events.
        if owner is not None and owner._emits_app_events:  # pyright: ignore[reportPrivateUsage]
            return None, 'operator'
        if owner is None:
            # A tool stamped with a capability the run can't find is still that capability's, not the application's.
            capability_id = self._dispatched_tool_capability_id()
            # Without its capability there's no ceiling to read, so it fails closed at the lowest.
            return capability_id, 'operator' if capability_id is None else 'none'
        # A capability with no `id` of its own before the run has registered it, such as in its `for_run`: still held
        # to its authority, and named by its class.
        return capability_id or type(owner).__name__, owner._effective_authority  # pyright: ignore[reportPrivateUsage]

    def _queue_pending(
        self, pending: PendingMessage, *, stacklevel: int = 2, call_order: tuple[int, int] | None = None
    ) -> None:
        """Queue a built message as the caller of this context, held to its capability's authority.

        Private framework plumbing, shared by `enqueue` and the container queueing what a durable unit enqueued. In a
        durable run both pass the `call_order` of the tool call the content is for (see
        `PendingMessageQueue.append_in_call_order`).
        """
        capability_id, hand_built = self._stamp_as_caller(pending)
        queue = self.pending_messages
        assert queue is not None
        record_hook_enqueue(queue, pending.enqueue_id)
        if call_order is not None and isinstance(queue, PendingMessageQueue):
            queue.append_in_call_order(pending, call_order)
        else:
            queue.append(pending)
        self._warn_if_hand_built(capability_id, hand_built, stacklevel=stacklevel)

    @staticmethod
    def _warn_if_hand_built(capability_id: str | None, hand_built: str | None, *, stacklevel: int) -> None:
        """Warn that a capability built `hand_built` by hand, if it did, pointing `stacklevel` frames above the caller."""
        if hand_built is not None:
            warnings.warn(
                f'Capability {capability_id!r} enqueued {hand_built}. Define a `CapabilityPart` subclass for what it '
                'says, so the framework renders it in the right voice and your code can find it again by type: '
                'see https://pydantic.dev/docs/ai/capabilities/custom/#capability-parts',
                UserWarning,
                stacklevel=stacklevel + 1,
            )

    def _stamp_as_caller(self, pending: PendingMessage) -> tuple[str | None, str | None]:
        """Stamp a built message with the calling capability, held to its authority.

        Returns the capability's id, and what it built by hand that the stamping converted, if anything.
        """
        capability_id, ceiling = self._enqueue_attribution()
        # Read before stamping, which converts what a capability below operator authority built by hand.
        hand_built = None if capability_id is None else hand_built_capability_speech(pending.messages)
        if capability_id is not None:
            # Stamped before it's queued: once queued, a run on another thread may deliver it at once, and it must
            # never reach the model with more authority than the capability has.
            pending.messages = stamp_capability_parts(
                self._without_borrowed_authority(pending.messages, capability_id), capability_id, ceiling
            )
        return capability_id, hand_built

    def _without_borrowed_authority(
        self, messages: list[_messages.ModelMessage], capability_id: str
    ) -> list[_messages.ModelMessage]:
        """`messages` with a copy of a source-less statement from the run's history kept at no authority.

        A `StatePart` without a `source` takes the capability's when it's stamped. One put in history without a source
        was sent with no authority, so a capability that enqueues a copy of it, with its `record_id`, doesn't give it
        the capability's. The history is read only when there's such a part.
        """
        if not any(
            isinstance(part, _messages.StatePart) and _messages._is_unsourced(part)  # pyright: ignore[reportPrivateUsage]
            for message in messages
            if isinstance(message, _messages.ModelRequest)
            for part in message.parts
        ):
            return messages
        stored = {
            part.record_id
            for message in self.messages
            if isinstance(message, _messages.ModelRequest)
            for part in message.parts
            if isinstance(part, _messages.StatePart) and _messages._is_unsourced(part)  # pyright: ignore[reportPrivateUsage]
        }
        source = _messages.CapabilitySource(capability_id, authority='none')
        return [
            replace(
                message,
                parts=[
                    replace(part, source=source)
                    if isinstance(part, _messages.StatePart) and part.record_id in stored
                    else part
                    for part in message.parts
                ],
            )
            if isinstance(message, _messages.ModelRequest)
            else message
            for message in messages
        ]

    def request_compaction(
        self,
        *,
        reason: _messages.CompactionReason = 'manual',
        focus: str | None = None,
        capability: AbstractCapability[Any] | None = None,
        fallback: bool = False,
    ) -> None:
        """Ask for the message history to be compacted before the next attempt at a model request.

        The next attempt runs the capabilities' [`compact_history`][pydantic_ai.capabilities.AbstractCapability.compact_history]
        hooks for the model that will serve it, in capability order, and sends the history the first one
        returns. Called from a `prepare_model_request` hook, that's the attempt being prepared; from
        `process_history` or `before_model_request`, the step's first attempt; from a tool or
        `after_model_request`, the next request's. A suspended response being resumed is never compacted, so
        the request waits for the step after it.

        The request stays pending until an attempt is sent with it: if the attempt it was made for fails
        and another model serves the request, that attempt compacts again, for its own model. A
        [`CompactionStartEvent`][pydantic_ai.messages.CompactionStartEvent] listener that cancels the compaction
        drops the request.

        A call while a request is pending merges into it, so an automatic request, like one when the prompt cache
        expired, doesn't lose a `/compact` command's focus. The merged request keeps the more important
        [reason][pydantic_ai.messages.CompactionReason]: `'manual'`, then `'model_requested'`,
        `'context_overflow'`, `'model_switch'`, `'threshold'` and `'cache_expiry'`, then a reason of your own, and
        the earlier one on a tie. It keeps every focus: when both have a different one, the earlier first, separated
        by a blank line.

        With `capability`, only that capability compacts, like a trigger that comes with its own way of compacting
        and shouldn't make a summarizer next to it compact sooner than it was configured to. A capability that
        wraps it, like a plugin's guard, compacts for it; a capability that only a compaction capability like
        `FallbackCompaction` holds isn't one of the run's, so scope the request to the one the agent was given.
        With `fallback=True` as well, the other capabilities may compact once it declined. A request for one
        capability merged into one for any capability can be served by any; two requests for different
        capabilities merge into one for both, with a fallback when either had one.
        A request made directly with `capability=` isn't kept in stored run state, so it's lost if the run is stored and
        resumed before the next model request (for example across an approval wait). A threshold scoped with
        `capability=` asks again after a restore, so it's unaffected.

        Args:
            reason: Why compaction is needed, passed on to the hooks and the compaction events.
            focus: What the compaction should keep, like the argument to a `/compact` command.
            capability: The capability to compact with, the same object the agent was given, or `None` for any
                of them, in capability order. See
                [`CompactionRequest.capabilities`][pydantic_ai.capabilities.CompactionRequest.capabilities].
            fallback: Let the other capabilities compact when `capability` declines. Only valid with `capability`.

        Raises:
            UserError: If this `RunContext` isn't backed by a running agent, or it's inside a durable unit
                such as a Temporal activity, whose result is replayed without running it again, or if `fallback`
                is set without `capability`.
        """
        # Read via `__dict__`, like `cancel`: a context rebuilt inside a durable unit raises for fields it
        # wasn't given, and this one never crosses that boundary.
        requests: CompactionRequests | None = self._in_unit().__dict__.get('_compaction_requests')
        if requests is None:
            raise UserError(
                '`request_compaction` is only available during an agent run (from tools or capability hooks) '
                'in the same process as the run itself. This `RunContext` has no run to compact.'
            )
        requests.request(
            RequestedCompaction.scoped(reason=reason, focus=focus, capability=capability, fallback=fallback)
        )

    def dequeue(self, enqueue_id: str) -> bool:
        """Remove a message queued with [`enqueue`][pydantic_ai.tools.RunContext.enqueue] before it's delivered.

        Safe to call from the same places as `enqueue`. The check and the removal happen under the
        queue's lock, so a concurrent delivery and a dequeue can't both succeed.

        Args:
            enqueue_id: The ID `enqueue` returned.

        Returns:
            `True` if the message was still queued and is now removed, or `False` if it was already
            delivered, dequeued, or never queued in this run. No
            [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent] is emitted for it.

        Raises:
            UserError: If this `RunContext` has no pending-message queue (e.g. the synthetic context from
                `Agent.system_prompt_parts`), or it runs inside a durable execution unit, where the change
                would be lost on replay.
        """
        queue = self._changeable_queue('dequeue')
        if isinstance(queue, PendingMessageQueue):
            return queue.dequeue(enqueue_id)
        return remove_pending(queue, enqueue_id)  # a hand-built context's list, which nothing drains

    def set_enqueue_priority(self, enqueue_id: str, priority: PendingMessagePriority) -> bool:
        """Change when a message queued with [`enqueue`][pydantic_ai.tools.RunContext.enqueue] is delivered.

        The message keeps its place among queued messages and its `enqueue_id`, so the
        [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent] for its delivery still
        carries that ID. A message enqueued at `'when_idle'` and promoted to `'asap'` is delivered at the
        next model request, in its own [`ModelRequest`][pydantic_ai.messages.ModelRequest]. Content
        enqueued during a tool call and demoted to `'when_idle'` is delivered like other `'when_idle'`
        content, as its own request, not next to that call's result; promoted back before the request
        carrying that result is sent, it goes next to the result again.

        Args:
            enqueue_id: The ID `enqueue` returned.
            priority: The new priority, with the same meaning as in `enqueue`.

        Returns:
            `True` if the message was still queued, or `False` if it was already delivered, dequeued,
            or never queued in this run.

        Raises:
            UserError: If this `RunContext` has no pending-message queue (e.g. the synthetic context from
                `Agent.system_prompt_parts`), or it runs inside a durable execution unit, where the change
                would be lost on replay.
        """
        queue = self._changeable_queue('set_enqueue_priority')
        if isinstance(queue, PendingMessageQueue):
            return queue.set_enqueue_priority(enqueue_id, priority)
        return set_pending_priority(queue, enqueue_id, priority)  # a hand-built context's list, which nothing drains

    def _changeable_queue(self, method: QueueChangeMethod) -> list[PendingMessage]:
        queue = self._in_unit().pending_messages
        if queue is None:
            raise UserError(
                f'`{method}` is only available during an agent run (from tools, capability hooks, or '
                f'`AgentRun.{method}`). This `RunContext` has no pending-message queue to change.'
            )
        if isinstance(queue, EnqueueGuard):
            raise queue.change_error(method)
        return queue

    def load_capability(self, capability: str | AbstractCapability[RunContextAgentDepsT]) -> bool:
        """Load an [on-demand capability](../capabilities/on-demand.md#loading-from-code) on the model request that follows.

        The load is recorded in message history as a
        [`CapabilityLoadDeltaPart`][pydantic_ai.messages.CapabilityLoadDeltaPart] naming the
        capability, followed by a [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart]
        revealing its tools if it has any, without a `load_capability` call, so it works whether or not the
        request has a `load_capability` tool. It takes effect on the model request that follows: the capability's
        instructions are stated then and its tools become available. Because it lives in history, the load survives
        [resuming the conversation](../capabilities/on-demand.md#resumable-across-runs).

        Call it whenever a model request follows: from a tool function, sync or async, a tool hook such as
        `after_tool_execute`, or `after_model_request` on a response with tool calls the run executes, for the next
        request; from a `before_model_request` hook, for the request being prepared, which gets the capability's tools
        and instructions (its model settings, native tools and hooks apply from the next request, and the
        `before_model_request` hooks that filter the request don't see its tools until then); or from a
        `before_run` hook, for the run's first request. The load rides along with that request and never causes one: if
        a step with tool calls ends the run instead (because a tool call needs approval or is deferred, or the run
        produces its output), the load is discarded, and resuming the run doesn't run that tool again. Durable execution
        engines run some tools in an activity, step, or task, where it isn't supported; see [Loading a capability from
        code](../capabilities/on-demand.md#loading-from-code).

        Args:
            capability: The capability to load: its `id` in this run, or the capability instance itself.

        Returns:
            `True` if the load was queued, or `False` if the capability is already active (always-on or
            loaded) or already being loaded: by an earlier call, or by a `load_capability` tool call in the
            model response being handled. In that last case, the capability is only loaded if the model's
            call succeeds.

        Raises:
            UserError: If the capability isn't registered in this run, if it's a non-deferred member of a deferred group
                that isn't loaded yet (load the group instead), or if this context can't load capabilities: where no
                model request follows (such as `after_model_request` on a final response, or `after_run`), from an
                output tool, in a realtime session, or inside a durable execution activity, step, or task.
        """
        # Imported here: the loader module imports `RunContext`.
        from .toolsets._deferred_capability_loader import load_capability

        # Inside a durable unit, the guarded context refuses it.
        return load_capability(capability, self._in_unit())

    def unload_capability(
        self, capability: str | AbstractCapability[RunContextAgentDepsT], *, reloadable: bool = True
    ) -> bool:
        """Unload a loaded [on-demand capability](../capabilities/on-demand.md#unloading-from-code) on the model request that follows.

        The mirror of [`load_capability`][pydantic_ai.tools.RunContext.load_capability], callable from the same places.
        The unload is recorded in message history as a
        [`CapabilityLoadDeltaPart`][pydantic_ai.messages.CapabilityLoadDeltaPart] naming the capability in `unloaded`,
        preceded by an [`InstructionDeltaPart`][pydantic_ai.messages.InstructionDeltaPart] withdrawing the instructions
        it stated, if any, and followed by a
        [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart] recording its tools as removed.
        It takes effect on the model request that follows: the capability's instructions are withdrawn, the model is
        told in a note that it was unloaded, its tools are refused with an error, and its model settings and hooks stop
        applying. Its tools keep the definitions the model was last given, as its `prepare_tools` left them: the record
        holds what that hook changed in them, internally and a hash to check them against. Nothing already in
        history is edited, so the unload survives
        [resuming the conversation](../capabilities/on-demand.md#resumable-across-runs) and the cached prefix stays
        intact.

        With `reloadable=True`, the capability stays in the catalog, and the model can load it again with
        `load_capability`. With `reloadable=False`, it leaves the catalog and `load_capability` refuses it. Either way,
        the application can load it again with [`load_capability`][pydantic_ai.tools.RunContext.load_capability],
        which also makes it reloadable again; a load records its tools as added again.

        Only a deferred capability can be unloaded. The unload rides along with the model request and never causes one.
        Regenerating from an earlier turn starts from that point's history, so an unload recorded in a later turn is
        dropped, like any state read from history.

        Args:
            capability: The capability to unload: its `id` in this run, or the capability instance itself.
            reloadable: Whether the model can load the capability again. If `False`, only the application can.

        Returns:
            `True` if the unload was queued, or `False` if there's nothing to unload: the capability isn't loaded,
            its unload is already queued, or the model's own `load_capability` call in the response being handled is
            loading it and it isn't loaded yet. Unloading a capability whose load is still queued cancels the load
            instead, and returns `True`. A call with `reloadable=False` that finds its unload already queued still
            makes that unload non-reloadable.

        Raises:
            UserError: If the capability isn't registered in this run, if it isn't deferred (an always-on capability,
                or a member of a deferred group, which unloads with the group), or if this context can't change
                loaded capabilities: where no model request follows (such as `after_model_request` on a final
                response, or `after_run`), from an output tool, in a realtime session, or inside a durable
                execution activity, step, or task. Also from `before_run` or `before_model_request` when the request
                only continues a suspended response, or from `after_model_request` on a suspended response, which an
                unload can't take effect on: unload it from the next step.
        """
        # Imported here: the loader module imports `RunContext`.
        from .toolsets._deferred_capability_loader import unload_capability

        # Inside a durable unit, the guarded context refuses it.
        return unload_capability(capability, self._in_unit(), reloadable=reloadable)

    def cancel(self) -> None:
        """Cancel the agent run this context belongs to.

        Safe to call from anywhere a `RunContext` is available — tools, `event_stream_handler`s,
        and capability hooks. This *requests* cancellation: it returns normally, and the calling
        code keeps running until its next `await`, where the cancellation is delivered — so the
        caller can still do cleanup, but its return value (e.g. a tool's result) is discarded
        whether or not it awaits. A caller that returns without awaiting finishes normally, and
        the model request or tool call it would reach next in that task isn't dispatched. The run
        then stops what it is doing (the in-flight model request is torn down, sibling tool tasks
        are cancelled and drained, a suspended server-side job is best-effort cancelled) and ends
        with [`RunCancelled`][pydantic_ai.exceptions.RunCancelled], preserving everything that
        completed before the cancellation took effect in message history. Idempotent; a no-op once
        the run has finished. Cancellation is terminal: capability hooks may observe it and clean
        up, but cannot recover the run to success. Tasks the caller starts itself aren't cancelled
        by it. Work started with [`in_flight.start()`][pydantic_ai.in_flight.InFlightRegistry.start]
        keeps running until the ending run cancels or drains it. Cancellation cannot forcibly stop
        synchronous code running in a worker thread; it may continue and perform side effects,
        although its result is discarded.

        Raises:
            UserError: If this `RunContext` isn't backed by a running agent (e.g. the synthetic
                context from `Agent.system_prompt_parts`, or across a durable-execution
                serialization boundary such as a Temporal activity), or if the run's event loop
                can't be reached from the calling thread or loop (e.g. a run inside a Temporal
                workflow cancelled from another thread).
        """
        # Read via `__dict__` because `TemporalRunContext.__getattribute__` raises a
        # serialize-it-yourself `UserError` for absent fields, which would be misleading here:
        # the controller holds a live task reference and can never cross an activity boundary.
        cancellation: RunCancellation | None = self._in_unit().__dict__.get('_cancellation')
        if cancellation is None:
            raise UserError(
                '`cancel` is only available during an agent run (from tools, event stream handlers, '
                'or capability hooks) in the same process as the run itself. '
                'This `RunContext` has no run to cancel.'
            )
        cancellation.cancel_from_run_work()

    @property
    def in_flight(self) -> InFlightRegistry:
        """The run's registry of [work that outlives the step that started it](../capabilities/custom.md#in-flight-work).

        A tool or capability that starts work the model hears about later, like a tool running in the
        background, tracks it here, so the run waits for it before it ends, or cancels it, and a UI can show
        what is still running.

        In a durable run (see [`in_durable_context`][pydantic_ai.tools.RunContext.in_durable_context]), work
        started from the durable container runs there alongside the run, and the durable units it calls are
        recorded as the run's own are. A wait for an external event that the engine records, like a
        [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] handler that takes a resume
        token, applies each piece of work's `on_end` (see [`InFlightOnEnd`][pydantic_ai.in_flight.InFlightOnEnd]).

        Raises:
            UserError: If this `RunContext` isn't backed by a running agent in this process (e.g. the synthetic
                context from `Agent.system_prompt_parts`, or a realtime session), it runs inside a durable
                execution unit, where work it starts would be lost on replay, or the run is durable on an engine
                that identifies each recorded unit by the order it starts in: DBOS, Hatchet, AWS Lambda, Absurd
                and pgtask (see https://github.com/pydantic/pydantic-ai/issues/16537).
        """
        queue = self.pending_messages
        if isinstance(queue, EnqueueGuard):
            raise queue.in_flight_error()
        if (durability := self._run_durability) is not None and durability.in_durable_context:
            if durability.engine_spec.steps_identified_by_start_order:
                engine, unit = durability.engine_name, durability.durable_unit_noun
                raise UserError(
                    f'`ctx.in_flight` is not supported in {engine} runs yet: {engine} identifies each recorded {unit} '
                    f'by the order it starts in, so on recovery work running alongside the run could start its '
                    f'{durability.durable_unit_plural} in a different order and read the recorded result of another '
                    f'{unit} (see https://github.com/pydantic/pydantic-ai/issues/16537). Run the work in the tool call '
                    'itself instead.'
                )
        # Read via `__dict__`, like `_cancellation` in `cancel`: the registry never crosses a durable boundary.
        registry: InFlightRegistry | None = self.__dict__.get('_in_flight')
        if registry is None:
            raise UserError(
                '`ctx.in_flight` is only available during an agent run (from tools or capability hooks) in the same '
                'process as the run itself. This `RunContext` has no run to track work for.'
            )
        return registry

    def remaining_time(self) -> float | None:
        """Return the seconds left until [`deadline`][pydantic_ai.tools.RunContext.deadline], or `None` if the run has none.

        Negative once the deadline has passed. Inside a durable workflow, the time is read from the
        engine's replay-safe clock (such as `workflow.now()` on Temporal).
        """
        if self.deadline is None:
            return None
        return (self.deadline - current_run_clock()()).total_seconds()

    __repr__ = _utils.dataclasses_no_defaults_repr


_run_context_init = RunContext.__init__


@wraps(_run_context_init)
def _run_context_init_with_capability_loaded(
    self: RunContext[Any], *, capability_loaded: bool | None = None, **kwargs: Any
) -> None:
    if capability_loaded is not None:
        warnings.warn(
            '`capability_loaded` is deprecated, use `capability_active` instead: the value is `True` for an '
            'always-on capability that was never loaded.',
            PydanticAIDeprecationWarning,
            stacklevel=2,
        )
        kwargs.setdefault('capability_active', capability_loaded)
    _run_context_init(self, **kwargs)


# Wrapping the generated `__init__` rather than keeping an `InitVar` field: on Python 3.13+
# `dataclasses.replace()` round-trips every init-only variable through `getattr`, which would fire
# the deprecation warning on each of the run's internal `replace(ctx, ...)` calls. A non-field
# keyword is invisible to `replace()`, and `@wraps` keeps `inspect.signature` resolving to the real
# one. `TemporalRunContext` defines its own `__init__` and is unaffected either way.
RunContext.__init__ = _run_context_init_with_capability_loaded


def permission_layers(ctx: RunContext[Any]) -> list[dict[str, Any]] | None:
    """Private: the managed permission layers the current tool call carries, `None` when none were set."""
    holder = getattr(ctx, '_permission_layers', None)
    return holder.layers if isinstance(holder, _PermissionLayers) else None


def set_permission_layers(ctx: RunContext[Any], layers: list[dict[str, Any]]) -> None:
    """Private: carry `layers` into the durable units the current tool call starts."""
    ctx._permission_layers.layers = layers  # pyright: ignore[reportPrivateUsage]


def with_tool_name_path(ctx: RunContext[AgentDepsT], path: ToolNamePath) -> RunContext[AgentDepsT]:
    """A copy of the context with the given tool name path.

    Not `dataclasses.replace`, which rebuilds the context from its dataclass fields: a custom
    `TemporalRunContext` subclass keeps the extra keys its payload adds outside them.
    """
    return _utils.replace_no_init(ctx, _tool_name_path=path)


def with_tool_name_layer(ctx: RunContext[AgentDepsT], layer: str | Mapping[str, str]) -> RunContext[AgentDepsT]:
    """The context to list a wrapped toolset's tools with, for a wrapper that prefixes or renames them."""
    return with_tool_name_path(ctx, (*ctx._tool_name_path, layer))  # pyright: ignore[reportPrivateUsage]


def without_tool_name_path(ctx: RunContext[AgentDepsT]) -> RunContext[AgentDepsT]:
    """The context to hand user code that runs while tools are listed, without the listing's tool name path."""
    return with_tool_name_path(ctx, ()) if ctx._tool_name_path else ctx  # pyright: ignore[reportPrivateUsage]


def find_durability(capability: AbstractCapability[Any] | None) -> BaseDurabilityCapability[object] | None:
    """The durability capability in a capability tree, if any.

    Looked up through `sys.modules` like `RunContext.realtime`: without the module, no durability capability exists.
    """
    durable_exec = sys.modules.get('pydantic_ai.durable_exec._base')
    if durable_exec is None or capability is None:
        return None
    base: type[BaseDurabilityCapability[object]] = durable_exec.BaseDurabilityCapability
    return base._find_in(capability)  # pyright: ignore[reportPrivateUsage]


def check_realtime_durability(capabilities: Sequence[AbstractCapability[Any]]) -> None:
    """Let a durability capability in these trees refuse a realtime session, or the signaling for one, in its container's code."""
    for capability in capabilities:
        if (durability := find_durability(capability)) is not None:
            durability._check_realtime()  # pyright: ignore[reportPrivateUsage]


_IN_DURABLE_UNIT: ContextVar[bool] = ContextVar('pydantic_ai.durable_exec.in_durable_unit', default=False)


def in_durable_unit() -> bool:
    """Whether the current task is running a durable unit's body, set by `CallableOperationBackend`.

    In-process engines need it where their own container check stays true inside a unit (Prefect's
    `FlowRunContext` is set inside a task), so a `DurableWorkspace` call or a capability's durable
    operation called from a tool goes direct. Every engine also sets it around a model unit, so an
    `OpenAIResponsesModel` uses HTTP unless it can borrow an explicit outer model or agent scope's
    WebSocket on the same event loop.
    """
    return _IN_DURABLE_UNIT.get()


@contextmanager
def durable_unit_scope() -> Generator[None]:
    """Mark the current task as running a durable unit's body.

    `CallableOperationBackend` enters it around every unit. A `RegisteredOperationBackend` enters it
    around its worker-side handler, so a nested durable operation called from inside the unit (a
    `DurableWorkspace` call, a capability's durable operation called from a tool) runs directly
    instead of scheduling a second unit.
    """
    token = _IN_DURABLE_UNIT.set(True)
    try:
        yield
    finally:
        _IN_DURABLE_UNIT.reset(token)


_CURRENT_RUN_CONTEXT: ContextVar[RunContext[Any] | None] = ContextVar(
    'pydantic_ai.current_run_context',
    default=None,
)
"""Context variable storing the current [`RunContext`][pydantic_ai.tools.RunContext]."""

CURRENT_RUN_CONTEXT_VAR = _CURRENT_RUN_CONTEXT
"""The variable `set_current_run_context` sets, for code that copies context variables between tasks and must leave it
alone."""


def get_current_run_context() -> RunContext[Any] | None:
    """Get the current run context, so code without a `RunContext` argument can find the run it belongs to.

    It is set for the whole agent run once `wrap_run` calls its handler: the run's other hooks, tools, output
    validators, history processors and event stream handlers see it, and so does any task they start, which
    inherits it. Each of the run's steps makes the run's own context current for its duration, so a step sees its own
    run even when the caller advances several runs from one task. `wrap_run` gets `ctx` as an argument, and before it
    calls its handler there is no current run context, so a durable operation it calls there without a `RunContext`
    runs inline. Where a step has a context of its own (a model request, a tool call),
    that step's context is current for its duration. A run started inside another, such as a sub-agent run from a
    tool, sees its own context and restores the outer run's when it ends. Inside a durable execution unit (a Temporal
    activity, a DBOS step, ...) it's the context the unit was given.

    Returns:
        The current [`RunContext`][pydantic_ai.tools.RunContext], or `None` outside an agent run.
    """
    return _CURRENT_RUN_CONTEXT.get()


_TOOL_FUNCTION_RUN_CONTEXT: ContextVar[RunContext[Any] | None] = ContextVar(
    'pydantic_ai.tool_function_run_context',
    default=None,
)
"""The run context that was current when the running tool function was called, if any; see `current_enclosing_runs`."""


CALLER_BLOCK_RUN_VAR: ContextVar[RunContext[Any] | None] = ContextVar('pydantic_ai.caller_block_run', default=None)
"""The run whose `iter()` or `run_stream()` block the code holding this context is in, rather than a step of the run.

Tasks created in the block inherit it. `run_step_scope` clears it for a step."""


def current_enclosing_runs() -> tuple[RunContext[Any], ...]:
    """The contexts of the runs a run started now is started in, outermost first: the current one and its own.

    A run started by a run's own steps and hooks is started in it. A run a tool function starts, such as a
    sub-agent it delegates to, is started in none of them, and neither is one the application starts in the caller's
    block of an `iter()` or `run_stream()`, in a task created there, or after that run (it is started only in the runs
    that run was started in, so a hook's own nested run keeps its hook's run): it may send its requests to
    another model or provider, which a credential the enclosing runs' capabilities add must not reach.
    """
    current = _CURRENT_RUN_CONTEXT.get()
    if current is None or _in_tool_function(current, _TOOL_FUNCTION_RUN_CONTEXT.get()):
        return ()
    if current is CALLER_BLOCK_RUN_VAR.get():
        return current._enclosing_runs  # pyright: ignore[reportPrivateUsage]
    return (*current._enclosing_runs, current)  # pyright: ignore[reportPrivateUsage]


def _in_tool_function(current: RunContext[Any], marked: RunContext[Any] | None) -> bool:
    """Whether `current` is the context of the tool call `marked` marks, or a copy of it, as a durable unit makes."""
    if marked is None:
        return False
    return current is marked or (
        current.run_id is not None and (current.run_id, current.tool_call_id) == (marked.run_id, marked.tool_call_id)
    )


@contextmanager
def tool_function_scope() -> Generator[None]:
    """Mark the current run context as the one a tool function is called in, for `current_enclosing_runs`.

    Restored by setting the previous value rather than with a `reset` token: an abandoned tool coroutine is closed
    in whatever `Context` collects it, where a token from the call's own `Context` raises.
    """
    previous = _TOOL_FUNCTION_RUN_CONTEXT.get()
    _TOOL_FUNCTION_RUN_CONTEXT.set(_CURRENT_RUN_CONTEXT.get())
    try:
        yield
    finally:
        _TOOL_FUNCTION_RUN_CONTEXT.set(previous)


_GUARDED_TOOL_CALL: ContextVar[RunContext[Any] | None] = ContextVar('_GUARDED_TOOL_CALL', default=None)


@contextmanager
def guarding_tool_call(guarded: RunContext[Any]) -> Generator[None]:
    """Give the contexts of `guarded`'s tool call the guards of `guarded` while it runs in a durable unit.

    A tool and the capability hooks around its call each get their own copy of the run's context, so a unit that
    runs the call can't guard the copy the tool gets; their `enqueue`, `emit`, `cancel` and `request_compaction`
    use the guards of the context set here instead, when they're for the same run and tool call.
    """
    token = _GUARDED_TOOL_CALL.set(guarded)
    try:
        yield
    finally:
        _GUARDED_TOOL_CALL.reset(token)


@contextmanager
def set_current_run_context(run_context: RunContext[Any] | None) -> Generator[None]:
    """Context manager to set the current run context.

    Args:
        run_context: The run context to set as current, or `None` to run without one.

    Yields:
        None
    """
    token = _CURRENT_RUN_CONTEXT.set(run_context)
    try:
        yield
    finally:
        _CURRENT_RUN_CONTEXT.reset(token)


ContextValues: TypeAlias = Sequence[tuple[ContextVar[Any], Any]]
"""Context variable values to make current together, like those a run's `wrap_run` and `before_run` set."""


class RunStepValues(list[tuple[ContextVar[Any], Any]]):
    """A run's own `wrap_run` and `before_run` values, kept as its steps last left them (see `run_step_scope`)."""

    applied: bool = False
    """Whether a step of the run has had these applied, because another run's values were current."""


RUN_STEP_VALUES_VAR: ContextVar[RunStepValues | None] = ContextVar('pydantic_ai.run_step_values', default=None)
"""The current run's own `RunStepValues`: which run's values the context holds, by the identity of that list."""

_APPLIED_STEP_VALUES: ContextVar[RunStepValues | None] = ContextVar('pydantic_ai.applied_step_values', default=None)
"""The `RunStepValues` a `run_step_scope` this context is in applied: scopes nested in it find the step's values current."""


@contextmanager
def run_step_scope(run_context: RunContext[Any] | None, context_values: ContextValues = ()) -> Generator[None]:
    """Make `run_context`, and the run's `context_values` where needed, current for one of its steps.

    `context_values` are the values the run's `wrap_run` and `before_run` set: applied again for a step, never by
    running those hooks again. Where the run is already current, as for a run advanced on its own or a scope nested in
    one of its steps, the context already holds its values and nothing is applied, so a value a step sets stays current
    after it, as without this scope. Once the run's values have been applied over another run's, its own list is the
    latest, so they are applied again for each step that isn't nested in one of its steps that applied them. Which run's
    values the context holds is told by the identity of the run's own list (`RUN_STEP_VALUES_VAR`), not by its `run_id`,
    which two live runs can share. Where another run is current, as when the caller advances several runs from one task,
    the step gets this run's values, and what was current before is restored after it. Either way, as the step ends, the
    values it leaves current are kept in `context_values` when that's the run's own list and the context still holds it,
    for its later steps and post-run hooks. Without a `run_context`, the current run context is left as it is.

    Restored by `reset` where possible. A step closed in a different `Context` than it was entered in, as a Temporal
    workflow evicted mid-step is, sets the values that were current before it back instead, where `reset` raises.
    """
    run_values = context_values if isinstance(context_values, RunStepValues) else None
    holds_own = run_values is not None and RUN_STEP_VALUES_VAR.get() is run_values
    # Once this run's values have been applied over another run's, the context can hold its marker with values older
    # than its list, as when a run opened after it closes and restores what was current before: only a scope nested in
    # one of its applying scopes finds the latest values current then.
    nested = run_values is not None and _APPLIED_STEP_VALUES.get() is run_values
    if run_values is not None and holds_own and (not run_values.applied or nested):
        applied: list[tuple[ContextVar[Any], Any]] = []
    else:
        applied = list(context_values)
        if run_values is not None:
            # The run's own values: mark the step as this run's, for scopes nested in it and for keeping its values.
            run_values.applied = True
            applied += [(RUN_STEP_VALUES_VAR, run_values), (_APPLIED_STEP_VALUES, run_values)]
    values = (
        [*applied, (_CURRENT_RUN_CONTEXT, run_context), (CALLER_BLOCK_RUN_VAR, None)]
        if run_context is not None
        else applied
    )
    entered = [(var, _value_before(var), var.set(value)) for var, value in values]
    try:
        # A run's steps are the framework's code, also in a run a capability's tool or hook started.
        with operator_scope():
            yield
    finally:
        # Only where the context still holds this run's values: not in another `Context` the step was closed in.
        if (run_values := RUN_STEP_VALUES_VAR.get()) is not None and run_values is context_values:
            _keep_current_values(run_values)
        for var, before, token in reversed(entered):
            _restore_context_var(var, before, token)


def _keep_current_values(context_values: RunStepValues) -> None:
    for index, (var, _) in enumerate(context_values):
        if (value := _value_before(var)) is not _NO_VALUE:
            context_values[index] = (var, value)


_NO_VALUE: Any = object()
"""What `_value_before` returns for a variable with neither a value nor a default."""


def _value_before(var: ContextVar[Any]) -> Any:
    try:
        return var.get()
    except LookupError:
        return _NO_VALUE


def _restore_context_var(var: ContextVar[Any], before: Any, token: Token[Any]) -> None:
    try:
        var.reset(token)
    except ValueError:
        # Created in another `Context`: set the value that was current before back in this one, even where that was
        # only the variable's default, so the step's value doesn't stay. A variable that had neither a value nor a
        # default can't be unset, so it keeps the step's.
        if before is not _NO_VALUE:
            var.set(before)


def capability_ceiling(
    capability: AbstractCapability[Any], capability_id: str | None, hook: _CapabilityHook | None = None
) -> tuple[str, _messages.Authority] | None:
    """`capability`, named `capability_id` or else by its class, with its authority, when that's below `'operator'`.

    `None` for a capability at `'operator'`, and, for its hook `hook`, for an app-facing callback capability such as
    `Hooks`, whose functions are the application's own, unless a wrapper around it overrides `hook` with code of its
    own.
    """
    if hook is not None and capability._runs_app_callbacks(hook):  # pyright: ignore[reportPrivateUsage]
        return None
    ceiling = capability._effective_authority  # pyright: ignore[reportPrivateUsage]
    if ceiling == 'operator':
        return None
    # Without an id, its class names it: not a stable key, so it owns no conversation (see `UnownedCapabilityId`).
    return capability_id or UnownedCapabilityId(type(capability).__name__), ceiling


def running_capability_code(ctx: RunContext[Any], hook: _CapabilityHook | None = None) -> AbstractContextManager[None]:
    """Run what's inside as the code of the capability `ctx` is attributed to: its hook `hook`, or other code it runs.

    Below `'operator'`, a `SystemPromptPart` built inside, or in a task started inside, carries the capability's id and
    authority as its `source` (see `_capability_code`). Anywhere else, what's inside runs as the operator's code. When
    the operator's code is already running, as it is in a run whose capabilities are all at `'operator'`, there's
    nothing to switch, so nothing is entered.
    """
    held = ctx._held_ceiling(hook)  # pyright: ignore[reportPrivateUsage]
    if held is None and running_capability() is None:
        return nullcontext()
    return capability_code(held)


def in_operator_scope(handler: Callable[_HandlerP, Awaitable[_HandlerT]]) -> Callable[_HandlerP, Awaitable[_HandlerT]]:
    """`handler`, which a capability's `wrap_*` hook calls, run as the framework's code rather than the capability's."""

    async def call(*args: _HandlerP.args, **kwargs: _HandlerP.kwargs) -> _HandlerT:
        with operator_scope():
            return await handler(*args, **kwargs)

    return call


@asynccontextmanager
async def entered_in_run_step(
    context_manager: AbstractAsyncContextManager[_EnteredT],
    run_context: RunContext[Any] | None,
    context_values: ContextValues = (),
) -> AsyncGenerator[_EnteredT]:
    """Enter and exit `context_manager` each as a step of the run, leaving the block in between as it was.

    For something a run's setup enters and its teardown exits, like the run's toolset, when the block in between hands
    control back to the caller. See `run_step_scope`.
    """
    with run_step_scope(run_context, context_values):
        entered = await context_manager.__aenter__()
    try:
        yield entered
    except BaseException as exc:
        with run_step_scope(run_context, context_values):
            suppress = await context_manager.__aexit__(type(exc), exc, exc.__traceback__)
        if not suppress:
            raise
    else:
        with run_step_scope(run_context, context_values):
            await context_manager.__aexit__(None, None, None)


def swap_current_run_context(run_context: RunContext[Any] | None) -> RunContext[Any] | None:
    """Make `run_context` the current run context and return the one it replaced.

    For a scope that can be closed in a different `Context` than it was entered in, where
    `set_current_run_context`'s `reset` raises:
    restore by swapping the returned context back in.
    """
    previous = _CURRENT_RUN_CONTEXT.get()
    _CURRENT_RUN_CONTEXT.set(run_context)
    return previous


_CURRENT_REQUEST_ATTEMPT: ContextVar[int] = ContextVar('pydantic_ai.current_request_attempt', default=1)
"""The [`attempt`][pydantic_ai.models.ModelRequestContext.attempt] at the request step a model is called for.

A model's `request` and `request_stream` don't take the request context, so the agent graph sets this around
calling it, for a model that needs the attempt, like a durable model that carries it into its durable unit.
"""


def get_current_request_attempt() -> int:
    """The attempt at the request step the current model call is for, `1` outside an agent run's request."""
    return _CURRENT_REQUEST_ATTEMPT.get()


@contextmanager
def set_current_request_attempt(attempt: int) -> Generator[None]:
    """Make `attempt` the attempt at the request step that `get_current_request_attempt` returns."""
    token = _CURRENT_REQUEST_ATTEMPT.set(attempt)
    try:
        yield
    finally:
        _CURRENT_REQUEST_ATTEMPT.reset(token)
