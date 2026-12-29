from __future__ import annotations

import inspect
import warnings
from abc import ABC
from collections import Counter
from collections.abc import AsyncIterable, Awaitable, Callable, Collection, Generator, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from datetime import datetime
from functools import lru_cache
from itertools import chain
from typing import TYPE_CHECKING, Any, ClassVar, Final, Generic, Literal, Self, TypeAlias, cast, get_args

from pydantic import ValidationError
from typing_extensions import TypedDict, deprecated

from pydantic_ai import _utils
from pydantic_ai._capability_loads import deferred_capability_ids, keep_revocations_after_processing
from pydantic_ai._capability_state import refusing_state_in_for_run
from pydantic_ai._enqueue import emptied_standing_statements, hold_added_messages, snapshot_messages
from pydantic_ai._history_mirroring import keep_mirroring
from pydantic_ai._instructions import (
    AgentInstruction,
    AgentInstructions,
    SourcedInstruction,
    lowered_block_id,
    normalize_instructions,
    sourced_instruction,
)
from pydantic_ai._telemetry import RESERVED_NAMESPACE_ROOTS
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import (
    AgentStreamEvent,
    Authority,
    CapabilityInstructionSource,
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    UserContent,
    _lower_authority,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.tools import (
    AgentDepsT,
    AgentNativeTool,
    DeferredToolRequests,
    DeferredToolResults,
    RunContext,
    SystemPromptFunc,
    ToolDefinition,
)
from pydantic_ai.toolsets import AbstractToolset, AgentToolset
from pydantic_ai.toolsets._definition_authority import GateWording
from pydantic_ai.workspaces import Workspace, WorkspaceBackend, WorkspaceRef

from ._merge import merge_capability_fields
from ._on_event import collect_on_event_methods, marked_listens_to
from ._resolutions import record_resolution

if TYPE_CHECKING:
    from pydantic_ai import _agent_graph
    from pydantic_ai.agent.abstract import AbstractAgent, AgentModelSettings
    from pydantic_ai.capabilities.compaction import CompactionRequest, CompactionResult
    from pydantic_ai.capabilities.prefix_tools import PrefixTools
    from pydantic_ai.durable_exec import DurabilityEngineSpec
    from pydantic_ai.models import (
        KnownModelName,
        Model,
        ModelRequestContext,
        ModelResolutionContext,
        ModelSelectionContext,
    )
    from pydantic_ai.output import OutputContext
    from pydantic_ai.result import FinalResult
    from pydantic_ai.run import AgentRunResult
    from pydantic_ai.settings import ModelSettings
    from pydantic_graph import End


class _RunIdInputs(TypedDict):
    prompt: str | Sequence[UserContent] | None
    messages: list[ModelMessage]
    message_history_ids: list[tuple[str | None, str | None]]
    conversation_id: str | None
    deps: object
    metadata: dict[str, object] | None


_RunIdInputsFactory: TypeAlias = Callable[[], _RunIdInputs]


# --- Handler type aliases for use in hook method signatures ---
# These make it easier to write correct type annotations when subclassing AbstractCapability.

AgentNode: TypeAlias = '_agent_graph.AgentNode[AgentDepsT, Any]'
"""Type alias for an agent graph node (`UserPromptNode`, `ModelRequestNode`, `CallToolsNode`)."""

NodeResult: TypeAlias = '_agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]'
"""Type alias for the result of executing an agent graph node: either the next node or `End`."""

WrapRunHandler: TypeAlias = 'Callable[[], Awaitable[AgentRunResult[Any]]]'
"""Handler type for [`wrap_run`][pydantic_ai.capabilities.AbstractCapability.wrap_run]."""

WrapNodeRunHandler: TypeAlias = 'Callable[[_agent_graph.AgentNode[AgentDepsT, Any]], Awaitable[_agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]]]'
"""Handler type for [`wrap_node_run`][pydantic_ai.capabilities.AbstractCapability.wrap_node_run]."""

WrapModelRequestHandler: TypeAlias = 'Callable[[ModelRequestContext], Awaitable[ModelResponse]]'
"""Handler type for [`wrap_model_request`][pydantic_ai.capabilities.AbstractCapability.wrap_model_request]."""

ModelSelection: TypeAlias = 'Model | KnownModelName | str'
"""A concrete model selection, before model ID resolution."""

ModelSelector: TypeAlias = 'Callable[[ModelSelectionContext[AgentDepsT]], ModelSelection | Awaitable[ModelSelection]]'
"""A sync or async per-step model selector."""

AgentModel: TypeAlias = 'ModelSelection | ModelSelector[AgentDepsT]'
"""A static model selection or a callable evaluated for every request step."""

RawToolArgs: TypeAlias = str | dict[str, Any]
"""Type alias for raw (pre-validation) tool arguments."""

ValidatedToolArgs: TypeAlias = dict[str, Any]
"""Type alias for validated tool arguments."""

WrapToolValidateHandler: TypeAlias = Callable[[RawToolArgs], Awaitable[ValidatedToolArgs]]
"""Handler type for [`wrap_tool_validate`][pydantic_ai.capabilities.AbstractCapability.wrap_tool_validate]."""

WrapToolExecuteHandler: TypeAlias = Callable[[ValidatedToolArgs], Awaitable[Any]]
"""Handler type for [`wrap_tool_execute`][pydantic_ai.capabilities.AbstractCapability.wrap_tool_execute]."""

RawOutput: TypeAlias = str | dict[str, Any]
"""Type alias for raw output data (text or tool args)."""

WrapOutputValidateHandler: TypeAlias = Callable[[RawOutput], Awaitable[Any]]
"""Handler type for wrap_output_validate."""

WrapOutputProcessHandler: TypeAlias = Callable[[Any], Awaitable[Any]]
"""Handler type for wrap_output_process."""

CapabilityPosition = Literal['outermost', 'innermost']
"""Position tier for a capability in the middleware chain.

- `'outermost'`: in the outermost tier, before all non-outermost capabilities.
  Multiple capabilities can declare `'outermost'`; original list order breaks ties
  within the tier, and `wraps`/`wrapped_by` edges refine order further.
- `'innermost'`: in the innermost tier, after all non-innermost capabilities.
  Same tie-breaking rules apply.
"""

CapabilityRef: TypeAlias = 'type[AbstractCapability[Any]] | AbstractCapability[Any]'
"""Reference to a capability — either a type (matches all instances of that type) or a specific instance (matches by identity)."""


CapabilityDescription = str | SystemPromptFunc[AgentDepsT]
"""Capability description: a static string, or a function (sync/async, with or without
[`RunContext`][pydantic_ai.tools.RunContext]) that returns one.

For dynamic descriptions, return a callable from
[`get_description`][pydantic_ai.capabilities.AbstractCapability.get_description] rather than
having the method itself take `RunContext`.
"""

_REALTIME_UNCALLED_HOOKS: tuple[str, ...] = (
    'before_node_run',
    'after_node_run',
    'wrap_node_run',
    'on_node_run_error',
    'before_model_request',
    'prepare_model_request',
    'after_model_request',
    'wrap_model_request',
    'on_model_request_error',
    'compact_history',
    'get_wrapper_model',
    'resolve_model_settings',
    'before_output_validate',
    'after_output_validate',
    'wrap_output_validate',
    'on_output_validate_error',
    'before_output_process',
    'after_output_process',
    'wrap_output_process',
    'on_output_process_error',
    # A session doesn't collect state yet: https://github.com/pydantic/pydantic-ai/issues/18593
    'get_state',
)
"""Hooks a realtime session never calls: it has no graph nodes, no per-request boundary, and no output stage.

KEEP IN SYNC with the hook table in `docs/realtime/capabilities.md`.
"""


@dataclass
class CapabilityOrdering:
    """Ordering constraints for a capability within a combined capability chain.

    Capabilities follow middleware semantics: the first capability in the list is the
    **outermost** layer, wrapping all others. Declare ordering constraints via
    [`get_ordering`][pydantic_ai.capabilities.AbstractCapability.get_ordering]
    to control a capability's position in the chain regardless of how the user lists them.

    When a [`CombinedCapability`][pydantic_ai.capabilities.CombinedCapability] is
    constructed, it topologically sorts its children to satisfy these constraints,
    preserving user-provided order as a tiebreaker.
    """

    position: CapabilityPosition | None = None
    """Fixed position in the chain, or `None` for user-provided order."""

    wraps: Sequence[CapabilityRef] = ()
    """This capability wraps around (is outside of) these capabilities in the middleware chain.

    Each entry can be a capability **type** (matches all instances of that type via `issubclass`)
    or a specific capability **instance** (matches by identity via `is`).

    Note: instance refs use identity (`is`) matching, so if a capability's
    [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run] returns a
    new instance, refs to the original will no longer match. Use type refs
    when the target capability uses per-run state isolation.
    """

    wrapped_by: Sequence[CapabilityRef] = ()
    """This capability is wrapped by (is inside of) these capabilities in the middleware chain.

    Each entry can be a capability **type** (matches all instances of that type via `issubclass`)
    or a specific capability **instance** (matches by identity via `is`).

    Note: instance refs use identity (`is`) matching, so if a capability's
    [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run] returns a
    new instance, refs to the original will no longer match. Use type refs
    when the target capability uses per-run state isolation.
    """

    requires: Sequence[type[AbstractCapability[Any]]] = ()
    """These types must be present in the chain (no ordering implied)."""


_AUTHORITIES: Final[tuple[object, ...]] = get_args(Authority)


@dataclass(frozen=True)
class DurableTraits:
    """What a capability tells durable execution engines about itself.

    Returned by [`AbstractCapability.durable_traits`][pydantic_ai.capabilities.AbstractCapability.durable_traits].
    The defaults mean no special needs, so a capability that has none doesn't override it.
    """

    _: KW_ONLY

    replay_patches: tuple[str, ...] = ()
    """IDs of the replay patches the capability asks about, which a run asks in a fixed order before any is used.

    List only patches first asked at the start of a run, or new ones. Moving an already-released patch that is asked
    later in a run here changes where a recorded run asked it, so it needs its own change, tested against a run
    recorded before it.
    """

    deferred_replay_patches: tuple[str, ...] = ()
    """IDs of replay patches the run asks as it starts only when the capability is deferred, after `replay_patches`.

    For a patch the capability first asks when it's loaded mid-run, such as in `on_activate` doing what `before_run`
    does for a copy that missed it. The run asks it at its start instead, so an engine that resumes a run in a later
    attempt finds the answer the first attempt recorded. Deferred means loaded on demand: with the capability's own
    [`defer_loading`][pydantic_ai.capabilities.AbstractCapability.defer_loading], a wrapper's, or as a member of a
    deferred group, whose own `defer_loading` is `False`. A capability that's always on doesn't ask them up front.
    """

    runs_concurrent_work: bool = False
    """Whether the capability runs durable work alongside the run's own, such as a parallel guard or sub-agents.

    An engine that identifies units by start order gives that work units of its own, or runs it one at a time where
    it can't (see [`dispatch_concurrent_unit`][pydantic_ai.durable_exec.BaseDurabilityCapability.dispatch_concurrent_unit]).
    """

    operations_need_id: bool = True
    """Whether binding the capability's durable operations needs an `id`.

    `False` binds no durable operations for an id-less instance, so the capability must reject its own id-less runs
    inside a durable container.
    """

    safe_at_runtime: bool = False
    """Whether the capability can always be added per run when a durability capability is bound, as
    [`Instrumentation`][pydantic_ai.capabilities.Instrumentation] can.

    `True` skips the engines' structural check of a per-run capability (executing toolsets, `@durable_operation`
    methods, toolset wrapping, a workspace, or choosing or wrapping the model).
    """


@dataclass(frozen=True)
class _LoweredInstructionSource(Generic[AgentDepsT]):
    """A capability whose instructions are below `'operator'` authority, stated in history as one block."""

    capability: AbstractCapability[AgentDepsT]
    own: bool = True
    """Whether the block includes the capability's own `get_instructions()`, which an overriding wrapper or container
    replaces; its toolsets' instructions are always included."""
    gate: AbstractCapability[AgentDepsT] | None = None
    """The deferred group holding the block back: it is stated only once that group is loaded."""


@dataclass(frozen=True)
class _StateSource(Generic[AgentDepsT]):
    """The state one capability states this request, with the authority it states it at."""

    capability: AbstractCapability[AgentDepsT]
    state: Mapping[str, Any]
    authority: Authority
    on_change: Literal['append', 'rewrite'] | None = None
    """How the history keeps a changed value, when it isn't the capability's own `_state_on_change`, as for a
    `@capability.state` function's."""


def merged_state(
    getters: Sequence[Callable[[], Mapping[str, Any] | None | Awaitable[Mapping[str, Any] | None]]],
) -> Mapping[str, Any] | None | Awaitable[Mapping[str, Any] | None]:
    """What `getters` return, merged in order, later keys winning: sync if every one is, otherwise an awaitable.

    So a container or a `Capability` relaying sync state stays sync for an override that calls `super().get_state()`.
    Each getter is called only once the ones before it are done, so an error or a cancellation never leaves a later
    getter's coroutine unawaited.
    """
    resolved: list[Mapping[str, Any] | None] = []
    for index, get in enumerate(getters):
        state = get()
        if inspect.isawaitable(state):
            return _merged_later(resolved, state, getters[index + 1 :])
        resolved.append(state)
    return _merge(resolved)


async def _merged_later(
    resolved: list[Mapping[str, Any] | None],
    pending: Awaitable[Mapping[str, Any] | None],
    getters: Sequence[Callable[[], Mapping[str, Any] | None | Awaitable[Mapping[str, Any] | None]]],
) -> Mapping[str, Any] | None:
    resolved = [*resolved, await pending]
    for get in getters:
        resolved.append(await _utils.await_maybe(get()))
    return _merge(resolved)


def _merge(states: Sequence[Mapping[str, Any] | None]) -> Mapping[str, Any] | None:
    merged: dict[str, Any] = {}
    for state in states:
        merged.update(state or {})
    return merged or None


def _state_context(ctx: RunContext[AgentDepsT], capability: AbstractCapability[AgentDepsT]) -> RunContext[AgentDepsT]:
    """`ctx` for `capability`'s `get_state`: attributed to it, unless `ctx` is a capability's with less authority.

    A wrapper hands its context to the tree it wraps, so what that tree's `get_state` enqueues is held to the wrapper's
    authority, as what its hooks enqueue is: attributing the context to a capability inside never raises it.
    """
    owner = ctx._capability  # pyright: ignore[reportPrivateUsage]
    authority = capability._effective_authority  # pyright: ignore[reportPrivateUsage]
    if owner is not None and _lower_authority(owner._effective_authority, authority) != authority:  # pyright: ignore[reportPrivateUsage]
        return ctx
    return ctx._attributed_to(capability)  # pyright: ignore[reportPrivateUsage]


_ModelRequestHook: TypeAlias = Literal[
    'process_history',
    'before_model_request',
    'prepare_model_request',
    'wrap_model_request',
    'after_model_request',
    'on_model_request_error',
    # Runs for each attempt at a request, and replaces the history it's sent with.
    'compact_history',
    # Not model request hooks, but they shape the request's tool definitions.
    'prepare_tools',
    'prepare_output_tools',
]
_RunHook: TypeAlias = Literal[
    'before_run',
    'after_run',
    'wrap_run',
    'before_node_run',
    'after_node_run',
    'wrap_node_run',
    'on_node_run_error',
    'on_run_error',
]
_OutputHook: TypeAlias = Literal[
    'before_output_validate',
    'after_output_validate',
    'wrap_output_validate',
    'on_output_validate_error',
    'before_output_process',
    'after_output_process',
    'wrap_output_process',
    'on_output_process_error',
]
_DeferredCallHook: TypeAlias = Literal[
    # The content of a result it supplies for a call reaches the model as the handler's own text.
    'handle_deferred_tool_calls',
]
_HeldHook: TypeAlias = _ModelRequestHook | _RunHook | _OutputHook | _DeferredCallHook
"""A hook in which what a capability below `'operator'` adds to the run's history, or the retry it asks for, is held to
its authority."""


def _held_to_ceiling(cap_ctx: RunContext[Any], hook: _HeldHook) -> tuple[str, Authority] | None:
    """The capability running `hook` with `cap_ctx` and its authority, when that's below `'operator'`.

    `None` for a capability at `'operator'`, and for an app-facing callback capability such as `Hooks`, whose
    functions are the application's own, unless a wrapper around it overrides `hook` with code of its own.
    """
    capability = cap_ctx._capability  # pyright: ignore[reportPrivateUsage]
    if capability is None or capability._runs_app_callbacks(hook):  # pyright: ignore[reportPrivateUsage]
        return None
    ceiling = capability._effective_authority  # pyright: ignore[reportPrivateUsage]
    if ceiling == 'operator':
        return None
    capability_id = cap_ctx._calling_capability_id() or type(capability).__name__  # pyright: ignore[reportPrivateUsage]
    return capability_id, ceiling


def _held_inside(cap_ctx: RunContext[Any]) -> frozenset[str]:
    """The run ids of the capabilities the one `cap_ctx` is attributed to holds, through wrappers and containers.

    A container a wrapper holds runs each child's hooks on its own, so a child below `'operator'` has what its hook adds
    held, and attributed to it, before the wrapper's hold sees the part: the wrapper's keeps that attribution. Each id
    is the one the child's own context names it by, as `_calling_capability_id` finds it.
    """
    capability = cap_ctx._capability  # pyright: ignore[reportPrivateUsage]
    # Only read for a held hook, which `_held_to_ceiling` finds only on a context attributed to its capability.
    assert capability is not None
    run_ids = {id(registered): run_id for run_id, registered in cap_ctx.capabilities.items()}
    return frozenset(
        run_id
        for held in _held_capabilities(capability)
        if held is not capability and (run_id := run_ids.get(id(held), held.id)) is not None
    )


async def _process_history_held(
    capability: AbstractCapability[AgentDepsT], ctx: RunContext[AgentDepsT], messages: list[ModelMessage]
) -> list[ModelMessage]:
    """`capability`'s `process_history`, with what it adds held to its authority below `'operator'`.

    The result replaces the run's history, so it's held, as what `before_model_request` adds to the request is, before
    it's written back.
    """
    held = _held_to_ceiling(ctx, 'process_history')
    if held is None:
        return await capability.process_history(ctx, messages)
    snapshot = snapshot_messages(messages)
    processed = await capability.process_history(ctx, messages)
    hold_added_messages(processed, snapshot, *held, inside=_held_inside(ctx))
    return processed


async def _compact_history_held(  # pyright: ignore[reportUnusedFunction]
    compact: Callable[[RunContext[AgentDepsT], CompactionRequest], Awaitable[CompactionResult | None]],
    ctx: RunContext[AgentDepsT],
    request: CompactionRequest,
) -> CompactionResult | None:
    """A capability's `compact_history`, run as `compact`, with what it adds held to its authority below `'operator'`.

    The history it returns replaces the run's, so it's held as what `process_history` returns is. Its own
    `CompactionResult.part`, the summary standing in for the history it replaced, is the one `CompactionPart` it can
    add: core checks that part as a compaction's, and a request-side one is sent as data with no authority. It may
    also put back an emptied copy of a dynamic system prompt's statement it was given (see
    `emptied_standing_statements`), which says nothing.
    """
    held = _held_to_ceiling(ctx, 'compact_history')
    if held is None:
        return await compact(ctx, request)
    snapshot = snapshot_messages(request.messages)
    result = await compact(ctx, request)
    if result is None:
        # Declining commits nothing, but the messages it was given are the run's history objects, and the next
        # capability is given them too: what it changed there in place, or added, is held as if it had compacted.
        hold_added_messages(request.messages, snapshot, *held, inside=_held_inside(ctx))
    else:
        from pydantic_ai.models import _leading_standing_system_prompt  # pyright: ignore[reportPrivateUsage]

        standing = _leading_standing_system_prompt(result.messages)
        allowed = [result.part, *emptied_standing_statements(standing, snapshot)]
        hold_added_messages(result.messages, snapshot, *held, allowed=allowed, inside=_held_inside(ctx))
    return result


_warned_replaced_instructions: set[str] = set()
"""The overriding capabilities and lowered capabilities whose replaced instructions were warned about, as their ids."""


class _CapabilityAuthority:
    """Declares `authority` for [`AbstractCapability`][pydantic_ai.capabilities.AbstractCapability].

    A plain class rather than a dataclass, so `authority` isn't a dataclass field of every capability: a capability
    sets it as a class attribute, or declares it as a field of its own, such as `LocalWorkspace(authority=...)`.
    """

    authority: Authority = 'operator'
    """The most [authority][pydantic_ai.messages.Authority] what this capability enqueues can carry.

    A [capability part](../capabilities/custom.md#capability-parts) it enqueues whose source has more authority
    than this is stored with a [`CapabilitySource`][pydantic_ai.messages.CapabilitySource] naming this capability
    and this authority instead, so it reaches the model with no more than that. It only ever lowers a part's
    authority: `'user'` puts what the capability says in the user's turn, labelled as attached on the user's behalf,
    and `'none'` frames it as data with a note naming the capability. Set it on a capability whose mid-conversation
    content you don't fully control, such as one built from a plugin or another team's code: as a class attribute of
    a subclass, or as a field of the capability's own. To lower one instance, use
    [`with_authority`][pydantic_ai.capabilities.AbstractCapability.with_authority]. The ceiling covers what the
    capability sends mid-conversation, including its tools' `ToolReturn.content`, its instructions, which below
    `'operator'` reach the model as [framed data](../capabilities/custom.md#lowered-instructions) instead of as
    instructions, and the tool definitions it supplies through `get_toolset`. Below `'operator'`, those tools share
    one gate tool and their catalog is stated as data. Tools added through `get_wrapper_toolset` stay native.
    Below `'operator'` its model request hooks can't write the model's turn either: a response
    they make up raises `UserError`, and a `ModelRetry` they raise sends its message as the capability's own text. It
    doesn't cap its tools' return values: review or leave those out yourself.

    A value that isn't an `Authority`, such as an identity provider's login URL in a field of the capability's own
    named `authority`, counts as `'none'`: what the capability enqueues and its instructions are framed as data, and
    its `get_toolset` tools are only offered through a gate tool. Give such a field another name to keep the
    capability at `'operator'`.

    For a workspace capability, such as [`LocalWorkspace`][pydantic_ai.capabilities.LocalWorkspace], it's also the
    default authority of the workspace's files. It can map paths to levels there, and then what the capability
    enqueues itself gets the working directory's level, `'.'`. A file another capability reads through a workspace carries the
    workspace's authority for that file, capped again by the reader's own `authority`.
    """


_EXECUTED_ARGS_HOOKS = ('before_tool_execute', 'wrap_tool_execute')
"""The hooks that can change the arguments a tool runs with, read by `_can_change_executed_args`."""

_VALIDATED_ARGS_HOOKS = ('before_tool_validate', 'wrap_tool_validate', 'after_tool_validate', 'on_tool_validate_error')
"""The hooks that can change the arguments validation produces, read by `_can_change_validated_args`."""


def _overrides_any(capability: object, base: type, hooks: tuple[str, ...]) -> bool:
    """Whether `capability` overrides any of `hooks` that `base` defines, on its class or assigned on the instance."""
    own: dict[str, object] = getattr(capability, '__dict__', {})
    return not own.keys().isdisjoint(hooks) or _class_overrides_any(type(capability), base, hooks)


@lru_cache
def _class_overrides_any(cls: type, base: type, hooks: tuple[str, ...]) -> bool:
    """The class part of `_overrides_any`, cached because every instrumented tool call asks for it."""
    return any(getattr(cls, hook) is not getattr(base, hook) for hook in hooks)


@dataclass(init=False)
class AbstractCapability(_CapabilityAuthority, ABC, Generic[AgentDepsT]):
    """Abstract base class for agent capabilities.

    A capability is a reusable, composable unit of agent behavior that can provide
    instructions, model settings, tools, and request/response hooks.

    Lifecycle: capabilities are passed to an [`Agent`][pydantic_ai.Agent] at construction time, where
    most `get_*` methods are called to collect static configuration (instructions, model
    settings, toolsets, native tools). When [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run]
    returns a replacement instance, that configuration is re-extracted from the replacement at run
    setup. The exception is
    [`get_wrapper_toolset`][pydantic_ai.capabilities.AbstractCapability.get_wrapper_toolset],
    which is always called per-run during toolset assembly, and
    [`get_wrapper_model`][pydantic_ai.capabilities.AbstractCapability.get_wrapper_model], called for every
    attempt at a model request. On each model request,
    [`wrap_model_request`][pydantic_ai.capabilities.AbstractCapability.wrap_model_request]
    encloses the complete dynamic lifecycle: `before_model_request` once, then each attempt at the
    request, which runs `prepare_model_request`, the model call with `on_model_request_error`
    recovery, and `after_model_request`. A request usually makes one attempt, and another each time a
    hook raises [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest].

    See the [capabilities documentation](../capabilities/overview.md) for built-in capabilities.

    `authority` (default `'operator'`) is the most [authority][pydantic_ai.messages.Authority] what the capability
    enqueues can carry: a [capability part](../capabilities/custom.md#capability-parts) whose source has more is
    stored with a [`CapabilitySource`][pydantic_ai.messages.CapabilitySource] at this level instead. Set it as a class
    attribute of a subclass or as a field of the capability's own, and lower one instance with
    [`with_authority`][pydantic_ai.capabilities.AbstractCapability.with_authority]. For a workspace capability, such as
    [`LocalWorkspace`][pydantic_ai.capabilities.LocalWorkspace], it's also the default authority of the workspace's
    files.

    [`get_serialization_name`][pydantic_ai.capabilities.AbstractCapability.get_serialization_name]
    and [`from_spec`][pydantic_ai.capabilities.AbstractCapability.from_spec] support
    YAML/JSON specs (via `Agent.from_spec`); they have
    sensible defaults and typically don't need to be overridden.
    """

    _one_per_agent: ClassVar[str | None] = None
    """A kind of capability an agent can hold only one of, counting a run's capabilities with its own.

    Internal, in-tree only. The durability capabilities set it, since an agent runs under one durable
    engine. The agent checks it before binding anything, so a configuration it refuses has not yet
    registered durable operations.
    """

    _telemetry_internal: ClassVar[bool] = False
    """Whether this is framework plumbing that the agent run span's `pydantic_ai.capabilities` leaves out.

    Internal, in-tree only. A private class that doesn't set it is recorded under the public class it
    extends when it has an `id`, and otherwise rolls up into the configured capability it's a piece of,
    so only set it on a capability the run adds for its own bookkeeping, which the user never configured
    and would only mistake for one of their own.
    """

    def _needs_replay_patch(self, ctx: RunContext[AgentDepsT], patch_id: str) -> bool:
        """Whether this run can use a declared patch. Checked before concurrent `for_run` hooks.

        Internal, in-tree only. The agent asks it before `for_run` to decide which declared patches to ask the engine,
        and a capability may ask it again in its own `for_run`, so both calls must give the same answer: the first
        ask for a patch has to come at the same point on every execution. Base it on what stays fixed for the run,
        like the configuration and what `ctx.durability` says the engine does, not on state that changes during it.
        """
        return True

    def durable_traits(self) -> DurableTraits:
        """What durable execution engines need to know about this capability before any run.

        Read when a durability capability binds to the agent, and when a run binds its capabilities before `for_run`.
        Return the same value for the same instance: it describes the capability, not a run. Engines walk the tree
        with [`apply`][pydantic_ai.capabilities.AbstractCapability.apply], so a container declares only its own
        traits, and a wrapper forwards the wrapped capability's, apart from `safe_at_runtime`.
        """
        return DurableTraits()

    @property
    def _cancellation_error_types(self) -> tuple[type[BaseException], ...]:
        """Exceptions the environment this capability integrates with cancels a run with from outside.

        Internal, in-tree only: durability capabilities report their
        [`DurabilityEngineSpec.cancellation_error_types`][pydantic_ai.durable_exec.DurabilityEngineSpec.cancellation_error_types]
        here, so the run can attach its state to them as it does to an external `CancelledError`.
        """
        return ()

    @property
    def _emits_app_events(self) -> bool:
        """Whether this app-facing capability may emit `CustomEvent`s while dispatching callbacks.

        A property rather than a flag so wrappers can derive it from the capability they wrap.
        """
        return False

    def _runs_app_callbacks(self, hook: _HeldHook) -> bool:
        """Whether this capability's `hook` runs only the application's own functions, as `Hooks` does.

        Those aren't held to the capability's authority. A wrapper's own override of `hook` is the wrapper's code.
        """
        return self._emits_app_events

    telemetry_namespace: ClassVar[str | None] = None
    """The capability's stable telemetry namespace: snake_case, dotted if it needs levels, such as `acme.no_deletes`.

    Shared by all instances of the class, and separate from the per-instance
    [`id`][pydantic_ai.capabilities.AbstractCapability.id]. It is stamped on the spans the capability records through
    [`RunContext.instrumentation`][pydantic_ai.tools.RunContext.instrumentation] as `pydantic_ai.capability.namespace`,
    and prefixes the capability's own trace attributes. Those attributes must
    start with `pydantic_ai.<namespace>.` for a capability that ships in Pydantic AI or the Pydantic AI Harness,
    and with `<namespace>.` for any other. Its first segment can't be `pydantic_ai` or a namespace of the
    OpenTelemetry attribute registry, such as `gen_ai`, `db` or `browser`.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        namespace = cls.__dict__.get('telemetry_namespace')
        # An empty namespace, or one with an empty dotted segment, would make the attribute prefix `.` or `acme..`. A
        # namespace under `pydantic_ai` or an OpenTelemetry registry root would claim keys that aren't the capability's.
        if namespace is not None and (
            not namespace or not all(namespace.split('.')) or namespace.split('.')[0] in RESERVED_NAMESPACE_ROOTS
        ):
            raise UserError(f'`{cls.__qualname__}` has an invalid `telemetry_namespace`: {namespace!r}.')

    _: KW_ONLY

    id: str | None = None
    """Optional identifier used to reference this capability within a run.

    Must be unique within a run, not per instance: it identifies the capability across the
    run — including the fresh instance a [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run]
    override may return — rather than a specific object.

    Required when `defer_loading=True`. If omitted for an always-on
    capability, the run derives a local id from the class name.
    """

    description: str | None = None
    """Description of the capability."""

    _authority_ceiling: Authority | None = field(default=None, init=False, repr=False)
    """The authority [`with_authority`][pydantic_ai.capabilities.AbstractCapability.with_authority] lowered this instance to.

    Not a constructor argument, so capabilities with their own `__init__` and their spec schemas are unaffected.
    """

    defer_loading: bool = False
    """If True, model-facing tools and instructions are hidden until the model explicitly
    loads the capability via the `load_capability` tool.

    Model settings and lifecycle hooks are registered during run setup, but only
    apply or fire once the capability is loaded. That includes `before_run` and `wrap_run`, which aren't run late for
    a capability loaded mid-run: set up and tear down what it needs in
    [`on_activate`][pydantic_ai.capabilities.AbstractCapability.on_activate] and
    [`on_deactivate`][pydantic_ai.capabilities.AbstractCapability.on_deactivate], which fire at the load.

    A [`get_wrapper_toolset`][pydantic_ai.capabilities.AbstractCapability.get_wrapper_toolset]
    wrapper applies before the load too, so one that hides or guards the agent's tools keeps
    doing so; the tools it adds stay hidden until the load.

    Wrapping or merging a deferred capability keeps it deferred: a
    [`WrapperCapability`][pydantic_ai.capabilities.WrapperCapability] given an `id` of its own over
    one is deferred under that `id`, and capabilities merged under one `id` are deferred if any of
    them is.

    Requires a stable [`id`][pydantic_ai.capabilities.AbstractCapability.id] so
    message history can identify the capability. A
    [`description`][pydantic_ai.capabilities.AbstractCapability.description] or
    [`get_description`][pydantic_ai.capabilities.AbstractCapability.get_description]
    override is optional and only adds routing context to the load catalog.
    """

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Combine capabilities that resolved to the same `id` into the one the run will use.

        Two capabilities under one `id` name the same thing, so exactly one of them can be what
        that `id` refers to. The default merges them field by field: a value only one of them
        states is kept, and a value both state takes the later one.

        That default needs no thought from most capabilities, because it follows from the `id`.
        Declaring a default `id` *is* the statement that an agent has one of these, so a repeat is
        one configuration stated twice and merging is what it meant. A capability that can
        legitimately appear several times declares no default `id` instead -- and then this is
        never reached, because the run tells anonymous capabilities apart itself, and an `id` the
        *user* passed to such a capability is a name they chose, so passing it twice is reported as
        a collision rather than merged.

        Override it when composing takes more than merging fields: `NativeOrLocalTool` rebuilds its
        native tool from the merged configuration, because that tool, not the capability, is what
        reaches the provider.

        Only reached *within* one layer: a capability supplied for a run overrides its agent-level
        namesake outright rather than composing with it, unless it
        [`is_bundled_default`][pydantic_ai.capabilities.AbstractCapability.is_bundled_default].

        Args:
            capabilities: The two or more capabilities sharing an `id`, in application order.
                All are instances of `cls`; a shared `id` across *different* classes is always
                rejected, since no one class can say how it composes.

        Returns:
            The single capability the `id` refers to for this run.
        """
        return merge_capability_fields(capabilities)

    def is_bundled_default(self) -> bool:
        """Whether this is a default a bundle adds on its own, which a namesake from an earlier layer overrides.

        `Coder`'s bundled `Skills`, for example, returns `True`, so an agent-level `Skills` keeps its folders and scanner
        when a run adds `Coder()`. The default `False` keeps the later layer's override.

        Settled when the run binds its capabilities, before `for_run`, so it sees neither what a capability function
        returns nor a `DynamicCapability`'s capability.
        """
        return False

    def _id_is_content(self) -> bool:
        """Whether this capability's `id` comes from run content, such as a file in the workspace.

        A trace then records the id only when the run includes content, like the rest of that content.
        """
        return False

    def _derived_id_source(self) -> str | None:
        """What this capability derived its `id` from, or `None` if it was given one or has none.

        Two capabilities that derived one `id` from different sources are different things the
        derivation couldn't tell apart, so a run rejects them rather than combining them or letting
        the later layer override the earlier one, and the error asks for an explicit `id=`.
        """
        return None

    def apply(self, visitor: Callable[[AbstractCapability[AgentDepsT]], None]) -> None:
        """Run a visitor function on every capability this tree registers.

        For a single capability, calls the visitor on itself.
        Overridden by [`CombinedCapability`][pydantic_ai.capabilities.CombinedCapability]
        to recursively visit all child capabilities, and itself first when it is deferred.
        """
        visitor(self)

    def visit_and_replace(
        self, visitor: Callable[[AbstractCapability[AgentDepsT]], AbstractCapability[AgentDepsT] | None]
    ) -> AbstractCapability[AgentDepsT] | None:
        """Run a visitor function on the same capabilities as `apply`, and replace them in this tree with its result.

        Analogous to
        [`AbstractToolset.visit_and_replace`][pydantic_ai.toolsets.AbstractToolset.visit_and_replace],
        except that returning `None` removes the visited capability instead of replacing it.

        Rewrites in place: containers and wrappers rebuild only the branches that changed, so what
        survives keeps its position in the hierarchy and a wrapper goes on wrapping whatever is left
        of its subtree. Rebuilding a tree from the flat list `apply` produces does neither: it loses
        the nesting, and re-adds a container's children next to the wrapper that already contributes
        them.

        Returns `self` when nothing changed, and `None` when the visitor removed everything.

        For a single capability, returns the visitor's result for itself. Overridden by
        [`CombinedCapability`][pydantic_ai.capabilities.CombinedCapability] and
        [`WrapperCapability`][pydantic_ai.capabilities.WrapperCapability] to rebuild their children;
        a custom capability that overrides `apply` because it holds children of its own should
        override this alongside it, or those children are invisible to callers rewriting the tree.
        """
        return visitor(self)

    @property
    @deprecated(
        '`has_wrap_node_run` is deprecated: `wrap_node_run` now runs under every way of driving a run, '
        'so there is nothing left to test for.',
        category=PydanticAIDeprecationWarning,
    )
    def has_wrap_node_run(self) -> bool:
        """Whether this capability (or any sub-capability) overrides wrap_node_run.

        Deprecated: `wrap_node_run` runs under every way of driving a run, so there is nothing left to test for.
        """
        return self._has_wrap_node_run

    @property
    def _has_wrap_node_run(self) -> bool:
        return type(self).wrap_node_run is not AbstractCapability.wrap_node_run

    @property
    def _has_on_node_run_error(self) -> bool:
        return type(self).on_node_run_error is not AbstractCapability.on_node_run_error

    @property
    def _has_wrap_model_request(self) -> bool:
        return type(self).wrap_model_request is not AbstractCapability.wrap_model_request

    @property
    def _has_on_model_request_error(self) -> bool:
        return type(self).on_model_request_error is not AbstractCapability.on_model_request_error

    def _handles_model_request_error(self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext) -> bool:
        """Whether `on_model_request_error` acts on a failure of this attempt.

        The agent only opens a streamed request before handing it over, so a failure to open it can still be
        recovered, and only calls `on_model_request_error`, when a capability answers `True`. An always-present
        capability that only handles some requests answers `False` for the others, so they keep their lazily
        opened streams. Defaults to whether the capability overrides `on_model_request_error` at all.
        """
        return self._has_on_model_request_error

    @property
    def _can_supply_model(self) -> bool:
        """Whether this capability can supply the agent's model: whether it overrides `get_model`.

        Read before every capability has bound to the agent, when `get_model()` itself may not have its final
        answer yet: `ModelFallback` only learns in `for_agent` that it supplies the model.
        """
        return type(self).get_model is not AbstractCapability.get_model

    @property
    def _can_change_executed_args(self) -> bool:
        """Whether this capability's `before_tool_execute` or `wrap_tool_execute` can change the arguments a tool runs with.

        By default, whether its class overrides either or one is assigned on the instance. A class whose own
        execute hooks hand the arguments on unchanged overrides this property to compare against its own class
        (`_overrides_any(self, <ThisClass>, _EXECUTED_ARGS_HOOKS)`), so only what a subclass or the instance adds counts.

        It does not see a toolset from `get_wrapper_toolset` whose `call_tool` rewrites them.

        `Instrumentation` puts no arguments on a call's `execute_tool` span when the span starts if this is true
        for the run's capabilities, and records them, masked, when the call ends: a value such a hook removes
        must not be on a span that is already exported while the call runs.
        """
        return _overrides_any(self, AbstractCapability, _EXECUTED_ARGS_HOOKS)

    @property
    def _can_change_validated_args(self) -> bool:
        """Whether this capability overrides `before_tool_validate`, `wrap_tool_validate`, `after_tool_validate` or `on_tool_validate_error`, which can change the arguments validation produces.

        A class whose own validation hooks hand the arguments on unchanged compares against its own class the
        same way as `_can_change_executed_args`, so only what a subclass or the instance adds counts.

        Validation is done when the `execute_tool` span opens, so `Instrumentation` puts the masked arguments on
        the span when it starts if this is true and `_can_change_executed_args` is not.
        """
        return _overrides_any(self, AbstractCapability, _VALIDATED_ARGS_HOOKS)

    @property
    def _can_wrap_model(self) -> bool:
        """Whether this capability can wrap the agent's model: whether it overrides `get_wrapper_model`."""
        return type(self).get_wrapper_model is not AbstractCapability.get_wrapper_model

    @property
    def _can_wrap_toolset(self) -> bool:
        """Whether this capability can wrap the run's toolset: whether it overrides `get_wrapper_toolset`."""
        return type(self).get_wrapper_toolset is not AbstractCapability.get_wrapper_toolset

    @property
    def _wrapper_toolset_only_relocates_tools(self) -> bool:
        """Whether `get_wrapper_toolset` only moves the agent's tools behind tools it adds, and restricts none of them.

        Code mode and a tool bridge do: every tool they take off the list stays callable through a tool they add.
        While such a capability is deferred and not yet loaded, its wrapper is skipped, so the agent's tools are
        offered as they would be without it. Any other deferred capability's wrapper keeps applying before the
        load, since it may hide, guard or rename the agent's tools, and only the tools it adds stay hidden.

        Private: a core contract with the harness capabilities that declare it.
        """
        return False

    @property
    def _moves_tools_behind_its_own(self) -> bool:
        """Whether `get_wrapper_toolset` moves the agent's tools behind tools it adds, which stay callable through them.

        Code mode and a tool bridge do, subclasses included. A moved tool leaves the tools the model is sent without
        leaving the run, so core records no withdrawal of a tool under such a capability.

        Private: a core contract with the harness capabilities that declare it.
        """
        return False

    @property
    def _has_prepare_model_request(self) -> bool:
        return type(self).prepare_model_request is not AbstractCapability.prepare_model_request

    @property
    def _has_process_history(self) -> bool:
        return type(self).process_history is not AbstractCapability.process_history

    @property
    def _has_after_model_request(self) -> bool:
        return type(self).after_model_request is not AbstractCapability.after_model_request

    @property
    def _screens_request_input(self) -> bool:
        """Whether this capability's request hooks screen what enters the request, such as messages queued for the run.

        With one in the run, content enqueued from outside while the request hooks run (with `AgentRun.enqueue`, or by a
        task started before them) waits for the next request, whose hooks see it, rather than entering this request
        unscreened. Without one, it's delivered with the request being prepared.
        """
        return False

    @property
    def _has_compact_history(self) -> bool:
        return type(self).compact_history is not AbstractCapability.compact_history

    def _handles_compact_history(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether a `compact_history` hook can run in this run: one is overridden and, if deferred, loaded.

        The agent only retries a context overflow with compaction, and primes streamed requests for it, when one can.
        """
        return self._has_compact_history

    def _handles_compaction_for(self, ctx: RunContext[AgentDepsT], scope: Sequence[AbstractCapability[Any]]) -> bool:
        """Whether a `compact_history` hook of `scope`, or of a capability holding or bundled by one, can run.

        A request scoped to capabilities none of the run's is or holds is dropped, as one nothing could serve.
        """
        return self._handles_compact_history(ctx) and _serves_compaction_for(self, scope)

    async def _compact_history_for(
        self, ctx: RunContext[AgentDepsT], request: CompactionRequest
    ) -> CompactionResult | None:
        """`compact_history`, for a request that may be scoped to [`capabilities`][pydantic_ai.capabilities.CompactionRequest.capabilities].

        Core calls it on the run's root capability. A single capability compacts whole when the request is for any
        capability, allows a fallback, or is for one it is, wraps or is part of. Overridden by
        [`CombinedCapability`][pydantic_ai.capabilities.CombinedCapability] to pick among its children, in order.
        """
        scope = request.capabilities
        serves = scope is None or request.fallback or _serves_compaction_for(self, scope)
        return await self.compact_history(ctx, request) if serves else None

    def _handles_deferred_tool_calls(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether a `handle_deferred_tool_calls` hook can run in this run: one is overridden and, if deferred, loaded.

        `run_stream()` doesn't end the run on a deferred tool call when one can, so the call reaches the handlers first.
        """
        return type(self).handle_deferred_tool_calls is not AbstractCapability.handle_deferred_tool_calls

    async def _hands_streamed_deferred_calls_to_handlers(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether `run_stream()` may give a deferred tool call it streamed to the handlers instead of ending the run on it.

        Asked only when a handler can run. A durability capability answers `False` for a run its engine recorded
        while `run_stream()` ended there, so the run replays as recorded.
        """
        return True

    async def _refuses_calls_to_withdrawn_tools(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether a call to a tool history records as withdrawn is refused even though the tool is still defined.

        Asked only for such a tool, like one a `before_model_request` hook left out of the request. A durability
        capability answers `False` for a run its engine recorded running that call, so the run replays as recorded.
        """
        return True

    async def _refuses_output_while_pending(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether an output tool call is refused while `'drain'` work runs or content is queued for the model.

        Asked only when that holds. A durability capability answers `False` for a run its engine recorded before
        the refusal existed, when the run ended on such an output, so the run replays as recorded.
        """
        return True

    @property
    def has_wrap_run_event_stream(self) -> bool:
        """Whether this capability (or any sub-capability) overrides wrap_run_event_stream."""
        return type(self).wrap_run_event_stream is not AbstractCapability.wrap_run_event_stream

    @property
    def has_on_event(self) -> bool:
        """Whether this capability handles run events dynamically or with marked methods."""
        return type(self).on_event is not AbstractCapability.on_event or bool(collect_on_event_methods(type(self)))

    def listens_to(self, event: AgentStreamEvent) -> bool:
        """Whether [`on_event`][pydantic_ai.capabilities.AbstractCapability.on_event] would reach a listener for `event`.

        Dispatch asks this before descending, so a capability that listens to a few event classes
        isn't woken for every event in the run. The default reports `True` for any event a
        [`@on_event`][pydantic_ai.capabilities.on_event]-marked method accepts, and for every event
        when `on_event` is overridden directly, since what an override dispatches to isn't knowable
        here. Override this alongside `on_event` when you can report something narrower.
        """
        return type(self).on_event is not AbstractCapability.on_event or marked_listens_to(type(self), event)

    def _realtime_uncalled_hooks(self) -> tuple[str, ...]:
        """The hooks this capability itself implements that a realtime session never calls.

        A realtime session warns about every capability in its tree that reports any. Containers and
        wrappers report only their own overrides: the session asks each capability in the tree for
        itself. A built-in whose behavior a session provides another way reports none.
        """
        return self._realtime_uncalled_hooks_overriding(AbstractCapability)

    @property
    def _realtime_name(self) -> str:
        """How a realtime session's warning about this capability names it."""
        return f'`{type(self).__name__}`' + (f' (id={self.id!r})' if self.id else '')

    def _realtime_uncalled_hooks_overriding(self, base: type[AbstractCapability[Any]]) -> tuple[str, ...]:
        """The realtime-uncalled hooks this capability's class overrides relative to `base`."""
        return tuple(hook for hook in _REALTIME_UNCALLED_HOOKS if getattr(type(self), hook) is not getattr(base, hook))

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Return the name used for spec serialization (CamelCase class name by default).

        Return None to opt out of spec-based construction.
        """
        return cls.__name__

    @classmethod
    def from_spec(cls, *args: Any, **kwargs: Any) -> AbstractCapability[Any]:
        """Create from spec arguments. Default: `cls(*args, **kwargs)`.

        Override when `__init__` takes non-serializable types.
        """
        return cls(*args, **kwargs)

    def get_ordering(self) -> CapabilityOrdering | None:
        """Return ordering constraints for this capability, or `None` for default behavior.

        Override to declare a fixed position (`'outermost'` / `'innermost'`),
        relative ordering (`wraps` / `wrapped_by` other capability types or instances),
        or dependency requirements (`requires`).

        [`CombinedCapability`][pydantic_ai.capabilities.CombinedCapability] uses
        these to topologically sort its children at construction time.
        """
        return None

    def for_agent(self, agent: AbstractAgent[AgentDepsT, Any]) -> AbstractCapability[AgentDepsT]:
        """Return the capability instance to use with an agent.

        Called after the agent's own configuration is available and before capability
        contributions are extracted. Constructor capabilities are bound once during agent
        construction; static run capabilities are bound once per run. Override this to inspect
        the agent and return an agent-bound copy. The default returns `self`.

        A [`CapabilityFunc`][pydantic_ai.capabilities.CapabilityFunc] result is also bound before
        its own [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run] hook. A specialized
        run-bound value returned by an ordinary capability's `for_run()` is not bound again.

        Capabilities in the `innermost` ordering tier (see
        [`get_ordering`][pydantic_ai.capabilities.AbstractCapability.get_ordering]), i.e. durability
        capabilities, bind in a second phase, after the other capabilities' contributed toolsets have
        been extracted, so `agent.toolsets` is complete when their `for_agent` wraps it. The flip side
        is that `innermost` capabilities can't contribute toolsets of their own.
        """
        return self

    def _prepare_run_context(self, ctx: RunContext[AgentDepsT]) -> None:
        """Install private per-run state before any capability lifecycle hook runs.

        Durable dispatch tables must be available before every capability's `before_run`, because
        one capability may call another capability's durable operation from its hook. This setup
        therefore cannot be implemented as a `before_run` hook itself. It stays private pending the
        capability surface decisions tracked in #5477.
        """

    def _prepare_event_dispatch(self, ctx: RunContext[AgentDepsT], event: AgentStreamEvent) -> None:
        """Prepare an emitted event synchronously before immediate listeners or stream delivery."""

    def with_authority(self, authority: Authority) -> Self:
        """Return a copy whose enqueued parts, instructions and tool definitions carry no more than `authority`.

        Lowers this one instance, where the [`authority`][pydantic_ai.capabilities.AbstractCapability]
        class attribute lowers every instance of a class: for example, one plugin's capability at `'none'` while
        another instance of its class keeps `'operator'`. It only ever lowers: asking for more authority than the
        capability already has leaves it where it is. Like the class attribute, it covers what the capability sends
        mid-conversation and its instructions, its own, its toolsets' and its `get_wrapper_toolset` wrapper's, which
        then never enter the instruction prefix: they're stated in history as framed data at that authority, never in
        the application's voice. It also covers definitions from `get_toolset`: below `'operator'`, those tools share
        one gate tool, and their names, descriptions and input schemas are stated in its block as data at that
        authority (see
        [definitions written below the operator](../toolsets.md#definition-authority)), so they also stay out of
        Code Mode's catalog. The gate tool is named for the capability's `id`, else its toolset's, else its class.
        Tools added through `get_wrapper_toolset` stay native. The ceiling doesn't cover tool return values.
        To keep all of a capability's tools native, leave it at `'operator'`.
        On a container or wrapper, it lowers the whole subtree: each capability inside keeps the lower of its own
        authority and `authority`.
        """
        return _utils.replace_no_init(self, _authority_ceiling=_lower_authority(self._effective_authority, authority))

    @property
    def _effective_authority(self) -> Authority:
        """The class's `authority`, lowered by `with_authority` on this instance.

        A capability may have an `authority` of its own that means something else, such as a login URL. That says
        nothing about what it can say, so it carries no authority, rather than failing a capability that never
        enqueues a capability part. That lowers its instructions and the tool definitions from its `get_toolset`
        too, as for `'none'`.
        """
        # A subclass can declare `authority` as a mapping of paths to levels, which the base's type doesn't say.
        own = cast('Authority | Mapping[str, Authority]', self.authority)
        if isinstance(own, Mapping):
            # Only a workspace capability's `authority` maps paths to levels: what it enqueues itself gets the working
            # directory's, `'.'`, which is `'operator'` when left out. Another capability's mapping means something
            # else, so it carries no authority.
            own = own.get('.', 'operator') if self._supplies_workspace else 'none'
        authority: Authority = own if own in _AUTHORITIES else 'none'
        ceiling = self._authority_ceiling
        return authority if ceiling is None else _lower_authority(authority, ceiling)

    @property
    def _supplies_workspace(self) -> bool:
        """Whether this capability supplies a workspace, by overriding `get_workspace`."""
        return type(self).get_workspace is not AbstractCapability.get_workspace

    def _lowered_instruction_sources(
        self, *, wrappers_relay: bool = True
    ) -> list[_LoweredInstructionSource[AgentDepsT]]:
        """The capabilities in this tree whose instructions are below `'operator'` authority, in dispatch order.

        Their instructions, their own and their toolsets', never enter the instruction prefix: each is stated in
        history as one block at its authority (see `LoweredInstructions`). A deferred capability's instructions are
        delivered when it's loaded instead. Without `wrappers_relay`, a wrapper below operator authority or deferred
        that wasn't lowered by its own `with_authority` leaves the lowered capabilities inside what it wraps out, as
        it did before it relayed them (see `WRAPPER_RELAYS_LOWERED_INSTRUCTIONS_PATCH`).
        """
        if self.defer_loading is True or self._effective_authority == 'operator':
            return []
        return [_LoweredInstructionSource(self)]

    def _replace_lowered_instructions(
        self, sources: Sequence[_LoweredInstructionSource[AgentDepsT]]
    ) -> list[_LoweredInstructionSource[AgentDepsT]]:
        """`sources` within this capability, whose own `get_instructions()` its override replaces.

        Lowered text never rides in a capability's own instructions at a higher authority, so their own instructions
        aren't sent at all, which a warning says once for each; their toolsets' are still stated as their blocks.
        """
        for source in sources:
            capability = source.capability
            key = f'{lowered_block_id(self)} > {lowered_block_id(capability)}'
            if key in _warned_replaced_instructions or not source.own or not capability._collect_instructions():
                continue
            _warned_replaced_instructions.add(key)
            warnings.warn(
                f'The instructions of capability {lowered_block_id(capability)!r} are below operator authority, but '
                f'{type(self).__name__} overrides `get_instructions()`, which replaces them, so they are not sent. To send '
                "them as data, leave the capability's instructions to the framework rather than merging them into "
                'the override.',
                UserWarning,
                stacklevel=2,
            )
        return [replace(source, own=False) for source in sources]

    def _gate_wording(self) -> GateWording:
        """How the gate tool for this capability's below-`'operator'` definitions names it, in text the framework writes."""
        return GateWording()

    def _keep_authority(self, resolved: AbstractCapability[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        """Carry this instance's authority to what its `for_run` or `for_agent` returned.

        Both the class's `authority` and a `with_authority` lowering: an override that builds a fresh instance, such as
        through `dataclasses.replace`, or one of another class, would otherwise drop it and raise the authority back.
        """
        ceiling = self._effective_authority
        if resolved is not self and resolved._effective_authority != _lower_authority(
            resolved._effective_authority, ceiling
        ):
            resolved = resolved.with_authority(ceiling)
        record_resolution(self, resolved)
        return resolved

    async def _for_run_keeping_authority(
        self, ctx: RunContext[AgentDepsT], *, attribute: bool = True
    ) -> AbstractCapability[AgentDepsT]:
        """`for_run`, keeping the authority `with_authority` lowered this instance to.

        `for_run` gets a context attributed to this capability, so what it enqueues is held to the same authority. With
        `attribute=False` it gets `ctx` as given, for a capability whose code runs as the wrapper the run knows it by.
        """
        with refusing_state_in_for_run(ctx._run_state):  # pyright: ignore[reportPrivateUsage]
            resolved = await self.for_run(ctx._attributed_to(self) if attribute else ctx)  # pyright: ignore[reportPrivateUsage]
        kept = self._keep_authority(resolved)
        if (run_state := ctx._run_state) is not None:  # pyright: ignore[reportPrivateUsage]
            # The instance the agent was built with, which a toolset it built may hold, reads the copy's state.
            run_state.alias(resolved, kept)
            run_state.alias(self, kept)
        return kept

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        """Return the capability instance to use for this agent run.

        Called once per run, before `get_*()` re-extraction and before any hooks fire.
        Keep state the run changes in a [`CapabilityState`][pydantic_ai.capabilities.CapabilityState], which needs no
        copy; override this for per-run configuration, such as a value resolved from `ctx`, kept as fields on the
        instance it returns.
        Don't read or change a `CapabilityState` here, which emits a `PydanticAIDeprecationWarning` and will raise a
        [`UserError`][pydantic_ai.exceptions.UserError] in the next major version: the run holds a value for each
        capability instance and can copy the one this returns, so the copy the hooks run on wouldn't see it. Set state
        up in `before_run` or `on_activate` instead.
        Under durable execution, worker processes call this again on the deserialized run context, so the per-run
        configuration it returns must be derivable from `ctx`.
        Default: return `self` (shared across runs).

        Return per-run instances here, but don't acquire resources (connections, processes,
        temporary files): this runs before any run hook, so nothing releases them if the run fails
        before it starts. Acquire them in `before_run` or `wrap_run`, and release them in `wrap_run`; for a capability that
        can be loaded mid-run, which those hooks don't run for, in `on_activate` and `on_deactivate`.
        """
        return self

    def _validate_runtime_capabilities(
        self, ctx: RunContext[AgentDepsT], capabilities: Sequence[AbstractCapability[AgentDepsT]]
    ) -> None:
        """Validate capabilities contributed specifically for this run.

        Deliberately private: whether this becomes part of the public runtime extension
        surface (and in what shape) will be decided as part of
        [#5477](https://github.com/pydantic/pydantic-ai/issues/5477).
        """

    def _validate_override_capabilities(self, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> None:
        """Validate what `Agent.override(capabilities=...)` keeps of the agent's own capabilities.

        Called on the agent's own capabilities with the leaves of the replacement's items taken unchanged from
        `effective_root_capability.capabilities`, before anything in the replacement is bound. Private for the same reason
        as `_validate_runtime_capabilities`.
        """

    def durable_unsupported_reason(self, spec: DurabilityEngineSpec) -> str | None:
        """Why this capability can't run under the durable execution engine `spec` describes, or `None` when it can.

        Override this when the capability can't survive durable replay, such as one that holds a live browser or
        a background task. Decide from the capability's own options and the fields of
        [`DurabilityEngineSpec`][pydantic_ai.durable_exec.DurabilityEngineSpec], never from `spec.engine_name`,
        so a third-party engine gets the same answer as a bundled one with the same features.

        An agent built with a durability capability, or given one by a run or `override(capabilities=...)`, asks
        every capability in its tree, deferred ones included, before any of them binds, and asks the capabilities a
        run adds when the run starts inside the durable container. A reason refuses the capability with a
        [`UserError`][pydantic_ai.exceptions.UserError] that names it and the engine. Return a short clause that
        completes "does not support durable execution with Temporal: ...", such as
        `'a live Chrome cannot survive activity replay or worker restart'`, without a trailing period.

        Default: `None`, so the capability is allowed.
        """
        return None

    def _durable_container_spec(self) -> DurabilityEngineSpec | None:
        """The engine spec of the durable container this capability says the run executes in, or `None`.

        Internal, in-tree only. A durability capability returns its spec inside its container, and the
        capability the deprecated wrapper agents add to a run inside theirs returns theirs, so the agent
        checks a run's capabilities against it with
        [`durable_unsupported_reason`][pydantic_ai.capabilities.AbstractCapability.durable_unsupported_reason].
        """
        return None

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        """Return instructions to include in the system prompt, or None.

        Return static instruction text, a dynamic instruction callable, or a sequence
        containing either. For dynamic per-request behavior, return a callable that receives
        [`RunContext`][pydantic_ai.tools.RunContext] or a
        `TemplateStr` — not a dynamic string.

        This is read when the agent is built and the result is reused for every run, unless
        [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run] returns a replacement,
        whose instructions are read for that run. To opt into
        [`on_change='append'`][pydantic_ai.messages.InstructionPart.on_change] for instructions
        that change mid-conversation, return a callable that returns an
        [`InstructionPart`][pydantic_ai.messages.InstructionPart] with a `name` and
        `on_change='append'` (for text that changes during a run), or return such a part directly
        from a replacement `for_run` builds (for text that changes between runs), from a capability
        with an `id`. See [appending instruction changes](../agent.md#appending-instruction-changes).
        Build the text only from state you control; see [keep untrusted text out of instructions](../agent.md#untrusted-instruction-text).

        When [`defer_loading`][pydantic_ai.capabilities.AbstractCapability.defer_loading] is
        True, these instructions are resolved only after the model calls the
        `load_capability` tool for this capability.

        They follow the capability's authority: below `'operator'`, set by the `authority` class
        attribute or [`with_authority`][pydantic_ai.capabilities.AbstractCapability.with_authority],
        they never enter the instructions and reach the model as framed data at that authority; see
        [instructions below operator authority](../capabilities/custom.md#lowered-instructions).
        """
        return None

    def get_state(self, ctx: RunContext[AgentDepsT]) -> Mapping[str, Any] | None | Awaitable[Mapping[str, Any] | None]:
        """Generate the current value of each piece of state the model should see, by key, or None.

        This state is generated: computed from the run context when each model request is made, such as by looking
        something up, reading a cache or reading `deps`. It's what the model is shown, not the capability's own stored
        state: a capability's own run state, the working state it keeps for itself while a run lasts, is never sent to
        the model. `get_state()` can read such state and return the part the model should see.

        Called before each model request, like the instructions are resolved, with the keys this capability states and
        their values: text, a [`StructuredContent`][pydantic_ai.messages.StructuredContent], or any value Pydantic can
        serialize to JSON, which is sent as compact JSON. The framework records what changed in history as
        [`StatePart`][pydantic_ai.messages.StatePart]s, so there's nothing to emit: it leaves out a key whose value didn't
        change, sends a change to a JSON value as a JSON Patch and one to text as a diff when that's shorter, states the
        full value again now and then and after a compaction, and withdraws a key this capability stated before and now
        leaves out of the mapping, or returns with the value `None`, and every key it stated once the agent no longer has
        it.

        State reaches the model with the capability's authority (the `authority` class attribute or
        [`with_authority`][pydantic_ai.capabilities.AbstractCapability.with_authority]): at `'operator'` in the
        application's voice, as an instruction change is (a mid-conversation system message where the model supports
        one, and a `<system>` block in the user turn where it doesn't), and below it as framed data on the user
        channel, with a note saying where it came from. Anything the user wrote or controls, such as their name or a UI's state, belongs in a capability at
        `'user'`; state a tool or server reports in one at `'none'`. Use [`@agent.state`][pydantic_ai.agent.Agent.state] or
        [`@capability.state`][pydantic_ai.capabilities.Capability.state] to state state from a function of the run
        context without writing a capability class.

        Keep it quick and free of side effects: it runs on the agent's event loop before every request. Under
        [durable execution](../durable_execution/overview.md) it runs in workflow code, and again on every replay, so it
        must be deterministic: read values from the run's `deps`, or fetch them through a
        [durable operation][pydantic_ai.capabilities.durable_operation], and don't read a clock, use randomness or do
        I/O directly. A capability that
        [defers loading][pydantic_ai.capabilities.AbstractCapability.defer_loading] states its state once it's loaded,
        and its keys are withdrawn while it isn't, as after it's unloaded.
        Capabilities are asked first to last, so when two state the same key, the later one's value is the one
        recorded.

        It may be `async def`, for state it has to await, such as from a durable operation. An override that relays
        `super().get_state(ctx)` then gets an awaitable whenever what it relays is async (a `Capability` with an async
        `@capability.state` function, say), so it should be `async def` too and await the result when it's awaitable.
        """
        return None

    async def _collect_state(self, ctx: RunContext[AgentDepsT]) -> list[_StateSource[AgentDepsT]]:
        """The state each capability in this tree states, with the authority it states it at, in composition order.

        A capability that defers loading isn't asked until it's loaded: its `get_state` may need what loading sets up.
        Async so that an `@agent.state` or `@capability.state` function may be async.
        """
        if type(self).get_state is AbstractCapability.get_state or not self._states_now(ctx):
            return []
        state = await _utils.await_maybe(self.get_state(_state_context(ctx, self)))
        return [_StateSource(self, state or {}, self._effective_authority)]

    def _states_now(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether this capability's tree may state its state this request: it doesn't defer loading, or it's loaded.

        The gate every other hook of a deferred capability has, so a deferred group's members wait for the group.
        """
        return self.defer_loading is not True or (
            self.id is not None and ctx._is_deferred_capability_dispatch_active(self.id)  # pyright: ignore[reportPrivateUsage]
        )

    @property
    def _state_on_change(self) -> Literal['append', 'rewrite']:
        """How the history keeps a changed value of this capability's state: see `StatePart.on_change`."""
        return 'append'

    @property
    def _unnamed_id(self) -> str | None:
        """What names this capability in history when it has no `id`, starting with a `:`, or `None` for its class's name.

        See `lowered_block_id`. A capability that has no `id` but states something only it states, such as the one
        `@agent.state` builds, names itself after that, so its statements name what they're from.
        """
        return None

    @property
    def _state_authority(self) -> Authority:
        """The lowest authority any state this capability's `get_state` can return is stated at.

        What a wrapper or container that overrides `get_state` says can be this capability's state, so it's stated at
        no more than this.
        """
        return self._effective_authority

    def _collect_instructions(self) -> list[SourcedInstruction[AgentDepsT]]:
        """Return this capability's instructions, each paired with the id to address it by.

        The agent uses this instead of [`get_instructions`][pydantic_ai.capabilities.AbstractCapability.get_instructions]
        so a capability with an [`id`][pydantic_ai.capabilities.AbstractCapability.id] gets its own
        [`InstructionPart`][pydantic_ai.messages.InstructionPart]s rather than being folded into the
        agent's — computed contributions included, since addressing the capability means addressing
        everything it tells the model. Container capabilities override this to keep each leaf's
        contribution attributed; every other capability inherits this default, so overriding
        `get_instructions` is enough.
        """
        return self._collect_own_instructions()

    def _collect_own_instructions(self) -> list[SourcedInstruction[AgentDepsT]]:
        """Collect this capability's public contribution without container recursion."""
        return [
            self._attribute_instruction(instruction) for instruction in normalize_instructions(self.get_instructions())
        ]

    def _attribute_instruction(self, instruction: AgentInstruction[AgentDepsT]) -> SourcedInstruction[AgentDepsT]:
        """Attribute one instruction recipe to this capability."""
        sourced = sourced_instruction(
            instruction, CapabilityInstructionSource(self.id) if self.id is not None else None
        )
        return replace(sourced, owner=self)

    def _attribute_container_instructions(
        self,
        authored: Sequence[AgentInstruction[AgentDepsT]],
        relayed: Sequence[SourcedInstruction[AgentDepsT]],
    ) -> list[SourcedInstruction[AgentDepsT]]:
        """Attribute what an overriding container returned, keeping what it merely passed along.

        Public container overrides return bare recipes, so identity is the only information that
        connects a relayed recipe to the child that authored it. An object appearing under more
        than one child is deliberately not connected: equal interned strings can be the same
        object, and leaving their keys unidentified is safer than assigning either child at random.
        """
        occurrences = Counter(id(sourced.instruction) for sourced in relayed)
        relayed_by_identity = {
            id(sourced.instruction): sourced for sourced in relayed if occurrences[id(sourced.instruction)] == 1
        }
        # `relayed` keeps every recipe alive for the whole call, so these identities stay meaningful.
        return [
            self._attribute_instruction(instruction)
            if (sourced := relayed_by_identity.get(id(instruction))) is None
            else sourced
            for instruction in authored
        ]

    def get_description(self) -> CapabilityDescription[AgentDepsT] | None:
        """Return a human-readable description of this capability, or None.

        Surfaced to the model in the catalog shown with the `load_capability` tool when
        [`defer_loading`][pydantic_ai.capabilities.AbstractCapability.defer_loading] is True.

        Return a static description string or a callable that receives
        [`RunContext`][pydantic_ai.tools.RunContext] (or no arguments) when the deferred
        capability catalog is rendered. Default: return the static `description` field.
        """
        return self.description

    def get_model_settings(self) -> AgentModelSettings[AgentDepsT] | None:
        """Return model settings to merge into the agent's defaults, or None.

        Return a static `ModelSettings` dict when the settings don't change between
        requests. Return a callable that receives [`RunContext`][pydantic_ai.tools.RunContext]
        when settings need to vary per step (e.g. based on `ctx.run_step` or `ctx.deps`).

        When the callable is invoked, `ctx.model_settings` contains the merged
        result of all layers resolved before this capability (model defaults and
        agent-level settings). The returned dict is merged on top of that.

        When [`defer_loading`][pydantic_ai.capabilities.AbstractCapability.defer_loading] is
        True, these settings are registered up front but merge as an empty dict until the
        model calls the `load_capability` tool for this capability.
        """
        return None

    def get_default_run_id(self) -> str | None:
        """Return a replay-stable `run_id` for a run started without one, or `None` to generate a UUID7.

        Durable execution capabilities override this so a replayed or recovered run gets the same
        `run_id` it had the first time. When several capabilities return one, the one listed last wins.
        """
        return None

    async def _get_default_run_id_for_inputs(self, get_inputs: _RunIdInputsFactory) -> str | None:
        """Resolve a bootstrap identity without changing the public no-argument extension point."""
        return self.get_default_run_id()

    def get_default_conversation_id(self, run_id: str) -> str | None:
        """Return a replay-stable `conversation_id` for a run that has none to inherit, or `None` to generate a UUID7.

        Durable execution capabilities whose `run_id` is replay-stable can derive it with
        [`conversation_id_from_run_id()`][pydantic_ai.durable_exec.conversation_id_from_run_id],
        as the Temporal, DBOS and Prefect capabilities do.
        """
        return None

    def get_run_clock(self) -> Callable[[], datetime] | None:
        """Return a replay-safe clock to measure the run's deadline against, or `None` for the system clock.

        Durable execution capabilities return the engine's deterministic clock, such as
        `workflow.now()` on Temporal.
        """
        return None

    async def get_run_start_time(self, run_id: str) -> datetime | None:
        """Return a replay-stable start time to count the `timeout=` of run `run_id` from, or `None` to read the run's clock."""
        return None

    def get_model(self) -> AgentModel[AgentDepsT] | None:
        """Return a static model, a per-step model selector, or `None` to make no selection.

        A selector receives
        [`ModelSelectionContext`][pydantic_ai.models.ModelSelectionContext] and may be
        synchronous or asynchronous. Static selections are resolved once per run; selectors
        are evaluated before each new logical model request step. When several capabilities
        contribute a model, the last non-`None` selection wins. This differs from
        [`resolve_model_id()`][pydantic_ai.capabilities.AbstractCapability.resolve_model_id],
        where the first resolver to return a model wins.

        See [Selecting the model](../capabilities/custom.md#selecting-the-model) for precedence,
        bootstrap, and deferred-capability semantics.
        """
        return None

    def _model_is_default(self) -> bool:
        """Whether `get_model()` only offers a default, used when no other capability selects a model.

        `ModelFallback` supplies the agent's model only when nothing else does: its first candidate is a
        stand-in for a missing agent model, not a selection that should outrank `SelectModel`.
        """
        return False

    @property
    def has_resolve_model_id(self) -> bool:
        """Whether this capability or a wrapped capability overrides `resolve_model_id`."""
        return type(self).resolve_model_id is not AbstractCapability.resolve_model_id

    async def resolve_model_id(
        self,
        ctx: ModelResolutionContext[AgentDepsT],
        *,
        model_id: KnownModelName | str,
    ) -> Model | None:
        """Resolve a model ID, or return `None` to defer.

        Capabilities are tried in user-supplied order. When every capability returns `None`, the ID
        is passed to [`infer_model`][pydantic_ai.models.infer_model]. The context provides
        the agent and actual run dependencies, so resolution can configure tenant-specific
        providers or look up models in a registry.
        """
        return None

    async def resolve_model_settings(
        self,
        ctx: ModelResolutionContext[AgentDepsT],
        *,
        model: Model,
    ) -> ModelSettings | None:
        """Settings to add to each request this model makes, computed where the request runs and never recorded.

        For credentials such as an `Authorization` header in `extra_headers`, derived from `ctx.deps`.
        Return `None` to add nothing.

        It's called once per model request, including the token-counting request `count_tokens_before_request` sends
        and native compaction's request, where the request is sent: in the run's own process, or, under
        [durable execution](../durable_execution/overview.md#credentials), inside the durable unit on the worker,
        once the settings the unit records are fixed. The result is merged over the request's settings:
        `extra_headers` header by header, other keys replaced. Capabilities are asked in order, and a later one wins
        a conflict. It's not recorded in a durable unit's input or output, in
        [`RunContext.model_settings`][pydantic_ai.tools.RunContext.model_settings], or on spans, and a replayed
        request, whose response is recorded, doesn't call it, except on Prefect, where it's called in the flow before
        each model request task, cached or not.

        Any agent run started by the run's own steps and hooks, such as a capability's summary or review, or a run a
        history processor or output validator starts, is asked about too, after the capabilities of the runs it was
        started in, so check `model` before adding a credential that only one provider should see. A run a tool or an
        output function starts, such as a sub-agent it delegates or hands off to, isn't asked about by the enclosing
        run's capabilities, whichever toolset runs it, and neither is a run the application starts in its own code
        around the run: inside an open `agent.iter()` or `agent.run_stream()` block, in a task created there, or
        after the run (code a hook runs around a run it started is the hook's, so a run started there is asked
        about by the hook's run). Such a run may send its requests to another model or provider, so a
        sub-agent that should get the same settings is passed them explicitly, with its own capability or
        `model_settings`. `model` is the model the request is handed to: a
        [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] is asked about once, and the settings are sent
        to each of its models it tries, in order, until one serves the request.

        A capability with `defer_loading=True` isn't asked, loaded or not, as with
        [`resolve_model_id()`][pydantic_ai.capabilities.AbstractCapability.resolve_model_id].
        """
        return None

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        """Return a toolset to register with the agent, or None."""
        return None

    def get_native_tools(self) -> Sequence[AgentNativeTool[AgentDepsT]]:
        """Return native tools to register with the agent."""
        return []

    @property
    def _has_get_workspace(self) -> bool:
        """Whether this capability or a wrapped capability overrides `get_workspace`."""
        return type(self).get_workspace is not AbstractCapability.get_workspace

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        """Return the run's workspace backend for `ref`, or `None` to leave it to another capability.

        `ref` names an environment to continue in (from `workspace=` or the message history); `None`
        asks for a fresh one. Build the backend only, without I/O or side effects: it creates or
        attaches on first use. Capabilities passed to the run are asked before the agent's, each list in
        order, before `for_run`; the first answer wins. Return `None` for a `ref` you don't own. A
        workspace is chosen when the run starts, so a capability that supplies one can't be deferred.
        Return a `Workspace` around the backend, such as `ReadOnlyWorkspace(Workspace(backend))`, to apply a policy.
        """
        return None

    def _prepare_workspace(self, ctx: RunContext[AgentDepsT], workspace: Workspace, *, explicit: bool) -> Workspace:
        """Prepare the run's selected workspace for the run; called once per selection.

        Private: durability capabilities use it to route workspace calls through durable units.
        """
        return workspace

    def get_wrapper_toolset(self, toolset: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        """Wrap the agent's assembled toolset, or return None to leave it unchanged.

        Called per-run with the combined non-output toolset (after the
        [`prepare_tools`][pydantic_ai.capabilities.AbstractCapability.prepare_tools] hook
        has already wrapped it). Output tools are added separately and are not included.

        Unlike value-contribution methods such as
        [`get_instructions`][pydantic_ai.capabilities.AbstractCapability.get_instructions],
        this receives the already assembled toolset and is called each run (after
        [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run]).
        When multiple capabilities provide wrappers, they follow middleware semantics:
        the first capability in the list wraps outermost (matching `wrap_*` hooks).

        Use this to apply cross-cutting toolset wrappers like
        [`PreparedToolset`][pydantic_ai.toolsets.PreparedToolset],
        [`FilteredToolset`][pydantic_ai.toolsets.FilteredToolset],
        or custom [`WrapperToolset`][pydantic_ai.toolsets.WrapperToolset] subclasses.

        During a run, the returned toolset's `for_run`, `for_run_step`, `get_tools` and instructions get a context
        attributed to this capability, as its hooks do:
        [`ctx.attributed_capability_id`][pydantic_ai.tools.RunContext.attributed_capability_id] names it there, and
        what that code records, emits or enqueues is the capability's. The toolset it wraps gets the context the run
        would have given it, so the tools beneath aren't taken for this capability's.

        Its `call_tool` isn't attributed to this capability: it gets the context of the tool being called, which is
        attributed to the capability that tool belongs to, if any, through the tool's `capability_id`. So in a wrapper
        that logs tool calls, `get_tools` runs as this capability and `call_tool` as the called tool.

        Under [Temporal](../harness/temporal.md) or [Prefect](../harness/prefect.md), the durability
        capability also calls this once when the agent is constructed, around an empty placeholder toolset, to register
        the durable units of the toolsets it adds. That call is on the instance passed to the agent, before any
        [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run], so this must work on that instance, and be
        repeatable and free of side effects. Calls to tools in a toolset it adds are recorded only when the toolset has
        an explicit, stable `id`, which names its durable units; any other tool it adds runs in the workflow or flow.
        The recorded tools are those of the toolset added at construction, so it can't depend on the toolset this
        wraps, and the toolset added for a run must match it: a `FunctionToolset` rebuilt with the same functions (or
        methods of the same object) and the same settings, or otherwise the same instance. If it doesn't, the run
        raises a [`UserError`][pydantic_ai.exceptions.UserError].
        """
        return None

    def get_wrapper_model(self, model: Model) -> Model | None:
        """Wrap the model that serves a model request, or return None to leave it unchanged.

        Called for every attempt at a model request, with the model that will send it: the one
        [`get_model`][pydantic_ai.capabilities.AbstractCapability.get_model], the run's `model=` or a
        [`before_model_request`][pydantic_ai.capabilities.AbstractCapability.before_model_request] hook selected, or
        the one a hook moved the attempt to by raising [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest],
        as [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] does. It's called after every
        [`prepare_model_request`][pydantic_ai.capabilities.AbstractCapability.prepare_model_request] hook has run, so
        the wrapper applies to whichever model serves each attempt. A
        [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] is wrapped as a whole.
        Return a [`WrapperModel`][pydantic_ai.models.wrapper.WrapperModel] around `model` to change how requests
        are sent, as [`BatchModelRequests`][pydantic_ai.capabilities.BatchModelRequests] does. The returned model is
        entered (`async with`) around each attempt it serves and exited after it, also when the attempt fails, so set
        up per-request resources in its `__aenter__`; keep long-lived ones on the capability.

        When multiple capabilities provide wrappers, they follow middleware semantics: the first capability in the
        list wraps outermost, as with
        [`get_wrapper_toolset`][pydantic_ai.capabilities.AbstractCapability.get_wrapper_toolset].
        A wrapper that doesn't call its wrapped model's `request()`, such as `BatchModelRequests`, which sends requests
        through the batch API, skips the wrappers inside it: put behavior that should run once per model request in
        [`wrap_model_request`][pydantic_ai.capabilities.AbstractCapability.wrap_model_request] instead.

        Under [durable execution](../durable_execution/overview.md), requests are sent from a durable unit (an
        activity, step or task), so this is called there too, with the model the unit rebuilds; in a Temporal
        activity, on the agent's own capabilities rather than ones
        [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run] returned. Return a wrapper that doesn't do
        I/O when it's created. The wrapper that's applied outside the unit answers questions like
        [`continuation_delay`][pydantic_ai.models.Model.continuation_delay] without sending anything.

        Not called for a capability with
        [`defer_loading`][pydantic_ai.capabilities.AbstractCapability.defer_loading] set.
        """
        return None

    # --- Tool preparation hooks ---

    async def prepare_tools(
        self,
        ctx: RunContext[AgentDepsT],
        tool_defs: list[ToolDefinition],
    ) -> list[ToolDefinition]:
        """Filter or modify function tool definitions for this step.

        Receives **function** tools only. For [output tools][pydantic_ai.output.ToolOutput],
        override
        [`prepare_output_tools`][pydantic_ai.capabilities.AbstractCapability.prepare_output_tools]
        — it runs separately, with `ctx.retry`/`ctx.max_retries` reflecting the **output**
        retry budget instead of the function-tool budget.

        Return a filtered or modified list. The result flows into both the model's request
        parameters and `ToolManager.tools`, so filtering also blocks tool execution.

        Once a deferred capability is loaded, this receives every function tool, as an always-on
        capability does. Its own toolsets aren't listed before the load, so their tools first reach
        the model at the load, already prepared: a tool it hides or a description it rewrites never
        does. Before the load it runs only over a tool listed outside the capability that claims it
        (one whose `capability_id` is the capability's), with `ctx.capability_active` set to `False`,
        and can hide or rewrite that tool but not add one.
        """
        return tool_defs

    async def prepare_output_tools(
        self,
        ctx: RunContext[AgentDepsT],
        tool_defs: list[ToolDefinition],
    ) -> list[ToolDefinition]:
        """Filter or modify output tool definitions for this step.

        Receives only [output tools][pydantic_ai.output.ToolOutput]. `ctx.retry` and
        `ctx.max_retries` reflect the **output** retry budget (agent-level
        `max_output_retries`), matching the output hook lifecycle.

        Return a filtered or modified list. The result flows into both the model's request
        parameters and `ToolManager.tools`, so filtering also blocks tool execution.
        """
        return tool_defs

    # --- Run lifecycle hooks ---

    async def before_run(
        self,
        ctx: RunContext[AgentDepsT],
    ) -> None:
        """Called before the agent run starts, inside `wrap_run`.

        Observe-only; use `wrap_run` for modification.

        A realtime session is a run. ContextVars set here are ambient in its instruction
        resolution, pump and tool tasks, and the caller's `async with` block.
        """

    async def after_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        result: AgentRunResult[Any],
    ) -> AgentRunResult[Any]:
        """Modify the run result after iteration or error recovery, inside `wrap_run`.

        Not called when `wrap_run` returns without calling its handler, or recovers an error by
        returning its own result. It is called when `on_run_error` recovers a run-body failure.

        It is also called when the handler produces a result while a cancellation is pending, but
        the run still ends cancelled after this hook returns.
        Put cancellation-safe cleanup in [`wrap_run`][pydantic_ai.capabilities.AbstractCapability.wrap_run]
        (a `try`/`finally` around `handler()`), which does observe the `CancelledError`.

        For a realtime session, the result is produced when the session closes; a transformed result
        becomes `session.result` before the caller leaves the `async with` boundary.

        A [`compact_history()`][pydantic_ai.agent.AbstractAgent.compact_history] run ends after its compaction
        step without a model response, so its result's `output` is `None`, whatever the agent's `output_type`.
        """
        return result

    async def wrap_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        handler: WrapRunHandler,
    ) -> AgentRunResult[Any]:
        """Wrap the complete agent-run lifecycle.

        `handler()` runs `before_run`, the run body with `on_run_error` recovery, and
        `after_run`. Returning without calling `handler()` skips that lifecycle.

        The result `handler()` returns for a
        [`compact_history()`][pydantic_ai.agent.AbstractAgent.compact_history] run has an `output` of `None`,
        whatever the agent's `output_type`: that run ends after its compaction step without a model response.

        If `handler()` raises and this method catches the exception and returns a result instead,
        the error is suppressed and the recovery result is used directly without `after_run`.
        Once [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] has yielded its result, an error
        raised in its `async with` block is still raised to the caller after a recovery, because the block
        can't receive the recovered result.

        Note: if the caller cancels the run (e.g. by breaking out of an
        `iter()` loop, or by raising `GeneratorExit` or `KeyboardInterrupt` in its `async with` block,
        as closing a generator that owns the run does), this method receives an `asyncio.CancelledError`.
        Implementations that hold resources should handle cleanup accordingly. Cancellation is
        terminal: the hook may observe it and clean up, but cannot recover the run to success.

        A realtime session is a run: `handler()` resolves when the session closes. ContextVars set
        before calling it are ambient in instruction resolution, pumps, tool tasks, and the caller's
        block. Downward ContextVar propagation is one-way; keep bidirectional per-run state on the
        `for_run` copy's instance attributes. Suppression and result transformation apply at the
        session's `async with` boundary, after the caller may have observed events in real time.
        """
        return await handler()

    async def on_run_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        error: BaseException,
    ) -> AgentRunResult[Any]:
        """Called inside `wrap_run` when the run body fails with an exception.

        This is the error counterpart to
        [`after_run`][pydantic_ai.capabilities.AbstractCapability.after_run].

        **Raise** the original `error` (or a different exception) to propagate it.
        **Return** an [`AgentRunResult`][pydantic_ai.run.AgentRunResult] to suppress
        the error, continue through `after_run`, and recover the run.

        Recovery happens before control returns to `wrap_run`, so wrap hooks only observe
        failures that this hook does not recover.

        Only failures of the run body reach this hook. An exception from `before_run` or
        `after_run`, including another capability's, goes straight to `wrap_run`, so release
        resources acquired in `before_run` from `wrap_run` (a `try`/`finally` around `handler()`).

        Cancellation is terminal: the hook may observe it and clean up, but cannot recover the
        run to success. A result returned for a cancellation is discarded, and `wrap_run` still
        sees the `CancelledError`.

        Not called for `GeneratorExit` or `KeyboardInterrupt`.

        For a realtime session, returning a recovery result sets `session.result` and suppresses the
        error at the caller's `async with` boundary, after events may already have been observed.
        Once [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] has yielded its result, an error
        raised in its `async with` block is still raised to the caller after a recovery, because the block
        can't receive the recovered result.
        """
        raise error

    # --- Activation lifecycle hooks ---

    async def on_activate(
        self,
        ctx: RunContext[AgentDepsT],
    ) -> None:
        """Called when this capability becomes active in a run: the place to set up what it needs to work.

        *Active* means in force on the current step, as in
        [`ctx.active_capability_ids`][pydantic_ai.tools.RunContext.active_capability_ids]. It fires once per
        activation, not once per run:

        - at the run's first model request, for a capability that is always on and for a deferred one
          ([`defer_loading=True`][pydantic_ai.capabilities.AbstractCapability.defer_loading]) already loaded in the
          message history the run resumes from;
        - when a deferred capability is loaded during the run, by the model's `load_capability` call or from code
          with [`ctx.load_capability()`][pydantic_ai.tools.RunContext.load_capability]: in the `load_capability`
          call for a load by the model, and at the next model request for one from code;
        - again when a capability is loaded again after it stopped being active, such as one a
          [`DynamicCapability(per_run_step=True)`][pydantic_ai.capabilities.DynamicCapability] stopped returning and
          then returned again.

        Capabilities that become active at the same point are activated first to last, in the order their other hooks
        run, so an outer capability is set up before the ones it wraps.

        For a capability that is always on, or deferred and already loaded in the history, "the run's first model
        request" is the first step's request preparation, after the first step's node hooks, model selection,
        per-step `DynamicCapability` factories and tool preparation: `before_node_run` and `wrap_node_run` for the
        `UserPromptNode` and the first `ModelRequestNode`, model selection (such as `SelectModel`), the factories of a
        per-step `DynamicCapability`, and `prepare_tools` and dynamic toolset functions can all run on that first
        step before this does, so they must not depend on what it sets up. Put state those hooks need in
        [`before_run`][pydantic_ai.capabilities.AbstractCapability.before_run]. A deferred capability loaded mid-run
        has no such window: its other hooks only run once it's active.

        Run it for setup that must also happen for a capability loaded mid-run, which
        [`before_run`][pydantic_ai.capabilities.AbstractCapability.before_run] and
        [`wrap_run`][pydantic_ai.capabilities.AbstractCapability.wrap_run] don't cover: they run once, when the run
        starts, and aren't run late for a capability loaded after that. Pair it with
        [`on_deactivate`][pydantic_ai.capabilities.AbstractCapability.on_deactivate], which releases what this sets up.

        The toolsets the capability contributes are entered before this runs, so the hook can use them. If it raises
        for a capability the model loads, the load fails like a toolset that can't be entered: the model reads why in
        the `load_capability` result, the capability stays unloaded, and `on_deactivate` isn't called for it. A
        [`UserError`][pydantic_ai.exceptions.UserError] or [`AgentRunError`][pydantic_ai.exceptions.AgentRunError],
        which the model can't fix, is raised as it is instead, as it would be for a capability that's always on.
        If it raises at the run's first model request, or for a load from code, the exception is raised from that step's
        node, like any other error there: [`on_node_run_error`][pydantic_ai.capabilities.AbstractCapability.on_node_run_error]
        and [`on_run_error`][pydantic_ai.capabilities.AbstractCapability.on_run_error] see it and can recover the run.
        Since the toolsets are already entered, and may have connected, a check meant to keep them from connecting
        belongs before the load, not here.

        A deferred capability's hooks are skipped until it is loaded, so for the capabilities inside a deferred group
        this runs when the group is loaded.

        Don't rely on it running in the task `on_deactivate` runs in. In an agent run it never does: at the start of the
        run it runs in the task of the first step's node, and for a load by the model in the `load_capability` tool
        call's own task. A `ContextVar` it sets, or a task group or cancel scope it opens, doesn't last until
        `on_deactivate`. Start background work on [`ctx.in_flight`][pydantic_ai.tools.RunContext.in_flight] instead,
        and keep what `on_deactivate` needs on the capability instance.

        Like `before_run`, this runs in workflow code in a durable run, so I/O it does has to go through a durable
        operation, and it fires at the same points when the run replays, since they're decided from message history.
        A realtime session is a run, so this fires once the session's toolsets are entered.
        """

    async def on_deactivate(
        self,
        ctx: RunContext[AgentDepsT],
    ) -> None:
        """Called when this capability stops being active in a run, to release what `on_activate` set up.

        It fires for every capability that was activated and is still active when the run ends, in reverse order of
        activation, after the run's [in-flight work][pydantic_ai.tools.RunContext.in_flight] that doesn't outlive it
        has stopped and before the capability's toolsets are exited. It runs even if the run fails or is cancelled.
        A shield protects cleanup from enclosing AnyIO cancel scopes, but a direct `asyncio.Task.cancel()` can
        interrupt an awaiting hook and skip subsequent hooks. Put cleanup here rather than in
        [`after_run`][pydantic_ai.capabilities.AbstractCapability.after_run], which a failed or cancelled run may skip.
        When the run ends, [`ctx.run_error`][pydantic_ai.tools.RunContext.run_error] is the exception it is ending
        with, the one its body failed or was cancelled with or one raised while ending it, or `None` if it succeeded,
        so cleanup can tell the two apart as `wrap_run` can: for instance, to drop an error closing a resource when the
        run already failed, so the run's own error is the one reported. This runs before
        [`on_run_error`][pydantic_ai.capabilities.AbstractCapability.on_run_error] and the rest of `wrap_run`, which can
        still recover the run from that error.

        A capability that a [`DynamicCapability(per_run_step=True)`][pydantic_ai.capabilities.DynamicCapability] stops
        returning stops being active at the step that drops it: this fires for it as that step is prepared, before the
        step's model request and before the capability's toolsets are exited, and not again when the run ends.

        An explicit unload fires this hook when the unload takes effect, not when it is queued. Loading the
        capability again calls `on_activate` again.

        It fires once per activation. It isn't called for a capability whose `on_activate` raised, or that was never
        activated.

        If it raises, the other capabilities deactivated at the same point still are, and the exception is raised once
        all of them were: several are raised together in an `ExceptionGroup`. If an explicit unload or a per-step drop
        triggers the hook, the error propagates from that step. Cleanup isn't retried at run end. When the run is cancelled, the
        cancellation is what the run raises, not the exception from this hook.

        Like `on_activate`, this runs in workflow code in a durable run, so it runs again when the run replays, at the
        same points, since they're decided from message history and the per-step factory, which has to be
        deterministic: keep the hook deterministic too, and do I/O or any other external side effect through a durable
        operation.
        """

    # --- Node run lifecycle hooks ---

    async def before_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: AgentNode[AgentDepsT],
    ) -> AgentNode[AgentDepsT]:
        """Observe or replace a graph node before it executes, inside `wrap_node_run`."""
        return node

    async def after_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: AgentNode[AgentDepsT],
        result: NodeResult[AgentDepsT],
    ) -> NodeResult[AgentDepsT]:
        """Modify a node result after execution or error recovery, inside `wrap_node_run`.

        The result is the next node or `End`.

        Not called for a node interrupted by cancellation — including a cancellation the node
        itself absorbed and completed through, which the framework re-asserts at the node
        boundary: cancellation skips downstream hooks. Put cancellation-safe cleanup in
        [`wrap_node_run`][pydantic_ai.capabilities.AbstractCapability.wrap_node_run]
        (a `try`/`finally` around `handler()`), which does observe the `CancelledError`.
        (A hook that catches the `CancelledError` *and* calls `Task.uncancel()` takes over the
        cancellation bookkeeping for that boundary, so this hook does fire for that node —
        the run itself still ends cancelled at the next boundary.)
        """
        return result

    async def wrap_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: AgentNode[AgentDepsT],
        handler: WrapNodeRunHandler[AgentDepsT],
    ) -> NodeResult[AgentDepsT]:
        """Wrap the complete node-run lifecycle.

        `handler(node)` runs `before_node_run`, node execution with `on_node_run_error` recovery,
        and `after_node_run`, returning the next node or `End`. Returning without calling
        `handler()` skips that lifecycle; calling it multiple times runs the lifecycle each time.

        Override to inspect or modify nodes before execution, inspect or modify
        the returned next node, call `handler` multiple times (retry), or
        return a different node to redirect graph progression.

        Note: this hook fires however the run is driven -- [`agent.run()`][pydantic_ai.agent.AbstractAgent.run],
        [`agent.run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream], an
        [`agent.iter()`][pydantic_ai.agent.Agent.iter] run advanced with
        [`agent_run.next()`][pydantic_ai.run.AgentRun.next], and a bare `async for node in agent_run:`
        loop, which advances through `next()` too. The one exception is the final
        [`ModelRequestNode`][pydantic_ai.agent.ModelRequestNode] under `run_stream()`, which hands back
        the result mid-stream and so only fires `before_node_run`.

        When using `agent.run()` with `event_stream_handler`, the handler wraps both streaming and
        graph advancement. `agent.run_stream()` is the documented exception: `before_node_run`
        fires before streaming, and the final streamed `ModelRequestNode` skips `wrap_node_run` and
        `after_node_run`; for non-final streamed nodes, the wrapper encloses only graph advancement,
        followed by the error and after hooks.

        A cancelled run delivers `asyncio.CancelledError` through `handler()`. Cancellation is
        terminal: the hook may observe it and clean up, but cannot recover the run to success —
        even a returned `End` result is discarded once a cancellation is pending.
        """
        return await handler(node)

    async def on_node_run_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: AgentNode[AgentDepsT],
        error: Exception,
    ) -> NodeResult[AgentDepsT]:
        """Called inside `wrap_node_run` when core graph-node execution fails.

        This is the error counterpart to
        [`after_node_run`][pydantic_ai.capabilities.AbstractCapability.after_node_run].

        **Raise** the original `error` (or a different exception) to propagate it.
        **Return** a next node or `End` to recover and continue the graph.

        Recovery happens before control returns to `wrap_node_run`, so wrap hooks only observe
        failures that this hook does not recover. In the `agent.run_stream()` exception described
        on `wrap_node_run`, recovery instead follows the post-stream wrapper.

        Useful for recovering from
        [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior]
        by redirecting to a different node (e.g. retry with different model settings).
        """
        raise error

    # --- Event hooks ---

    async def on_event(self, ctx: RunContext[AgentDepsT], *, event: AgentStreamEvent) -> None:
        """React to every event in the run's event stream.

        This includes model response stream events, tool events, deferred and enqueued-message events,
        [`CustomEvent`][pydantic_ai.messages.CustomEvent]s, and
        [`CapabilityEvent`][pydantic_ai.messages.CapabilityEvent]s. The default implementation dispatches
        to methods marked with [`on_event`][pydantic_ai.capabilities.on_event], in definition order.

        Override this method for fully dynamic handling. Call `super().on_event(...)` to retain marked
        method dispatch. A capability receives events it emits itself. Events emitted by a listener
        enter the stream after the event being handled.
        """
        for method in collect_on_event_methods(type(self)):
            if not method.event_types or isinstance(event, method.event_types):
                await method.__get__(self, type(self))(ctx, event)

    async def wrap_run_event_stream(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        stream: AsyncIterable[AgentStreamEvent],
    ) -> AsyncIterable[AgentStreamEvent]:
        """Wrap a run or realtime session's consumer-facing event stream.

        For classic runs, the wrapper is applied where each node's stream is produced, so it fires
        however the run is driven — including under [`agent.iter()`][pydantic_ai.agent.Agent.iter]
        and when the caller streams a node itself with `node.stream()`. For realtime sessions, it
        wraps the `async for event in session` view. A wrapper must yield events appropriate for the
        stream it wraps.

        Transformations affect only what the stream consumer sees. They never change realtime
        session history, tool execution, or the classic run's accumulated response and output.

        Note: when this method is overridden (or [`Hooks.on.event`][pydantic_ai.capabilities.hooks.Hooks.on]
        / [`Hooks.on.run_event_stream`][pydantic_ai.capabilities.hooks.Hooks.on] are registered),
        `agent.run()` and [`AgentRun.next()`][pydantic_ai.run.AgentRun.next] automatically enable
        streaming mode so this hook fires even without an explicit `event_stream_handler`.
        """
        try:
            async for event in stream:
                yield event
        finally:
            await _utils.aclose_if_supported(stream)

    # --- Model request lifecycle hooks ---

    async def process_history(self, ctx: RunContext[AgentDepsT], messages: list[ModelMessage]) -> list[ModelMessage]:
        """Rewrite the message history before it's sent to the model, or return `messages` unchanged.

        Called inside `wrap_model_request` once per request step, before any attempt at the model call, with the
        persisted history plus the new request. What it returns is sent, and replaces the run's message history: later
        requests, [`all_messages()`][pydantic_ai.agent.AgentRunResult.all_messages] and the hooks after it start from
        it. Use it to filter, redact or trim the history. To change only what one request sends, use
        [`before_model_request`][pydantic_ai.capabilities.AbstractCapability.before_model_request] or
        [`prepare_model_request`][pydantic_ai.capabilities.AbstractCapability.prepare_model_request] instead.
        [`ProcessHistory`][pydantic_ai.capabilities.ProcessHistory] implements this hook with a history processor
        function.

        Every capability's `process_history` runs, in capability order, before any capability's
        `before_model_request`, so it gets the messages the capabilities ahead of it left, and the capabilities after
        it get its result. It never sees a message a `before_model_request` hook added for this request only, which
        also means it can't persist one. Every attempt of the step, such as each model [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] tries,
        is sent the same processed history, and the next step processes the history again, as it then stands.
        A [realtime session](../realtime/capabilities.md#processing-seeded-history), which has no request steps, runs
        it once over the history it's seeded with, before it connects.

        Compaction has a hook of its own,
        [`compact_history`][pydantic_ai.capabilities.AbstractCapability.compact_history], which runs per attempt,
        after this one, so it compacts the processed history. A call to
        [`RunContext.request_compaction`][pydantic_ai.tools.RunContext.request_compaction] from here is served by the
        step's first attempt. A compaction keeps the standing system prompt of the history it's given ahead of its
        summary, so a processor that drops or reorders the leading system prompt changes what it keeps.

        While it runs for a request step, `ctx.model`, `ctx.model_settings` and the read-only
        `ctx.model_request_parameters` describe the request as it enters the step. (When a realtime session processes
        the history it was seeded with, `ctx.model_request_parameters` is `None` and `ctx.model_settings` holds the
        session's [`RealtimeModelSettings`][pydantic_ai.realtime.RealtimeModelSettings].) `ctx.model` is the model the
        run or [`get_model`][pydantic_ai.capabilities.AbstractCapability.get_model] selected for the step, or the one a
        [`wrap_model_request`][pydantic_ai.capabilities.AbstractCapability.wrap_model_request] hook set on
        `request_context`. It isn't a model that a later swap picks: not one a `before_model_request` hook assigns,
        since that runs after every `process_history`, and not the model that serves an attempt, which is chosen per
        attempt, after the step's hooks. A [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] is therefore
        `ctx.model` itself, not the model it falls back to, and neither
        [`get_wrapper_model`][pydantic_ai.capabilities.AbstractCapability.get_wrapper_model] nor a
        [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest] to another model has been applied. Work that
        depends on the serving model belongs in
        [`prepare_model_request`][pydantic_ai.capabilities.AbstractCapability.prepare_model_request].

        Return new message and part objects for what you change, for instance with `dataclasses.replace`, rather than
        mutating the ones the history holds. Under durable execution this runs in workflow code, like
        `before_model_request`, so it runs again on replay and has to be deterministic. For I/O, such as a model
        that summarizes, decorate the hook itself with
        [`durable_operation`][pydantic_ai.capabilities.durable_operation], which makes it one durable unit per step,
        or call a `durable_operation` from it. A decorated hook's `ctx` is the one the unit gets: an engine that
        serializes the run context into the unit, such as Temporal, carries neither `ctx.model_settings` nor
        `ctx.model_request_parameters`, and reading them raises a [`UserError`][pydantic_ai.exceptions.UserError].
        To use them there, read them in an undecorated hook and pass what the work needs to a `durable_operation`
        it calls.
        """
        return messages

    async def _process_history_step(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """This capability's part of a request step's history pass: `process_history` and its write-back.

        The processed history is what the request sends, and is written back to the run's history before the next
        capability's `process_history` runs, so the attempts and their compaction see it. Containers run their
        children's steps in order. The `before_model_request` pass follows once every capability has processed the
        history.
        """
        # Containers and wrappers only reach here for a capability that has its own `process_history`.
        previous = request_context.messages
        messages = await _process_history_held(self, ctx, list(previous))
        # A revocation outlives whatever the processor dropped, as it outlives compaction.
        messages = keep_revocations_after_processing(previous, messages, deferred_ids=deferred_capability_ids(ctx))
        request_context.messages = messages.copy()
        ctx.messages[:] = messages
        # A `before_model_request` may still append to history the deprecated way.
        keep_mirroring(previous, request_context)
        return request_context

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Called inside `wrap_model_request` once per request step, before any attempt at the model call.

        Can modify the model, request-only messages, settings, and parameters. Persistent history
        changes must be made through [`RunContext.messages`][pydantic_ai.tools.RunContext.messages], or by
        [`process_history`][pydantic_ai.capabilities.AbstractCapability.process_history], which runs for every
        capability before this hook runs for any.
        [`model_request_parameters.instruction_parts`][pydantic_ai.models.ModelRequestParameters.instruction_parts]
        is the source of truth for instructions: rewriting them changes what the model receives.

        Exceptions propagate through the wrap chain and are not passed to `on_model_request_error`. A
        [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] requests another model attempt and counts
        against the output retry budget. Work that depends on the model that will actually serve
        the request belongs in
        [`prepare_model_request`][pydantic_ai.capabilities.AbstractCapability.prepare_model_request],
        which runs before each attempt.
        """
        return request_context

    async def prepare_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Called before each *attempt* at a model request, once the serving model is known.

        This is the hook for work that depends on which model is about to run: context-window fitting,
        per-profile message translation. Compaction has a hook of its own,
        [`compact_history`][pydantic_ai.capabilities.AbstractCapability.compact_history], which runs after this one.
        Unlike
        [`before_model_request`][pydantic_ai.capabilities.AbstractCapability.before_model_request],
        which runs once per request step while the model may still change,
        `request_context.model` here is the model that will actually serve the request, and
        `request_context.attempt` says which attempt this is.

        It runs again for every attempt a hook asks for by raising
        [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest], so a capability never
        inherits preparation done for a different model. Anything that should happen once per
        request step regardless of how many models are tried belongs in
        [`process_history`][pydantic_ai.capabilities.AbstractCapability.process_history] for a history
        processor, or `before_model_request`, such as for an injected message.

        Changes to `request_context` shape the request that goes on the wire for this attempt and are
        not persisted to the agent's message history; the next attempt starts again from what
        `before_model_request` produced, also when the attempt compacts the history: see
        [request-only changes and compaction](../capabilities/custom.md#request-only-changes-and-compaction).
        Changes made through
        [`RunContext.messages`][pydantic_ai.tools.RunContext.messages], the run's persistent history,
        do persist, and are not rolled back for a further attempt. Use them for state that doesn't
        depend on the attempt, such as a record an attempt makes that later requests and turns should
        reuse.
        """
        return request_context

    async def after_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        """Called inside `wrap_model_request` after each attempt's model response or recovered error.

        Can modify the response before wrap hooks post-process it and before further agent processing.
        A wrap hook that returns without calling its handler skips this hook.

        Raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to reject the response and
        ask the model to try again. The original response is still appended to message history
        so the model can see what it said. Retries count against the output side of the agent's retry budget.

        Raise [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest] to reject the response
        and make another attempt, optionally on another model, as `ModelFallback` does. The rejected
        response is not added to message history, but its usage is still counted. A streamed response
        has already reached the consumer, so the stream reports its rejection and then streams the next
        attempt. Raising `RetryModelRequest` for a response the consumer stopped reading or cancelled
        before it ended, or that `run_stream()` is streaming, is a `UserError`.
        """
        return response

    async def wrap_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        handler: WrapModelRequestHandler,
    ) -> ModelResponse:
        """Wraps the complete model-request lifecycle.

        Calling `handler(request_context)` runs `process_history` and `before_model_request`, then one or more attempts,
        each of which runs `prepare_model_request`, the model call with `on_model_request_error`
        recovery, and `after_model_request`. A hook makes another attempt by raising
        [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest]. Returning without calling
        `handler` skips that inner lifecycle. A wrapper may call it only once.

        Raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to skip `on_model_request_error`
        and directly retry the model request with a retry prompt. If the handler was called,
        the model response is preserved in history for context (same as `after_model_request`).

        In a [`compact_history()`][pydantic_ai.agent.AbstractAgent.compact_history] run, the handler compacts the
        history and then ends the run without sending the request, by raising a `BaseException` that isn't an
        `Exception`. Let it propagate: `except Exception` doesn't catch it, and a `try`/`finally` sees it.
        """
        return await handler(request_context)

    async def on_model_request_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        error: Exception,
    ) -> ModelResponse:
        """Called when an attempt's core model call fails with an exception.

        This is the error counterpart to
        [`after_model_request`][pydantic_ai.capabilities.AbstractCapability.after_model_request].
        Recovery runs inside the wrapped handler, so wrap hooks observe the recovered response,
        not the handled exception. Exceptions from `before_model_request`, `prepare_model_request`,
        `after_model_request`, or `wrap_model_request` are outside this hook's scope.

        **Raise** the original `error` (or a different exception) to propagate it.
        **Return** a [`ModelResponse`][pydantic_ai.messages.ModelResponse] to suppress
        the error and use the response as if the model call succeeded.
        Returning anything else raises [`UserError`][pydantic_ai.exceptions.UserError].
        **Raise** [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to retry the model request
        with a retry prompt instead of recovering or propagating.
        **Raise** [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest] to make another
        attempt, optionally on another model, as `ModelFallback` does.

        Not called for [`SkipModelRequest`][pydantic_ai.exceptions.SkipModelRequest]
        or [`ModelRetry`][pydantic_ai.exceptions.ModelRetry].
        """
        raise error

    async def compact_history(self, ctx: RunContext[AgentDepsT], request: CompactionRequest) -> CompactionResult | None:
        """Compact the message history for the model that will serve the next request, or return `None` to leave it to the next capability.

        Called for an attempt at a model request when compaction was asked for with
        [`RunContext.request_compaction`][pydantic_ai.tools.RunContext.request_compaction], or with reason
        `'context_overflow'` when the model rejected the attempt for exceeding its context window, to send it to
        that model once more. It runs after the
        [`prepare_model_request`][pydantic_ai.capabilities.AbstractCapability.prepare_model_request] hooks, with
        [`request.conversation_request.model`][pydantic_ai.capabilities.CompactionModelRequest.model] set to the
        model about to serve the attempt. Capabilities are asked in order and the first result is used, so
        capability order is the fallback chain: a capability that can't compact for this model, or this request,
        returns `None`.

        The returned [`CompactionResult.messages`][pydantic_ai.capabilities.CompactionResult.messages] are sent in
        place of [`request.messages`][pydantic_ai.capabilities.CompactionRequest.messages], and replace the run's
        message history once a response to them is accepted. What's committed has the persistent originals of the
        messages it kept, and what's sent has this request's own changes to them; see
        [`CompactionRequest.messages`][pydantic_ai.capabilities.CompactionRequest.messages]. A compaction for a model
        that then fails is discarded, and its usage is counted like a failed attempt's. A
        [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError] raised here fails the attempt like an error from the
        model itself, so it reaches
        [`on_model_request_error`][pydantic_ai.capabilities.AbstractCapability.on_model_request_error] and
        [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] can move on to another model.

        Core emits the [`CompactionStartEvent`][pydantic_ai.messages.CompactionStartEvent] and
        [`CompactionEndEvent`][pydantic_ai.messages.CompactionEndEvent] around the hooks, and checks the result:
        it has to contain its [`part`][pydantic_ai.capabilities.CompactionResult.part], with a summary or a
        provider's encrypted content, and end with the request being answered. A summary in a `ModelRequest` has to
        come after the standing system prompt the history it was given opens with, which the result keeps first.
        Under durable execution this runs in workflow code; requests through
        `request.conversation_request.model` are durable model operations, and other I/O belongs in a
        [`durable_operation`][pydantic_ai.capabilities.durable_operation].
        """
        return None

    # --- Tool validate lifecycle hooks ---

    async def before_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
    ) -> RawToolArgs:
        """Modify raw args before validation.

        The returned args feed validation and execution only: the tool call in the message history
        keeps the model's arguments. `call` is that history part, so to record a rewrite there too,
        assign it to `call.args` as well. Also clear `call.id`, since OpenAI Responses replays its own
        stored copy of a call that keeps its item ID; keep the original in `call.provider_details`
        if it should stay visible.

        Raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to skip validation and
        ask the model to redo the tool call.

        A tool call can only be deferred once its arguments have been validated, so raising
        [`CallDeferred`][pydantic_ai.exceptions.CallDeferred] or
        [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] here is a `UserError`. Defer
        from [`after_tool_validate`][pydantic_ai.capabilities.AbstractCapability.after_tool_validate],
        a tool's `args_validator`, or
        [`before_tool_execute`][pydantic_ai.capabilities.AbstractCapability.before_tool_execute].
        """
        return args

    async def after_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        """Modify validated args after validation or error recovery, inside `wrap_tool_validate`.

        Raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to reject the validated args
        and ask the model to redo the tool call.

        The arguments are valid by this point, so raising
        [`CallDeferred`][pydantic_ai.exceptions.CallDeferred] or
        [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] here defers the call — the tool
        isn't executed, and the deferral joins the run's
        [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] with the validated arguments.

        This hook also runs when the tool's `args_validator` already deferred the call, so it stays
        a reliable gate on validated arguments: rejecting here wins over that deferral, deferring
        here replaces it, and the args returned here are the ones the deferred call carries.
        """
        return args

    async def wrap_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
        handler: WrapToolValidateHandler,
    ) -> ValidatedToolArgs:
        """Wrap the complete tool-validation lifecycle.

        `handler()` runs `before_tool_validate`, argument validation with
        `on_tool_validate_error` recovery, and `after_tool_validate`. Returning without calling
        `handler()` skips that lifecycle; calling it multiple times runs the lifecycle each time.

        Deferring with [`CallDeferred`][pydantic_ai.exceptions.CallDeferred] or
        [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] is allowed *after* `handler()`
        has returned, when the arguments are known to be valid; raising one before that is a
        `UserError`.
        """
        return await handler(args)

    async def on_tool_validate_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
        error: ValidationError | ModelRetry,
    ) -> ValidatedToolArgs:
        """Called inside `wrap_tool_validate` when core tool argument validation fails.

        This is the error counterpart to
        [`after_tool_validate`][pydantic_ai.capabilities.AbstractCapability.after_tool_validate].
        Fires for `ValidationError` (schema mismatch) and
        [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] (custom validator rejection).

        **Raise** the original `error` (or a different exception) to propagate it.
        **Return** validated args to suppress the error and continue as if validation passed.

        Recovery happens before control returns to `wrap_tool_validate`, so wrap hooks only observe
        failures that this hook does not recover.

        Not called for [`SkipToolValidation`][pydantic_ai.exceptions.SkipToolValidation], or when a
        tool's `args_validator` raises [`CallDeferred`][pydantic_ai.exceptions.CallDeferred] or
        [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] — those are control flow, not
        errors, and the call is deferred instead of executed.

        Raising a deferral *from this hook* is a `UserError`: it only runs because validation failed,
        so there are no valid arguments to show whoever would resolve the deferral.
        """
        raise error

    # --- Tool execute lifecycle hooks ---

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        """Modify validated args before execution.

        Raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to skip execution and
        ask the model to redo the tool call.

        This is the hook to defer from: raising
        [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] or
        [`CallDeferred`][pydantic_ai.exceptions.CallDeferred] here defers the call *before* the tool
        function runs, so nothing happens until it's resolved.
        """
        return args

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        """Modify result after execution.

        Raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to reject the tool result
        and ask the model to redo the tool call.

        Deferring from here is accepted but rarely what you want: the tool function has already run,
        so its side effects happened and `result` is discarded. Defer from
        [`before_tool_execute`][pydantic_ai.capabilities.AbstractCapability.before_tool_execute]
        instead.
        """
        return result

    async def wrap_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        """Wrap the complete tool-execution lifecycle.

        `handler()` runs `before_tool_execute`, tool execution with `on_tool_execute_error`
        recovery, and `after_tool_execute`. Returning without calling `handler()` skips that
        lifecycle; calling it multiple times runs the lifecycle each time.

        Defer before calling `handler()`: a deferral raised after it has returned is accepted, but
        the tool function already ran and its result is discarded. Defer from
        [`before_tool_execute`][pydantic_ai.capabilities.AbstractCapability.before_tool_execute]
        instead.
        """
        return await handler(args)

    async def on_tool_execute_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> Any:
        """Called inside `wrap_tool_execute` when core tool execution fails with an exception.

        This is the error counterpart to
        [`after_tool_execute`][pydantic_ai.capabilities.AbstractCapability.after_tool_execute].

        **Raise** the original `error` (or a different exception) to propagate it.
        **Return** any value to suppress the error and use it as the tool result.
        **Raise** [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to ask the model to
        redo the tool call instead of recovering or propagating.

        Recovery happens before control returns to `wrap_tool_execute`, so wrap hooks only observe
        failures that this hook does not recover.

        Not called for control flow exceptions
        ([`SkipToolExecution`][pydantic_ai.exceptions.SkipToolExecution],
        [`CallDeferred`][pydantic_ai.exceptions.CallDeferred],
        [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired]),
        retry signals ([`ToolRetryError`][pydantic_ai.exceptions.ToolRetryError]
        from [`ModelRetry`][pydantic_ai.exceptions.ModelRetry]), or failure signals
        ([`ToolFailedError`][pydantic_ai.exceptions.ToolFailedError]
        from [`ToolFailed`][pydantic_ai.exceptions.ToolFailed]).
        Use [`wrap_tool_execute`][pydantic_ai.capabilities.AbstractCapability.wrap_tool_execute]
        to intercept retries or failures.
        """
        try:
            raise error
        finally:
            # The raised error's traceback holds this frame; clear its error reference to release ctx.deps.
            del error

    # --- Output validate lifecycle hooks ---

    async def before_output_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: RawOutput,
    ) -> RawOutput:
        """Modify raw model output before validation/parsing.

        The primary hook for pre-parse repair and normalization of model output.
        Fires only for structured output that requires parsing: prompted, native,
        tool, and union output. Does **not** fire for plain text or image output.

        For structured text output, `output` is the raw text string from the model.
        For tool output, `output` is the raw tool arguments (string or dict).

        Raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to skip validation and
        ask the model to try again with a custom message.

        During streaming, this hook fires on every partial validation attempt as well as
        the final result. Check `ctx.partial_output` to distinguish and avoid expensive
        work on partial results.
        """
        return output

    async def after_output_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
    ) -> Any:
        """Modify validated output after successful parsing inside `wrap_output_validate`.

        `output` is the **semantic value** the model was asked to produce — e.g., a
        `MyModel` instance for `output_type=MyModel`, or `42` for `output_type=int`, or
        the input to a single-arg output function. For multi-arg output functions, this
        is the `dict` of arguments (the genuine multi-value input).

        Note: this differs from *tool* hooks (`after_tool_validate`), which always see
        `dict[str, Any]` — tool args follow the schema contract. Output hooks see the
        semantic output value, regardless of how it's internally represented during
        validation.

        Raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to reject the validated
        output and ask the model to try again.
        """
        return output

    async def wrap_output_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: RawOutput,
        handler: WrapOutputValidateHandler,
    ) -> Any:
        """Wrap the complete output-validation lifecycle.

        `handler()` runs `before_output_validate`, output validation with
        `on_output_validate_error` recovery, and `after_output_validate`. Returning without calling
        `handler()` skips that lifecycle; calling it multiple times runs the lifecycle each time.
        """
        return await handler(output)

    async def on_output_validate_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: RawOutput,
        error: ValidationError | ModelRetry,
    ) -> Any:
        """Called inside `wrap_output_validate` when core output validation fails.

        This is the error counterpart to
        [`after_output_validate`][pydantic_ai.capabilities.AbstractCapability.after_output_validate].

        **Raise** the original `error` (or a different exception) to propagate it.
        **Return** validated output to suppress the error and continue.

        Recovery happens before control returns to `wrap_output_validate`, so wrap hooks only
        observe failures that this hook does not recover.
        """
        raise error

    # --- Output process lifecycle hooks ---

    async def before_output_process(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
    ) -> Any:
        """Modify validated output before processing (extraction, output function call).

        `output` is the **semantic value** — e.g., a `MyModel` instance or `42`, matching
        `after_output_validate`. For multi-arg output functions, it's the `dict` of args.
        See [`after_output_validate`][pydantic_ai.capabilities.AbstractCapability.after_output_validate]
        for a full explanation of the semantic-value contract.

        Raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to skip processing and
        ask the model to try again.
        """
        return output

    async def after_output_process(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
    ) -> Any:
        """Modify result after output processing inside `wrap_output_process`.

        Raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to reject the result
        and ask the model to try again.
        """
        return output

    async def wrap_output_process(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
        handler: WrapOutputProcessHandler,
    ) -> Any:
        """Wrap the complete output-processing lifecycle.

        `handler()` runs `before_output_process`, output processing with
        `on_output_process_error` recovery, and `after_output_process`. Returning without calling
        `handler()` skips that lifecycle; calling it multiple times runs the lifecycle each time.

        During streaming, this fires only when partial validation succeeds, and on the
        final result. Check `ctx.partial_output` to skip expensive work on partial results.
        """
        return await handler(output)

    async def on_output_process_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
        error: Exception,
    ) -> Any:
        """Called inside `wrap_output_process` when core output processing fails with an exception.

        This is the error counterpart to
        [`after_output_process`][pydantic_ai.capabilities.AbstractCapability.after_output_process].

        **Raise** the original `error` (or a different exception) to propagate it.
        **Return** any value to suppress the error and use it as the output.

        Recovery happens before control returns to `wrap_output_process`, so wrap hooks only
        observe failures that this hook does not recover.

        Not called for retry signals ([`ToolRetryError`][pydantic_ai.exceptions.ToolRetryError]
        from [`ModelRetry`][pydantic_ai.exceptions.ModelRetry]).
        """
        raise error

    # --- Deferred tool call hooks ---

    async def handle_deferred_tool_calls(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        requests: DeferredToolRequests,
    ) -> DeferredToolResults | None:
        """Handle deferred tool calls (approval-required or externally-executed) inline during an agent run.

        Called by `ToolManager` when:

        - a tool raises [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] or
          [`CallDeferred`][pydantic_ai.exceptions.CallDeferred] during execution, or
        - the model calls a tool registered with `requires_approval=True` (see
          [Human-in-the-Loop Tool Approval](../deferred-tools.md#human-in-the-loop-tool-approval))
          or a tool backed by [external execution](../deferred-tools.md#external-tool-execution).

        Uses accumulation dispatch: each capability in the chain receives remaining
        unresolved requests and can resolve some or all of them. Results are merged
        and unresolved calls are passed to the next capability.

        **Return** a [`DeferredToolResults`][pydantic_ai.tools.DeferredToolResults] to resolve
        some or all calls.
        **Return** `None` to leave all calls unresolved.
        """
        return None

    # --- Convenience methods ---

    def prefix_tools(self, prefix: str) -> PrefixTools[AgentDepsT]:
        """Returns a new capability that wraps this one and prefixes its tool names.

        Only this capability's tools are prefixed; other agent tools are unaffected.
        """
        from .prefix_tools import PrefixTools

        return PrefixTools(wrapped=self, prefix=prefix)


def _relocates_tools(root_capability: AbstractCapability[Any]) -> bool:  # pyright: ignore[reportUnusedFunction]
    """Whether a capability in the tree moves the agent's tools behind tools it adds, as code mode and a tool bridge do.

    A tool it moves leaves the tools the model is sent but stays callable through the tool that took it, so leaving the
    list isn't a withdrawal. Nothing tells a moved tool from one that left, so under such a capability, loaded or not,
    no withdrawal is recorded and a still-defined tool's earlier withdrawal isn't enforced: a call to a tool that really
    left is refused as unknown.
    """
    return any(
        capability._moves_tools_behind_its_own  # pyright: ignore[reportPrivateUsage]
        for capability in leaf_capabilities(root_capability)
    )


def leaf_capabilities(capability: AbstractCapability[AgentDepsT]) -> list[AbstractCapability[AgentDepsT]]:
    """Collect the leaf capabilities in a capability tree, in application order."""
    leaves: list[AbstractCapability[AgentDepsT]] = []
    capability.apply(leaves.append)
    return leaves


def reject_durable_unsupported(
    capabilities: Sequence[AbstractCapability[Any]],
    spec: DurabilityEngineSpec,
    *,
    where: Literal['bind', 'run'] = 'bind',
    wrapper: str | None = None,
) -> None:
    """Refuse the first capability in these trees that can't run under the durable execution engine `spec` describes.

    The one check behind every durable refusal of a capability, which asks each leaf its
    [`durable_unsupported_reason`][pydantic_ai.capabilities.AbstractCapability.durable_unsupported_reason]. `where`
    says when it's called: `'bind'` when an agent with a durability capability is built, or one is added to it,
    before its capabilities bind, or when a deprecated wrapper agent, named by `wrapper`, wraps one; `'run'` when a
    run starts inside a durable container, for the capabilities it adds, before they bind and again once they're
    resolved. Both ask the same question for now: refusals that apply only at run start are tracked separately.
    """
    from .wrapper import WrapperCapability

    for leaf in chain.from_iterable(leaf_capabilities(capability) for capability in capabilities):
        if (reason := leaf.durable_unsupported_reason(spec)) is None:
            continue
        # A wrapper answers for what it wraps, so name the capability the reason comes from.
        while isinstance(leaf, WrapperCapability) and leaf.wrapped.durable_unsupported_reason(spec) is not None:
            leaf = leaf.wrapped
        refused = f'`{type(leaf).__name__}` does not support durable execution with {spec.engine_name}'
        if wrapper is not None:
            refused += f', so the deprecated `{wrapper}` cannot wrap an agent that uses it'
        raise UserError(f'{refused}: {reason}. Use it on an agent that runs outside the {spec.durable_container_noun}.')


def durable_container_spec(capabilities: Sequence[AbstractCapability[Any]]) -> DurabilityEngineSpec | None:
    """The engine spec of the durable container a run with these capabilities executes in, or `None` outside one."""
    for leaf in chain.from_iterable(leaf_capabilities(capability) for capability in capabilities):
        if (spec := leaf._durable_container_spec()) is not None:  # pyright: ignore[reportPrivateUsage]
            return spec
    return None


def _held_capabilities(capability: AbstractCapability[Any]) -> Generator[AbstractCapability[Any]]:
    """`capability` and every capability it holds, through wrappers and combined capabilities."""
    from .combined import CombinedCapability
    from .wrapper import WrapperCapability

    yield capability
    if isinstance(capability, WrapperCapability):
        yield from _held_capabilities(capability.wrapped)
    elif isinstance(capability, CombinedCapability):
        for child in capability.capabilities:
            yield from _held_capabilities(child)


def _serves_compaction_for(capability: AbstractCapability[Any], scope: Sequence[AbstractCapability[Any]]) -> bool:
    """Whether `capability` compacts for a request scoped to the capabilities in `scope`.

    It does when it is one of them, wraps one, like a plugin's guard, or is part of one, like a capability `Coder`
    bundles: a combined capability is flattened into the agent's, so its children are what's left to match. Matched
    by identity: the run's capabilities are the objects the agent was given, unless a `for_run` returned a new one.
    """
    held = list(_held_capabilities(capability))
    return any(
        any(target is candidate for candidate in held) or any(capability is part for part in _held_capabilities(target))
        for target in scope
    )


def _combination_roots(capability: AbstractCapability[AgentDepsT]) -> Sequence[AbstractCapability[AgentDepsT]]:
    """Return the branches a surrounding combined capability retains after flattening."""
    from .combined import CombinedCapability, is_deferred_group

    if isinstance(capability, CombinedCapability) and not is_deferred_group(capability):
        return capability.capabilities
    return [capability]


def select_workspace(
    capability: AbstractCapability[AgentDepsT],
    ctx: RunContext[AgentDepsT],
    *,
    ref: WorkspaceRef | None,
    run_layer: AbstractCapability[AgentDepsT] | None = None,
) -> Workspace | None:
    """The workspace the capabilities supply for `ref`, as a `Workspace`, or `None` if none does.

    The run's own capabilities (`run_layer`, part of `capability`) are asked first, as every other run
    argument overrides the agent's; then `capability`, where the first to return one wins.
    """
    selected = run_layer.get_workspace(ctx, ref=ref) if run_layer is not None else None
    if selected is None:
        selected = capability.get_workspace(ctx, ref=ref)
    if ref is not None and selected is not None and selected.ref != ref:
        # A resolver must not replace an expired or unauthorized environment with a fresh one; a backend
        # without a ref would create one on first use.
        raise UserError(
            "A workspace capability's `get_workspace` returned a different workspace than requested: "
            f'asked for {ref!r}, got {selected.ref!r}'
        )
    return selected if selected is None or isinstance(selected, Workspace) else Workspace(selected)


@dataclass(frozen=True)
class _CapabilityOccurrence(Generic[AgentDepsT]):
    capability: AbstractCapability[AgentDepsT]
    occurrence_index: int
    layer_index: int
    position: int


def _occurrences_by_id(
    visited: Sequence[tuple[AbstractCapability[AgentDepsT], int, int]],
) -> tuple[dict[int, int], dict[str, list[_CapabilityOccurrence[AgentDepsT]]]]:
    """Number each visit of a capability with an `id`, and group them by that `id` in position order."""
    occurrence_counts: dict[int, int] = {}
    by_id: dict[str, list[_CapabilityOccurrence[AgentDepsT]]] = {}
    for leaf, layer_index, position in visited:
        if leaf.id is not None:
            occurrence_index = occurrence_counts.get(id(leaf), 0)
            occurrence_counts[id(leaf)] = occurrence_index + 1
            by_id.setdefault(leaf.id, []).append(_CapabilityOccurrence(leaf, occurrence_index, layer_index, position))
    return occurrence_counts, by_id


def _outside_discarded_subtrees(
    visited: Sequence[tuple[AbstractCapability[AgentDepsT], int, int]],
) -> Sequence[tuple[AbstractCapability[AgentDepsT], int, int]]:
    """Drop the visits beneath a deferred capability that combining will remove or replace.

    A removed or replaced deferred capability takes everything registered beneath it along, and
    `visit_and_replace` never visits those, so they get no say in a duplicate and no decision of
    their own: one handed to them would be consumed by the next occurrence of the same object.
    `apply` visits a node before its subtree, so the subtree is the run of visits after it.
    Deferred capabilities can't nest, so one pass settles it. Other capabilities keep their
    subtrees' visits, as before deferred groups.
    """
    visit_index = {position: index for index, (_, _, position) in enumerate(visited)}
    discarded: set[int] = set()
    for duplicates in _occurrences_by_id(visited)[1].values():
        # Every occurrence but the last is removed. The last keeps its place, or `combine`'s result takes it.
        for duplicate in sorted(duplicates, key=lambda occurrence: occurrence.position)[:-1]:
            if duplicate.capability.defer_loading is True:
                start = visit_index[duplicate.position] + 1
                discarded.update(range(start, start + len(leaf_capabilities(duplicate.capability)) - 1))
    return [visit for index, visit in enumerate(visited) if index not in discarded]


def _combine_duplicate_capabilities(  # pyright: ignore[reportUnusedFunction]
    capability: AbstractCapability[AgentDepsT],
    layers: Sequence[Sequence[AbstractCapability[AgentDepsT]]],
) -> AbstractCapability[AgentDepsT]:
    """Resolve capabilities sharing an `id` in a tree down to one each.

    Two capabilities under one `id` mean different things depending on where they came from, so the
    rule is different in each direction:

    * **Within a layer** they are one configuration stated twice, and
      [`combine`][pydantic_ai.capabilities.AbstractCapability.combine] decides what that means.
      `Agent(capabilities=[Coder(), Researcher()])` brings two `WebSearch` capabilities with
      different allow-lists, and the agent should be able to reach both sets of domains.
    * **Across layers** the later layer *overrides* the earlier one outright, and `combine` is not
      consulted at all. `agent.run(capabilities=[WebSearch(allowed_domains=[...])])` states what
      this run may reach; merging it into the agent's list would widen the very restriction it was
      passed to impose. A run-level capability replaces its agent-level namesake, whole.

    `Agent.__init__` also runs this over the capabilities the agent was constructed with -- one
    layer, so within-layer rules -- because it goes on to bind them and read what they contribute
    long before a run exists, and two that will merge into one must not be read as two.

    Keeping both is not an option: `_build_run_capabilities` maps the id to exactly one of them, so
    the other would go on contributing tools and instructions while nothing could name it --
    `resolve_capability_id` wouldn't find it, and it would be missing from
    `RunContext.active_capability_ids`.

    Rewrites the tree in place with
    [`visit_and_replace`][pydantic_ai.capabilities.AbstractCapability.visit_and_replace] rather than
    rebuilding it from the flat leaf list, which would drop the nesting and re-add a container's
    children beside the wrapper that already contributes them.

    Capabilities with `id=None` are left alone: the run tells those apart itself.

    `layers` is the application layers in order, each holding the capabilities supplied to it. The
    composed tree cannot answer either question: `CombinedCapability` sorts its leaves into ordering
    tiers, so a capability supplied later but positioned `'outermost'` moves ahead of one supplied
    earlier, and reading "last" off the tree would turn a run-level override into the agent-level
    capability winning.
    """
    # `CombinedCapability` may sort top-level branches, but it retains each branch it doesn't flatten
    # (see `_combination_roots`) as the object supplied by its source layer. Associate provenance
    # with that branch before walking its leaves: a wrapper can move ahead of an earlier layer while
    # the same leaf object appears both inside that wrapper and on its own.
    root_locations = _root_locations(layers)

    visited: list[tuple[AbstractCapability[AgentDepsT], int, int]] = []
    for root in _combination_roots(capability):
        layer_index, leaf_positions = root_locations[id(root)].pop(0)
        for leaf in leaf_capabilities(root):
            visited.append((leaf, layer_index, leaf_positions[id(leaf)].pop(0)))

    occurrence_counts, by_id = _occurrences_by_id(_outside_discarded_subtrees(visited))
    # Stable, so duplicates the application order does not distinguish keep their tree order.
    duplicate_groups = {
        capability_id: sorted(duplicates, key=lambda occurrence: occurrence.position)
        for capability_id, duplicates in by_id.items()
        if len(duplicates) > 1
    }

    # The combined capability takes the last occurrence's place, so what survives keeps the position
    # the run's last word on that id had; the earlier occurrences are removed.
    #
    # Keyed by occurrence rather than by object: the same instance may be registered twice (on the
    # agent and passed again for the run), and a plain `id()` -> replacement map would hand every
    # occurrence of it the same answer, leaving the survivor in the tree as many times as it went in.
    # `visit_and_replace` walks the nodes `apply` yields, in that order, so consuming one decision
    # per visit lines the decisions up with the occurrences they were made for.
    replacements: dict[int, list[AbstractCapability[AgentDepsT] | None]] = {}
    for capability_id, duplicates in duplicate_groups.items():
        combined_duplicate = _resolve_duplicates(capability_id, duplicates)
        for duplicate in duplicates:
            record_resolution(duplicate.capability, combined_duplicate)
        replacements.update(
            {id(duplicate.capability): [None] * occurrence_counts[id(duplicate.capability)] for duplicate in duplicates}
        )
        last_duplicate = duplicates[-1]
        replacements[id(last_duplicate.capability)][last_duplicate.occurrence_index] = combined_duplicate

    if not replacements:
        return capability

    def replace_occurrence(cap: AbstractCapability[AgentDepsT]) -> AbstractCapability[AgentDepsT] | None:
        decisions = replacements.get(id(cap))
        if not decisions:
            return cap
        return decisions.pop(0)

    combined = capability.visit_and_replace(replace_occurrence)
    # Every duplicated id keeps one occurrence, so the tree can never be emptied.
    assert combined is not None, 'combining duplicate capabilities cannot empty the tree'
    return combined


def _root_locations(
    layers: Sequence[Sequence[AbstractCapability[AgentDepsT]]],
) -> dict[int, list[tuple[int, dict[int, list[int]]]]]:
    """Where each branch a layer supplies sits: its layer, and the application position of each of its leaves."""
    root_locations: dict[int, list[tuple[int, dict[int, list[int]]]]] = {}
    position = 0
    for layer_index, layer in enumerate(layers):
        for root in chain.from_iterable(map(_combination_roots, layer)):
            leaf_positions: dict[int, list[int]] = {}
            for leaf in leaf_capabilities(root):
                leaf_positions.setdefault(id(leaf), []).append(position)
                position += 1
            root_locations.setdefault(id(root), []).append((layer_index, leaf_positions))
    return root_locations


def _resolve_duplicates(
    capability_id: str, duplicates: Sequence[_CapabilityOccurrence[AgentDepsT]]
) -> AbstractCapability[AgentDepsT]:
    """The one capability the occurrences sharing `capability_id`, in application order, resolve to."""
    from .wrapper import WrapperCapability

    # Only the last layer to state this id has a say; everything an earlier layer said under it
    # is overridden, not merged in. `combine` then settles what the survivors within that one
    # layer mean -- and with a single survivor there is nothing to settle, so it isn't called.
    _reject_derived_id_collision(capability_id, [duplicate.capability for duplicate in duplicates])
    last_layer = max(duplicate.layer_index for duplicate in duplicates)
    surviving = [duplicate.capability for duplicate in duplicates if duplicate.layer_index == last_layer]
    # Transparent wrappers name the same capability across layers, not the same mergeable class
    # within a layer, so a group confined to one layer is compared as written: there, a wrapper
    # and what it wraps are two capabilities claiming one id. Across layers they are one
    # capability named twice, so the wrappers come off and the comparison is between what they
    # hold. Explicitly renamed wrappers keep their own identity either way.
    spans_layers = last_layer != duplicates[0].layer_index
    identity_types: set[type[AbstractCapability[AgentDepsT]]] = set()
    for duplicate in duplicates:
        identity = duplicate.capability
        while spans_layers and isinstance(identity, WrapperCapability) and identity.id == identity.wrapped.id:
            identity = identity.wrapped
        identity_types.add(type(identity))
    _reject_class_crossing_id(capability_id, identity_types)
    # With a single survivor there is nothing to settle, so `combine` isn't called.
    combined_duplicate = surviving[-1]
    if len(surviving) > 1:
        _reject_class_crossing_id(capability_id, {type(survivor) for survivor in surviving})
        if not _declares_default_id(type(combined_duplicate)):
            raise UserError(_repeated_id_message(capability_id, surviving))
        combined_duplicate = _no_less_deferred(
            _no_more_trusted(combined_duplicate.combine(surviving), surviving), surviving
        )
    return combined_duplicate


def _no_less_deferred(
    combined: AbstractCapability[AgentDepsT], merged: Sequence[AbstractCapability[AgentDepsT]]
) -> AbstractCapability[AgentDepsT]:
    """`combined`, deferred if any of `merged` is: combining never reveals what one of them kept hidden until loaded."""
    if combined.defer_loading is True or not any(capability.defer_loading is True for capability in merged):
        return combined
    return _utils.replace_no_init(combined, defer_loading=True)


def _no_more_trusted(
    combined: AbstractCapability[AgentDepsT], merged: Sequence[AbstractCapability[AgentDepsT]]
) -> AbstractCapability[AgentDepsT]:
    """`combined`, lowered to the least trusted of `merged`: combining never raises authority, whatever `combine` keeps."""
    current = combined._effective_authority  # pyright: ignore[reportPrivateUsage]
    lowest = current
    for capability in merged:
        lowest = _lower_authority(lowest, capability._effective_authority)  # pyright: ignore[reportPrivateUsage]
    return combined if lowest == current else combined.with_authority(lowest)


def _repeated_id_message(capability_id: str, capabilities: Sequence[AbstractCapability[Any]]) -> str:
    """Why an `id` two capabilities share cannot resolve to one.

    Shared by `Agent(...)` validation and the run's own resolution so the two report it the same
    way, whichever notices first.
    """
    if any(capability._derived_id_source() is not None for capability in capabilities):  # pyright: ignore[reportPrivateUsage]
        return (
            f'Capability id {capability_id!r} is used by multiple capabilities that derived it from their '
            'configuration, such as `MCP` capabilities for servers on the same host. Ids identify one '
            'capability within a run, so pass an explicit `id=` to each: a distinct one for different '
            'servers, or the same one where they configure one server, for example with a rotated '
            'credential in the URL.'
        )
    return (
        f'Capability id {capability_id!r} is used by multiple capabilities. '
        'Ids identify one capability within a run, so give each a distinct `id`.'
    )


def _reject_derived_id_collision(capability_id: str, capabilities: Sequence[AbstractCapability[Any]]) -> None:
    """Reject capabilities that derived one `id` from different sources, even across layers.

    A run-level capability overrides an agent-level one under the same `id`, which is right for
    the same server stated twice, but two servers a derivation couldn't tell apart are not one.
    """
    sources = {
        source
        for capability in capabilities
        if (source := capability._derived_id_source()) is not None  # pyright: ignore[reportPrivateUsage]
    }
    if len(sources) > 1:
        raise UserError(_repeated_id_message(capability_id, capabilities))


def _declares_default_id(capability_type: type[AbstractCapability[Any]]) -> bool:
    """Whether the class itself names the `id` its instances carry, rather than the user.

    A default `id` is a class saying "an agent has one of me", which is what makes a repeat
    something to combine rather than a collision. Without one, an `id` exists only because the user
    passed it, and two they passed the same are two capabilities they meant to tell apart.

    Read off the class attribute, so declaring a default means writing one -- `id: str | None =
    'web_search'` in the class body. A capability that only passes `id=` up from inside its own
    `__init__` has not declared anything a reader or this check can see, and is treated as
    anonymous; two of it collide, loudly, and the fix is to hoist the default into the class body.
    """
    return getattr(capability_type, 'id', None) is not None


def _reject_class_crossing_id(capability_id: str, types: Collection[type[AbstractCapability[Any]]]) -> None:
    """Reject an `id` two different capability classes both claim.

    No class can be asked to combine another's instances, so a shared id across classes is never
    resolvable however they were ordered. Shared with `Agent(...)` validation so the two report the
    same thing: construction sees only the capabilities it was handed, and this pass sees the tree
    a run resolves to, but neither one is a case the other should describe differently.
    """
    if len(types) > 1:
        names = ', '.join(sorted(cls.__name__ for cls in types))
        raise UserError(
            f'Capability id {capability_id!r} is used by capabilities of different types ({names}). '
            'Ids identify one capability within a run, so give each a distinct `id`.'
        )
