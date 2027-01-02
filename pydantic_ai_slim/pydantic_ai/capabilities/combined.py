from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable, Awaitable, Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass, field, fields, is_dataclass, replace
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Self, TypeAlias, TypeVar, cast

import anyio
from pydantic import ValidationError
from typing_extensions import TypeIs

from pydantic_ai._deferred_capabilities import context_code_unloaded_capability_ids
from pydantic_ai._enqueue import (
    MessagesSnapshot,
    PendingMessageQueue,
    copy_said,
    hold_added_messages,
    hold_feedback,
    says_the_same,
    snapshot_messages,
)
from pydantic_ai._history_mirroring import HistoryMirroringMessages, keep_mirroring
from pydantic_ai._instructions import (
    AgentInstruction,
    AgentInstructions,
    SourcedInstruction,
    normalize_instructions,
    validate_instruction_id_segment,
)
from pydantic_ai._request_settings import merge_request_settings
from pydantic_ai._utils import (
    aclose_all,
    await_maybe,
    gather,
    note_dropped_errors,
    replace_no_init,
    validate_before_model_request_context,
)
from pydantic_ai.exceptions import ModelRetry, RetryModelRequest, SkipModelRequest, UserError
from pydantic_ai.messages import (
    AgentStreamEvent,
    Authority,
    InstructionPart,
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    ToolReturn,
    _lower_authority,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.network import Network
from pydantic_ai.settings import ModelSettings, merge_model_settings
from pydantic_ai.tools import (
    AgentDepsT,
    AgentNativeTool,
    DeferredToolCallResult,
    DeferredToolRequests,
    DeferredToolResults,
    ObjectJsonSchema,
    RunContext,
    ToolDefinition,
)
from pydantic_ai.toolsets import AbstractToolset, AgentToolset, CombinedToolset
from pydantic_ai.toolsets._capability_owned import CapabilityOwnedToolset, capability_wrapper_toolset
from pydantic_ai.toolsets._deferred_wrapper import DeferredWrapperToolset, WrappedToolsMarker
from pydantic_ai.toolsets._definition_authority import lower_definitions
from pydantic_ai.toolsets._dynamic import DynamicToolset
from pydantic_ai.workspaces import Workspace, WorkspaceBackend, WorkspaceRef

from ._deactivation import raise_deactivation_errors, suspends_run
from ._on_event import collect_on_event_methods, marked_listens_to
from ._ordering import collect_leaves, is_innermost, sort_capabilities
from .abstract import (
    AbstractCapability,
    AgentModel,
    RawOutput,
    WrapOutputProcessHandler,
    WrapOutputValidateHandler,
    _combination_roots,  # pyright: ignore[reportPrivateUsage]
    _compact_history_held,  # pyright: ignore[reportPrivateUsage]
    _held_inside,  # pyright: ignore[reportPrivateUsage]
    _held_to_ceiling,  # pyright: ignore[reportPrivateUsage]
    _HeldHook,  # pyright: ignore[reportPrivateUsage]
    _LoweredInstructionSource,  # pyright: ignore[reportPrivateUsage]
    _OutputHook,  # pyright: ignore[reportPrivateUsage]
    _process_history_held,  # pyright: ignore[reportPrivateUsage]
    _RunHook,  # pyright: ignore[reportPrivateUsage]
    _RunIdInputsFactory,  # pyright: ignore[reportPrivateUsage]
    _serves_compaction_for,  # pyright: ignore[reportPrivateUsage]
    _state_context,  # pyright: ignore[reportPrivateUsage]
    _StateSource,  # pyright: ignore[reportPrivateUsage]
    _ToolHook,  # pyright: ignore[reportPrivateUsage]
    leaf_capabilities,
    merged_state,
)
from .wrapper import WrapperCapability

if TYPE_CHECKING:
    from pydantic_ai import _agent_graph
    from pydantic_ai.agent.abstract import AbstractAgent
    from pydantic_ai.capabilities.compaction import CompactionRequest, CompactionResult
    from pydantic_ai.models import (
        InstructionVisibility,
        KnownModelName,
        Model,
        ModelRequestContext,
        ModelRequestParameters,
        ModelResolutionContext,
    )
    from pydantic_ai.native_tools import AbstractNativeTool
    from pydantic_ai.output import OutputContext, OutputMode, OutputObjectDefinition
    from pydantic_ai.result import FinalResult
    from pydantic_ai.run import AgentRunResult
    from pydantic_graph import End

_OutputT = TypeVar('_OutputT')
_HookResultT = TypeVar('_HookResultT')


@dataclass
class CombinedCapability(AbstractCapability[AgentDepsT]):
    """A capability that combines multiple capabilities.

    A nested `CombinedCapability` is only a grouping: its children are merged into the enclosing
    one. Give it an `id` and `defer_loading=True` to load its children together instead: the model
    loads the group by its `id`, and loading it activates every child at once. Each child still
    keeps its own ordering position among all of the agent's capabilities, as if the group were
    merged.

    When any child returns a fresh instance from
    [`for_agent`][pydantic_ai.capabilities.AbstractCapability.for_agent] or
    [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run], the container is rebound
    via `_rebound`: a shallow copy holding the new children, with subclass state carried over
    verbatim and `__init__`/`__post_init__` not re-run. Compute values derived from `capabilities`
    on access (e.g. via a property) rather than caching them at construction, so they can't go
    stale across a rebind. `_instruction_sources` is the one thing that can't be — flattening
    destroys what it records — so it's carried across by `_rebound` instead, and swapping children
    any other way (`replace()`) silently rebuilds it from the flattened list.
    """

    capabilities: Sequence[AbstractCapability[AgentDepsT]]
    # Combined capabilities are flattened for hook/tool ordering, but public instruction and state
    # overrides belong to the container itself and therefore need a composition view that retains it.
    _instruction_sources: Sequence[AbstractCapability[AgentDepsT]] = field(init=False, repr=False)
    # The hook dispatch order. `capabilities` is the tree (plain groupings merged in, each deferred
    # group kept as one object) that walking and rebuilding use; here a deferred group's children
    # appear one by one as `_GroupMember`s, sorted by ordering constraints with the rest. Without a
    # deferred group both lists hold the same sorted capabilities, as before groups existed. With one,
    # `capabilities` keeps the given order: no order of whole branches matches the interleaved
    # dispatch order, and rebuilding from a re-sorted one would change how ties sort.
    _dispatch: Sequence[AbstractCapability[AgentDepsT]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.id is not None:
            validate_instruction_id_segment(self.id, kind='Capability id')
        # The children as configured, before flattening merged nested containers in. Flattening loses a
        # `CombinedCapability` subclass the user configured as one, like Harness `Coder`, so the agent run span reads
        # this to record it. Set once and carried unchanged by `_rebound`: the span maps each configured child to what
        # binding and `for_run` replaced it with (see `_resolutions`), so nothing is rebuilt on the run path.
        # An attribute rather than a dataclass field: engines that walk a task's inputs, like Prefect, descend into
        # dataclass fields, and these configured instances never ran the hooks that set their per-run state.
        self._configured: Sequence[AbstractCapability[AgentDepsT]] = list(self.capabilities)
        instruction_sources: list[AbstractCapability[AgentDepsT]] = []
        for capability in self.capabilities:
            if (
                isinstance(capability, CombinedCapability)
                and not is_deferred_group(capability)
                and type(capability).get_instructions is CombinedCapability.get_instructions
                and type(capability).get_state is CombinedCapability.get_state
            ):
                # Its own view, not its `capabilities`: those have already been flattened, so any
                # container *it* retained would be splatted back out and its override lost. Every
                # re-composition goes through here (`Agent.iter` re-combines the resolved layers
                # whenever instrumentation or a run capability is present, and `replace()` re-runs
                # `__post_init__`), so taking the flattened list would drop the override mid-run.
                instruction_sources.extend(capability._instruction_sources)
            else:
                instruction_sources.append(capability)
        self._instruction_sources = instruction_sources
        self.__normalize_capabilities()

    def _rebound(
        self,
        new_capabilities: Sequence[AbstractCapability[AgentDepsT]],
        replacements: Mapping[int, Sequence[AbstractCapability[AgentDepsT] | None]] | None = None,
    ) -> Self:
        """A shallow copy holding `new_capabilities`, with the composition view carried across.

        The only supported way to swap a container's children. `replace()` would re-run
        `__post_init__`, which rebuilds `_instruction_sources` from the already-flattened
        `capabilities` — and flattening is what drops a nested container that overrides
        `get_instructions`, so rebuilding is exactly what loses it.

        `replacements` maps each old child by `id()` to what replaced it, or to `None` when it was
        removed. One decision per *occurrence*, in the order the children were visited: the same
        object may sit in `capabilities` more than once, and a merge that keeps the first and drops
        the rest has a different answer for each. Keying by `id()` alone would collapse those into
        one, so every occurrence would take the surviving decision and contribute its instructions
        again. It defaults to pairing the old children with the new ones positionally, which only
        holds when every child was replaced one-for-one;
        [`visit_and_replace`][pydantic_ai.capabilities.AbstractCapability.visit_and_replace] can
        drop children, so it passes the mapping explicitly.
        """
        new_self = replace_no_init(self, capabilities=list(new_capabilities))
        # Keep ordinary sources aligned with their bound replacements while retained combined
        # overrides continue to represent the container that owns the public method.
        if replacements is None:
            positional: dict[int, list[AbstractCapability[AgentDepsT] | None]] = {}
            for old, new in zip(self.capabilities, new_capabilities):
                positional.setdefault(id(old), []).append(new)
            replacements = positional
        # Consumed as a queue so repeats of one object take their decisions in turn. The i-th
        # occurrence here is the i-th occurrence there: `_instruction_sources` and `capabilities`
        # are built from the same list, and `sort_capabilities` is stable, so neither reorders one
        # occurrence of an object past another.
        pending = {key: list(decisions) for key, decisions in replacements.items()}
        new_self._instruction_sources = [
            rebound
            for source in new_self._instruction_sources
            if (rebound := self.__rebind_source(source, replacements, pending)) is not None
        ]
        new_self.__normalize_capabilities()
        return new_self

    # Name-mangled for the same reason as `__normalize_capabilities`: it is part of the rebind invariant.
    def __rebind_source(
        self,
        source: AbstractCapability[AgentDepsT],
        replacements: Mapping[int, Sequence[AbstractCapability[AgentDepsT] | None]],
        pending: dict[int, list[AbstractCapability[AgentDepsT] | None]],
    ) -> AbstractCapability[AgentDepsT] | None:
        """What an instruction source of a rebound container becomes, taking its decisions from `pending`."""
        if id(source) in replacements:
            return _take_decision(source, pending)
        # Anything else is a retained container: `_instruction_sources` holds either direct
        # children, replaced above, or the containers flattening splatted out. Those are not in
        # `capabilities` and so not in `replacements`, and left alone one would keep answering
        # from the children it had before the bind, with its leaves absent from the ordering
        # positions sorting its part last. Its children *are* in `replacements`, having been
        # flattened into the very list that was just rebound, so rebuild it from those.
        assert isinstance(source, CombinedCapability)
        rebound_children = [
            child if id(child) not in replacements else _take_decision(child, pending) for child in source.capabilities
        ]
        surviving = [child for child in rebound_children if child is not None]
        # A retained container that lost every child contributes no instructions any more, so
        # it drops out of the composition view rather than lingering as an empty source.
        return source._rebound(surviving, replacements) if surviving else None

    # Name-mangled deliberately: this upholds a base-class invariant on rebinds, so a
    # subclass attribute of the same name must not be able to override it.
    def __normalize_capabilities(self) -> None:
        # Splat any nested plain grouping so leaves participate as siblings in the outer
        # ordering pass. Without this, a nested `CombinedCapability` whose leaves span both
        # `outermost` and `innermost` tiers would force `_effective_ordering` to merge them
        # into a single position and raise `Conflicting positions`.
        branches: list[AbstractCapability[AgentDepsT]] = []
        for cap in self.capabilities:
            branches.extend(_combination_roots(cap))
        self.capabilities = branches
        # A deferred group stays one branch, but its children are dispatched and ordered one by one, as
        # if merged: an `outermost` child must still run outside every other capability of the agent.
        self._dispatch = [
            member
            for branch in branches
            for member in (
                [_GroupMember(child, group=branch) for child in branch.capabilities]
                if is_deferred_group(branch)
                else [branch]
            )
        ]
        if any(leaf.get_ordering() is not None for leaf in collect_leaves(self)):
            self._dispatch = sort_capabilities(list(self._dispatch))
            if not any(map(is_deferred_group, branches)):
                # Without a deferred group the two lists are one, so registration, binding and `for_run`
                # follow the settled order, as before groups existed.
                self.capabilities = list(self._dispatch)

    def apply(self, visitor: Callable[[AbstractCapability[AgentDepsT]], None]) -> None:
        # Like a wrapper, a deferred group is registered itself, ahead of its children.
        if self.defer_loading is True:
            visitor(self)
        for cap in self.capabilities:
            cap.apply(visitor)

    def visit_and_replace(
        self, visitor: Callable[[AbstractCapability[AgentDepsT]], AbstractCapability[AgentDepsT] | None]
    ) -> AbstractCapability[AgentDepsT] | None:
        """Visit each child and rebuild the container from the survivors.

        A child the visitor removed is reported to `_rebound` so the composition view drops it
        too; see
        [`AbstractCapability.visit_and_replace`][pydantic_ai.capabilities.AbstractCapability.visit_and_replace]
        for the tree-walking contract.
        """
        if self.defer_loading is True and (replacement := visitor(self)) is not self:
            # Replacing or removing it takes its children with it, as for a wrapper.
            return replacement
        new_caps: list[AbstractCapability[AgentDepsT]] = []
        # `_rebound` needs to know which children were removed, not just which survived, so the
        # composition view can drop them too; a positional pairing can't express a removal.
        replacements: dict[int, list[AbstractCapability[AgentDepsT] | None]] = {}
        unchanged = True
        for cap in self.capabilities:
            new_cap = cap.visit_and_replace(visitor)
            replacements.setdefault(id(cap), []).append(new_cap)
            if new_cap is not cap:
                unchanged = False
            if new_cap is not None:
                new_caps.append(new_cap)
        if unchanged:
            return self
        if not new_caps:
            # A container that lost every child contributes nothing, and reporting it as removed is
            # what lets an enclosing wrapper or container drop it in turn.
            return None
        return self._rebound(new_caps, replacements)

    @property
    def _has_wrap_node_run(self) -> bool:
        return any(c._has_wrap_node_run for c in self._dispatch)

    @property
    def _has_on_node_run_error(self) -> bool:
        return any(c._has_on_node_run_error for c in self._dispatch)

    @property
    def _has_wrap_model_request(self) -> bool:
        return any(c._has_wrap_model_request for c in self._dispatch)

    @property
    def _has_on_model_request_error(self) -> bool:
        return any(c._has_on_model_request_error for c in self._dispatch)

    @property
    def _has_prepare_model_request(self) -> bool:
        return any(c._has_prepare_model_request for c in self._dispatch)

    @property
    def _has_process_history(self) -> bool:
        # A subclass's own override counts, as `WrapperCapability`'s does, so it runs even when no child processes.
        return type(self).process_history is not CombinedCapability.process_history or any(
            c._has_process_history for c in self._dispatch
        )

    @property
    def _has_after_model_request(self) -> bool:
        return any(c._has_after_model_request for c in self._dispatch)

    @property
    def _screens_request_input(self) -> bool:
        return any(c._screens_request_input for c in self._dispatch)

    def _handles_model_request_error(self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext) -> bool:
        return any(
            capability._has_on_model_request_error
            and (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None
            and capability._handles_model_request_error(cap_ctx, request_context)
            for capability in self._dispatch
        )

    @property
    def _has_compact_history(self) -> bool:
        return any(c._has_compact_history for c in self._dispatch)

    def _handles_compact_history(self, ctx: RunContext[AgentDepsT]) -> bool:
        return any(
            capability._has_compact_history
            and (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None
            and capability._handles_compact_history(cap_ctx)
            for capability in self._dispatch
        )

    def _handles_compaction_for(self, ctx: RunContext[AgentDepsT], scope: Sequence[AbstractCapability[Any]]) -> bool:
        return any(
            capability._has_compact_history
            and (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None
            and capability._handles_compaction_for(cap_ctx, scope)
            for capability in self._dispatch
        )

    def _handles_deferred_tool_calls(self, ctx: RunContext[AgentDepsT]) -> bool:
        return any(
            (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None
            and capability._handles_deferred_tool_calls(cap_ctx)
            for capability in self._dispatch
        )

    async def _hands_streamed_deferred_calls_to_handlers(self, ctx: RunContext[AgentDepsT]) -> bool:
        for capability in self._dispatch:
            if not await capability._hands_streamed_deferred_calls_to_handlers(ctx):
                return False
        return True

    async def _refuses_calls_to_withdrawn_tools(self, ctx: RunContext[AgentDepsT]) -> bool:
        for capability in self._dispatch:
            if not await capability._refuses_calls_to_withdrawn_tools(ctx):
                return False
        return True

    async def _refuses_output_while_pending(self, ctx: RunContext[AgentDepsT]) -> bool:
        for capability in self._dispatch:
            if not await capability._refuses_output_while_pending(ctx):
                return False
        return True

    @property
    def _can_supply_model(self) -> bool:
        return any(c.defer_loading is not True and c._can_supply_model for c in self._dispatch)

    @property
    def _can_wrap_model(self) -> bool:
        return type(self).get_wrapper_model is not CombinedCapability.get_wrapper_model or any(
            c.defer_loading is not True and c._can_wrap_model for c in self._dispatch
        )

    @property
    def _can_wrap_toolset(self) -> bool:
        return type(self).get_wrapper_toolset is not CombinedCapability.get_wrapper_toolset or any(
            c.defer_loading is not True and c._can_wrap_toolset for c in self._dispatch
        )

    @property
    def _wrapper_toolset_only_relocates_tools(self) -> bool:
        # The group's wrapper chains its children's, so it only relocates tools if every child's wrapper does.
        return type(self).get_wrapper_toolset is CombinedCapability.get_wrapper_toolset and all(
            c._wrapper_toolset_only_relocates_tools for c in self._dispatch if c._can_wrap_toolset
        )

    @property
    def has_wrap_run_event_stream(self) -> bool:
        return any(c.has_wrap_run_event_stream for c in self._dispatch)

    @property
    def has_on_event(self) -> bool:
        return (
            type(self).on_event is not CombinedCapability.on_event
            or bool(collect_on_event_methods(type(self)))
            or any(c.has_on_event for c in self._dispatch)
        )

    def listens_to(self, event: AgentStreamEvent) -> bool:
        return (
            type(self).on_event is not CombinedCapability.on_event
            or marked_listens_to(type(self), event)
            or any(c.listens_to(event) for c in self._dispatch)
        )

    def with_authority(self, authority: Authority) -> Self:
        """Return a copy whose children, and so what each of them enqueues, carry no more than `authority`.

        Composition merges a container's children into the enclosing one and dispatches each on its own, so the ceiling
        is set on every child as well as on the container.
        """
        lowered = super().with_authority(authority)
        children = [child.with_authority(authority) for child in self.capabilities]
        result = lowered._rebound(children)
        result._configured = _configured_view(self._configured, dict(zip(map(id, self.capabilities), children)))
        return result

    def for_agent(self, agent: AbstractAgent[AgentDepsT, Any]) -> CombinedCapability[AgentDepsT]:
        new_caps = [capability._keep_authority(capability.for_agent(agent)) for capability in self.capabilities]
        if all(new is old for new, old in zip(new_caps, self.capabilities)):
            return self
        return self._rebound(new_caps)

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        return await self._resolve_children(ctx)

    async def _resolve_children(
        self, ctx: RunContext[AgentDepsT], retained: set[int] | None = None
    ) -> AbstractCapability[AgentDepsT]:
        new_caps = await gather(*(c._for_run_keeping_authority(ctx) for c in self.capabilities))
        # Track retained override children before rebinding flattens and sorts their replacements.
        if retained is not None:
            retained.update(
                id(leaf)
                for old, new in zip(self.capabilities, new_caps)
                if id(old) in retained
                for leaf in leaf_capabilities(new)
            )
        if all(new is old for new, old in zip(new_caps, self.capabilities)):
            return self
        return self._rebound(new_caps)

    def _validate_runtime_capabilities(
        self, ctx: RunContext[AgentDepsT], capabilities: Sequence[AbstractCapability[AgentDepsT]]
    ) -> None:
        for capability in self._dispatch:
            capability._validate_runtime_capabilities(ctx, capabilities)

    def _validate_override_capabilities(self, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> None:
        for capability in self._dispatch:
            capability._validate_override_capabilities(capabilities)

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        # The children's contributions, not `_collect_instructions`: that asks whether a subclass
        # took this method over, and answering it by calling this method is a loop.
        instructions: list[AgentInstruction[AgentDepsT]] = [
            sourced.instruction for sourced in self._collect_child_instructions()
        ]
        return instructions or None

    def get_state(self, ctx: RunContext[AgentDepsT]) -> Mapping[str, Any] | None | Awaitable[Mapping[str, Any] | None]:
        # The composition view, as `_collect_state` walks, so a nested container that took `get_state` over is asked.
        return merged_state(
            [
                partial(capability.get_state, _state_context(ctx, capability))
                for capability in self._ordered_instruction_sources()
                if capability._states_now(ctx)
            ]
        )

    async def _collect_state(self, ctx: RunContext[AgentDepsT]) -> list[_StateSource[AgentDepsT]]:
        if not self._states_now(ctx):
            return []
        if type(self).get_state is not CombinedCapability.get_state:
            # A subclass that overrides `get_state` decides what this container says, as one that overrides
            # `get_instructions` does. What it says can be its children's state, so it's stated at no more authority
            # than any child has, as a wrapper's is.
            state = await await_maybe(self.get_state(_state_context(ctx, self)))
            return [_StateSource(self, state or {}, self._state_authority)]
        # The composition view, which keeps a nested container that took `get_state` over.
        return [
            source
            for capability in self._ordered_instruction_sources()
            for source in await capability._collect_state(ctx)
        ]

    @property
    def _state_authority(self) -> Authority:
        authority = self._effective_authority
        for capability in self._dispatch:
            authority = _lower_authority(authority, capability._state_authority)
        return authority

    def _ordered_instruction_sources(self) -> list[AbstractCapability[AgentDepsT]]:
        """The composition view, in the order the ordering pass settled the leaves into.

        Instruction parts have always followed `capabilities`, which `__normalize_capabilities`
        flattens *and* sorts, so a capability that asks to be `outermost` contributes its part
        first however late it was registered. `_instruction_sources` is in registration order and
        retains the containers flattening drops, so each source takes the position of its
        earliest-placed leaf. Sorting the sources directly instead would re-run the ordering pass
        over those retained containers and could raise `Conflicting positions` for one whose leaves
        span two tiers -- the very case flattening exists to avoid.

        Computed on access rather than stored, so a rebind can't leave it stale.
        """
        positions = {id(capability): index for index, capability in enumerate(self._dispatch)}

        def position(source: AbstractCapability[AgentDepsT]) -> int:
            # A source with no leaf among `capabilities` (nothing does this today) sorts last
            # rather than first, so an unplaceable part can't displace a placed one.
            return min(
                (positions[id(leaf)] for leaf in collect_leaves(source) if id(leaf) in positions),
                default=len(positions),
            )

        return sorted(self._instruction_sources, key=position)

    def _collect_instructions(self) -> list[SourcedInstruction[AgentDepsT]]:
        relayed = self._collect_child_instructions()
        if type(self).get_instructions is CombinedCapability.get_instructions:
            return relayed
        # `get_instructions` is a public extension point, so a subclass that overrides it decides what
        # this container says. What it hands back is usually its children's own parts, and those stay
        # attributed to whoever authored them; anything else it wrote itself.
        return self._attribute_container_instructions(normalize_instructions(self.get_instructions()), relayed)

    def _collect_child_instructions(self) -> list[SourcedInstruction[AgentDepsT]]:
        """Collect what the children contribute, without asking whether this container overrode them.

        Reached without the override check so a subclass delegating to `super().get_instructions()`
        is answered by its children rather than routed back into its own override.
        """
        instructions: list[SourcedInstruction[AgentDepsT]] = []
        lowered = {id(source.capability) for source in self._lowered_instruction_sources()}
        for capability in self._ordered_instruction_sources():
            # A capability below operator authority states its instructions in history instead.
            if capability.defer_loading is not True and id(capability) not in lowered:
                instructions.extend(capability._collect_instructions())
        return instructions

    def _lowered_instruction_sources(
        self, *, wrappers_relay: bool = True
    ) -> list[_LoweredInstructionSource[AgentDepsT]]:
        # Each source is judged on its own: `with_authority` lowers a container's children too. A container whose
        # subclass took `get_instructions` over decides what it says instead of its lowered children, whose toolsets'
        # instructions are still stated; below operator authority, what it says is a block of its own.
        children = [
            source
            for capability in self._ordered_instruction_sources()
            for source in capability._lowered_instruction_sources(wrappers_relay=wrappers_relay)
        ]
        if type(self).get_instructions is CombinedCapability.get_instructions:
            sources = children
        else:
            sources = [*super()._lowered_instruction_sources(), *self._replace_lowered_instructions(children)]
        if self.defer_loading is True:
            # A deferred group's members stay classified as lowered, so loading the group never promotes their text to
            # the group's authority, but each states its block only once the group is loaded.
            return [replace(source, gate=self) for source in sources]
        return sources

    def get_model_settings(self) -> ModelSettings | Callable[[RunContext[AgentDepsT]], ModelSettings] | None:
        # Collect settings in order, preserving each capability's position in the merge chain.
        # Each entry is either a static dict or a dynamic callable.
        settings_chain: list[ModelSettings | Callable[[RunContext[AgentDepsT]], ModelSettings]] = []
        for capability in self._dispatch:
            cap_settings = capability.get_model_settings()

            if cap_settings is None:
                continue

            settings_chain.append(_settings_entry(capability, cap_settings))

        if not settings_chain:
            return None
        if all(not callable(s) for s in settings_chain):
            # All static — merge eagerly
            merged: ModelSettings | None = None
            for s in settings_chain:
                merged = merge_model_settings(merged, s)  # type: ignore[arg-type]
            return merged

        def resolve(ctx: RunContext[AgentDepsT]) -> ModelSettings:
            merged: ModelSettings | None = None
            # This layering only runs in the classic request pipeline, where `ctx.model_settings`
            # never holds `RealtimeModelSettings` (realtime sessions resolve settings at connect).
            for entry in settings_chain:
                # Mutate ctx.model_settings so each dynamic entry sees the
                # accumulated settings from all prior layers.
                ctx.model_settings = merge_model_settings(cast('ModelSettings | None', ctx.model_settings), merged)
                resolved = entry(ctx) if callable(entry) else entry
                merged = merge_model_settings(merged, resolved)
            # Update ctx.model_settings to include the final entry's contribution
            ctx.model_settings = merge_model_settings(cast('ModelSettings | None', ctx.model_settings), merged)
            return merged if merged is not None else ModelSettings()

        return resolve

    def get_model(self) -> AgentModel[AgentDepsT] | None:
        model: AgentModel[AgentDepsT] | None = None
        default: AgentModel[AgentDepsT] | None = None
        for capability in self._dispatch:
            if capability.defer_loading is not True and (capability_model := capability.get_model()) is not None:
                if capability._model_is_default():
                    default = capability_model
                else:
                    model = capability_model
        return model if model is not None else default

    @property
    def has_resolve_model_id(self) -> bool:
        return any(
            capability.defer_loading is not True and capability.has_resolve_model_id for capability in self._dispatch
        )

    async def resolve_model_id(
        self,
        ctx: ModelResolutionContext[AgentDepsT],
        *,
        model_id: KnownModelName | str,
    ) -> Model | None:
        for capability in self._dispatch:
            if capability.defer_loading is True:
                continue
            if (model := await capability.resolve_model_id(ctx, model_id=model_id)) is not None:
                return model
        return None

    async def resolve_model_settings(
        self,
        ctx: ModelResolutionContext[AgentDepsT],
        *,
        model: Model,
    ) -> ModelSettings | None:
        settings: ModelSettings | None = None
        for capability in self._dispatch:
            if capability.defer_loading is True:
                continue
            settings = merge_request_settings(settings, await capability.resolve_model_settings(ctx, model=model))
        return settings

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        toolsets: list[AbstractToolset[AgentDepsT]] = []
        member_counts: dict[int, int] = {}
        for capability in self._dispatch:
            toolset = capability.get_toolset()
            # A deferred group's member contributes on the group's behalf, so loading the group reveals its tools.
            owner = capability.group if isinstance(capability, _GroupMember) else capability
            if toolset is None:
                continue
            member_index = member_counts.get(id(owner), 0)
            member_counts[id(owner)] = member_index + 1
            if not isinstance(toolset, AbstractToolset):
                toolset = DynamicToolset[AgentDepsT](toolset_func=toolset)
            # The capability's tool definitions carry no more authority than the capability: below `'operator'`, core
            # offers them through a gate tool and states their catalog as data. Read from the member itself, which
            # `with_authority` may have lowered below its group.
            toolsets.append(
                CapabilityOwnedToolset(
                    wrapped=lower_definitions(toolset, capability._effective_authority),  # pyright: ignore[reportUnknownArgumentType]
                    capability=owner,
                    member_index=member_index,
                )
            )
        return CombinedToolset(toolsets) if toolsets else None

    def get_native_tools(self) -> Sequence[AgentNativeTool[AgentDepsT]]:
        native_tools: list[AgentNativeTool[AgentDepsT]] = []
        for capability in self._dispatch:
            cap_native_tools = capability.get_native_tools() or []
            if capability.defer_loading is not True:
                native_tools.extend(cap_native_tools)
                continue

            native_tools.extend(_DeferredNativeTool(capability, native_tool) for native_tool in cap_native_tools)
        return native_tools

    @property
    def _has_get_workspace(self) -> bool:
        return type(self).get_workspace is not CombinedCapability.get_workspace or any(
            capability._has_get_workspace for capability in self._dispatch
        )

    @property
    def _has_configure_network(self) -> bool:
        return type(self)._configure_network is not CombinedCapability._configure_network or any(
            capability._has_configure_network for capability in self._dispatch
        )

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        for capability in self._dispatch:
            if (workspace := capability.get_workspace(ctx, ref=ref)) is not None:
                return workspace
        return None

    def _prepare_workspace(self, ctx: RunContext[AgentDepsT], workspace: Workspace, *, explicit: bool) -> Workspace:
        # Middleware order, like `get_wrapper_toolset`: the last capability wraps first, so its
        # wrapper sits innermost, directly around the selected workspace.
        for capability in reversed(self._dispatch):
            workspace = capability._prepare_workspace(ctx, workspace, explicit=explicit)
        return workspace

    def _configure_network(self, ctx: RunContext[AgentDepsT], network: Network) -> Network:
        for capability in self._dispatch:
            network = capability._configure_network(ctx, network)
        return network

    def get_wrapper_toolset(self, toolset: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        wrapped = toolset
        any_wrapped = False
        for capability in reversed(self._dispatch):
            # A group member is itself to its wrapper, as to its hooks.
            member = capability.wrapped if isinstance(capability, _GroupMember) else capability
            if capability.defer_loading is True and _gates_deferred_wrappers.get():
                # Unlike a wrapper model, a deferred capability's wrapper keeps applying before it loads: one that
                # hides or guards the agent's tools must not stop doing so. The gate keeps the tools it adds hidden
                # until the load, or skips a wrapper that only moves the agent's tools behind its own.
                marker = WrappedToolsMarker(wrapped)
                result = capability_wrapper_toolset(member, marker)
                if result is not None:
                    result = DeferredWrapperToolset(
                        result,
                        capability=capability,
                        key=marker.key,
                        skip_until_loaded=capability._wrapper_toolset_only_relocates_tools,
                    )
            else:
                result = capability_wrapper_toolset(member, wrapped)
            if result is not None:
                wrapped = result
                any_wrapped = True
        return wrapped if any_wrapped else None

    def get_wrapper_model(self, model: Model) -> Model | None:
        wrapped = model
        for capability in reversed(self._dispatch):
            if capability.defer_loading is not True and (result := capability.get_wrapper_model(wrapped)) is not None:
                wrapped = result
        return wrapped if wrapped is not model else None

    # --- Tool preparation hooks ---

    async def prepare_tools(
        self,
        ctx: RunContext[AgentDepsT],
        tool_defs: list[ToolDefinition],
    ) -> list[ToolDefinition]:
        # A group that wasn't loaded forwards its inactive context here: its members stay inactive too.
        enclosing_inactive = ctx.capability_active is False
        for capability in self._dispatch:
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                if enclosing_inactive:
                    cap_ctx = _replace_capability_context(ctx, capability=capability, capability_active=False)
                tool_defs = await _prepare_tools_held(capability, cap_ctx, tool_defs)
            elif not _unloaded_from_code(capability, ctx):
                tool_defs = await _prepare_unloaded_capability_tools(capability, ctx, tool_defs)
        return tool_defs

    async def prepare_output_tools(
        self,
        ctx: RunContext[AgentDepsT],
        tool_defs: list[ToolDefinition],
    ) -> list[ToolDefinition]:
        for capability in self._dispatch:
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                tool_defs = await _prepare_output_tools_held(capability, cap_ctx, tool_defs)
        return tool_defs

    def get_default_run_id(self) -> str | None:
        for capability in reversed(self._dispatch):
            if (run_id := capability.get_default_run_id()) is not None:
                return run_id
        return None

    async def _get_default_run_id_for_inputs(self, get_inputs: _RunIdInputsFactory) -> str | None:
        if type(self).get_default_run_id is not CombinedCapability.get_default_run_id:
            return self.get_default_run_id()
        for capability in reversed(self._dispatch):
            if (run_id := await capability._get_default_run_id_for_inputs(get_inputs)) is not None:
                return run_id
        return None

    def get_default_conversation_id(self, run_id: str) -> str | None:
        for capability in reversed(self._dispatch):
            if (conversation_id := capability.get_default_conversation_id(run_id)) is not None:
                return conversation_id
        return None

    def get_run_clock(self) -> Callable[[], datetime] | None:
        for capability in reversed(self._dispatch):
            if (clock := capability.get_run_clock()) is not None:
                return clock
        return None

    async def get_run_start_time(self, run_id: str) -> datetime | None:
        for capability in reversed(self._dispatch):
            if (start := await capability.get_run_start_time(run_id)) is not None:
                return start
        return None

    # --- Run lifecycle hooks ---

    async def before_run(
        self,
        ctx: RunContext[AgentDepsT],
    ) -> None:
        for capability in self._dispatch:
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                with _run_hook_held('before_run', capability, cap_ctx):
                    await capability.before_run(cap_ctx)

    # --- Activation lifecycle hooks ---

    async def on_activate(self, ctx: RunContext[AgentDepsT]) -> None:
        """Activate each active child that isn't yet, in dispatch order, recording it in the run's activation record.

        If a child's `on_activate` raises, the children this call activated before it are deactivated again, so
        a failed activation leaves nothing of it behind.
        """
        await self._activate(ctx)

    async def _activate(self, ctx: RunContext[AgentDepsT]) -> list[AbstractCapability[AgentDepsT]]:
        """Do what `on_activate` does, returning the children this call activated, in order."""
        activated = ctx._activated_capabilities  # pyright: ignore[reportPrivateUsage]
        newly_activated: list[AbstractCapability[AgentDepsT]] = []
        try:
            for capability in self._dispatch:
                if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is None:
                    continue
                if id(capability) in activated:
                    # Already active, but a combination it passes `on_activate` straight on to, like a per-step
                    # `DynamicCapability`'s, can hold a deferred capability loaded since: activate that one now.
                    if (inner := _activation_combination(capability)) is not None:
                        newly_activated.extend(await inner._activate(cap_ctx))
                    continue
                try:
                    await capability.on_activate(cap_ctx)
                except BaseException:
                    # `on_deactivate` won't run for it, so what it set up for this activation goes now.
                    _drop_activation_state(capability, ctx)
                    raise
                activated[id(capability)] = capability
                newly_activated.append(capability)
        except BaseException as error:
            rollback_errors = await _roll_back_failed_activation(newly_activated, ctx, error)
            if rollback_errors and isinstance(error, Exception):
                raise ExceptionGroup(
                    '`on_activate` failed, and so did rolling back what it had activated', [error, *rollback_errors]
                ) from None
            # A cancellation, or another error that isn't an `Exception`, stays what's raised, with the rollback's
            # failures in its notes.
            note_dropped_errors(error, 'Rolling back the activation', rollback_errors)
            raise
        return newly_activated

    async def on_deactivate(self, ctx: RunContext[AgentDepsT]) -> None:
        """Deactivate every child the run activated, in reverse order of activation, then raise what failed.

        A failing `on_deactivate` doesn't stop the others: its exception is raised once all of them ran, with
        several raised together as an `ExceptionGroup`.
        """
        activated = ctx._activated_capabilities  # pyright: ignore[reportPrivateUsage]
        mine = {id(capability) for capability in self._dispatch}
        errors = await _deactivate_in_order(
            [capability for key, capability in reversed(activated.items()) if key in mine], ctx
        )
        raise_deactivation_errors(errors)

    def _prepare_run_context(self, ctx: RunContext[AgentDepsT]) -> None:
        for capability in self._dispatch:
            capability._prepare_run_context(ctx)

    def _prepare_event_dispatch(self, ctx: RunContext[AgentDepsT], event: AgentStreamEvent) -> None:
        for capability in self._dispatch:
            capability._prepare_event_dispatch(ctx, event)

    async def after_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        result: AgentRunResult[Any],
    ) -> AgentRunResult[Any]:
        for capability in reversed(self._dispatch):
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                with _run_hook_held('after_run', capability, cap_ctx):
                    result = await capability.after_run(cap_ctx, result=result)
        return result

    async def wrap_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        handler: Callable[[], Awaitable[AgentRunResult[Any]]],
    ) -> AgentRunResult[Any]:
        chain = handler
        for capability in reversed(self._dispatch):
            if _ctx_for_active_cap(capability, ctx) is not None:
                chain = _make_run_wrap(capability, ctx, chain)
        return await chain()

    async def on_run_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        error: BaseException,
    ) -> AgentRunResult[Any]:
        # The agent re-raises the run's own cancellation after these hooks, whatever they return, so a refusal can't
        # replace it. A recovery from any other error stands, so a refusal a cancelled hook left pending is raised.
        ending = isinstance(error, asyncio.CancelledError)
        refused: UserError | None = None
        for capability in reversed(self._dispatch):
            cap_ctx = _ctx_for_active_cap(capability, ctx)
            if cap_ctx is None:
                continue
            # `ctx.messages` is the history the run started from. Until the run's first node replaces it, the run keeps
            # it, and what the hook appends there stays, whether it recovers or raises. Once replaced, nothing
            # appended there is stored, so nothing is held, as after `wrap_run`'s handler returns.
            kept = cap_ctx.messages is _kept_run_history.get()
            history = _RunHistory.held_by(cap_ctx, _held_to_ceiling(cap_ctx, 'on_run_error')) if kept else None
            try:
                recovered = await capability.on_run_error(cap_ctx, error=error)
            except BaseException as new_error:
                refused = _hold_added_on_run_error(history, new_error) or refused
                error = new_error
                continue
            if (refused := _hold_added_on_run_error(history, error) or refused) is not None and not ending:
                raise refused
            return recovered
        if refused is not None and isinstance(error, Exception):
            raise refused
        raise error

    # --- Node run lifecycle hooks ---

    async def before_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: _agent_graph.AgentNode[AgentDepsT, Any],
    ) -> _agent_graph.AgentNode[AgentDepsT, Any]:
        for capability in self._dispatch:
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                with _run_hook_held('before_node_run', capability, cap_ctx):
                    node = await capability.before_node_run(cap_ctx, node=node)
        return node

    async def after_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: _agent_graph.AgentNode[AgentDepsT, Any],
        result: _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]],
    ) -> _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]:
        for capability in reversed(self._dispatch):
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                with _run_hook_held('after_node_run', capability, cap_ctx):
                    result = await capability.after_node_run(cap_ctx, node=node, result=result)
        return result

    async def wrap_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: _agent_graph.AgentNode[AgentDepsT, Any],
        handler: Callable[
            [_agent_graph.AgentNode[AgentDepsT, Any]],
            Awaitable[_agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]],
        ],
    ) -> _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]:
        chain = handler
        for capability in reversed(self._dispatch):
            if capability._has_wrap_node_run and _ctx_for_active_cap(capability, ctx) is not None:
                chain = _make_node_run_wrap(capability, ctx, chain)
        return await chain(node)

    async def on_node_run_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: _agent_graph.AgentNode[AgentDepsT, Any],
        error: Exception,
    ) -> _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]:
        try:
            for capability in reversed(self._dispatch):
                if not capability._has_on_node_run_error:
                    continue
                cap_ctx = _ctx_for_active_cap(capability, ctx)
                if cap_ctx is None:
                    continue
                held = _held_to_ceiling(cap_ctx, 'on_node_run_error')
                # What it appends to the run's history stays there, whether it recovers or raises.
                history = _RunHistory.held_by(cap_ctx, held)
                try:
                    recovered = await _error_hook_held(
                        capability.on_node_run_error(cap_ctx, node=node, error=error), history
                    )
                except Exception as new_error:
                    _hold_added_to(history)
                    error = new_error
                    continue
                _hold_added_to(history)
                return recovered
            raise error
        finally:
            # The raised error's traceback holds this frame; retaining error would keep ctx.deps in a cycle.
            del error

    # --- Event hooks ---

    async def on_event(self, ctx: RunContext[AgentDepsT], *, event: AgentStreamEvent) -> None:
        for capability in self._dispatch:
            # Ask against the event a capability would actually see: an earlier capability's
            # (deprecated) replacement is what `Hooks.on_event` picks up and filters on, so testing
            # the original here would skip a listener registered for the replacement's type.
            current = ctx._event_stream_replacements.get(id(event), event)  # pyright: ignore[reportPrivateUsage]
            if capability.listens_to(current) and (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                await capability.on_event(cap_ctx, event=event)
        # A `CombinedCapability` subclass can carry marked listeners of its own; dispatch them
        # after the children's, matching the combination order used by the other hooks.
        await super().on_event(ctx, event=event)

    async def wrap_run_event_stream(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        stream: AsyncIterable[AgentStreamEvent],
    ) -> AsyncIterable[AgentStreamEvent]:
        wrapped_streams = [stream]
        for capability in reversed(self._dispatch):
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                stream = capability.wrap_run_event_stream(cap_ctx, stream=stream)
                wrapped_streams.append(stream)
        try:
            async for event in stream:
                yield event
        finally:
            await aclose_all(reversed(wrapped_streams))

    # --- Model request lifecycle hooks ---

    async def process_history(self, ctx: RunContext[AgentDepsT], messages: list[ModelMessage]) -> list[ModelMessage]:
        for capability in self._dispatch:
            if capability._has_process_history and (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                messages = await _process_history_held(capability, cap_ctx, messages)
        return messages

    async def _process_history_step(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if type(self).process_history is not CombinedCapability.process_history:
            # A combination that processes the history itself runs its own `process_history`.
            return await super()._process_history_step(ctx, request_context)
        for capability in self._dispatch:
            if capability._has_process_history and (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                request_context = await capability._process_history_step(cap_ctx, request_context)
        return request_context

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        for capability in self._dispatch:
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                messages = request_context.messages
                request_context = await _request_hook_held('before_model_request', capability, cap_ctx, request_context)
                keep_mirroring(messages, request_context)
        return request_context

    async def prepare_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        for capability in self._dispatch:
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                request_context = await _request_hook_held(
                    'prepare_model_request', capability, cap_ctx, request_context
                )
        return request_context

    async def after_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        for capability in reversed(self._dispatch):
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                response = await _after_model_request_held(capability, cap_ctx, request_context, response)
        return response

    async def wrap_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        handler: Callable[[ModelRequestContext], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        chain = handler
        for capability in reversed(self._dispatch):
            if capability._has_wrap_model_request and _ctx_for_active_cap(capability, ctx) is not None:
                chain = _make_model_request_wrap(capability, ctx, chain)
        return await chain(request_context)

    async def on_model_request_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        error: Exception,
    ) -> ModelResponse:
        try:
            for capability in reversed(self._dispatch):
                if not capability._has_on_model_request_error:
                    continue
                cap_ctx = _ctx_for_active_cap(capability, ctx)
                if cap_ctx is None or not capability._handles_model_request_error(cap_ctx, request_context):
                    continue
                held = _held_to_ceiling(cap_ctx, 'on_model_request_error')
                said = _what_it_says(error, copy=True) if held is not None else None
                # What it appends to the run's history stays there when it raises: a retry starts from it, and a run
                # driven by `iter` keeps it. What it changes in the request's messages is sent again with a retry.
                history = _AttemptEdits.held_by(cap_ctx, held, request_context)
                try:
                    recovered = await _error_hook_held(
                        capability.on_model_request_error(cap_ctx, request_context=request_context, error=error),
                        history,
                    )
                except RetryModelRequest:
                    # Control flow, not a replacement error: a capability asking for another attempt has
                    # answered for the whole chain. Handing it to the next capability as `error` would let
                    # an outer one recover from — or re-wrap — the request for another attempt.
                    _hold_added_to(history)
                    raise
                except Exception as new_error:
                    _hold_added_to(history)
                    _hold_raised_from_error_hook(held, new_error, handed=error, said=said)
                    error = new_error
                    continue
                _hold_added_to(history)
                if held is not None:
                    raise _writes_model_turn(held, 'return a response from `on_model_request_error`')
                return recovered
            raise error
        finally:
            # The raised error's traceback holds this frame; retaining error would keep ctx.deps in a cycle.
            del error

    async def compact_history(self, ctx: RunContext[AgentDepsT], request: CompactionRequest) -> CompactionResult | None:
        # In dispatch order: the first capability that compacts wins, and the ones after it are its fallbacks.
        for capability in self._dispatch:
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None and (
                result := await _compact_history_held(capability.compact_history, cap_ctx, request)
            ) is not None:
                return result
        return None

    async def _compact_history_for(
        self, ctx: RunContext[AgentDepsT], request: CompactionRequest
    ) -> CompactionResult | None:
        """`compact_history`, for a request that may be scoped to [`capabilities`][pydantic_ai.capabilities.CompactionRequest.capabilities].

        Core calls it on the agent's root capability. A child that is, wraps or is part of one of those capabilities
        compacts whole, and the others only on a fallback, after them.
        """
        if (scope := request.capabilities) is None:
            return await self.compact_history(ctx, request)
        # The scoped capabilities first, in dispatch order, then, on a fallback, the others, in dispatch order too.
        others: list[tuple[AbstractCapability[AgentDepsT], RunContext[AgentDepsT]]] = []
        for capability in self._dispatch:
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is None:
                continue
            if not _serves_compaction_for(capability, scope):
                others.append((capability, cap_ctx))
            elif (result := await _compact_history_held(capability._compact_history_for, cap_ctx, request)) is not None:
                return result
        if request.fallback:
            for capability, cap_ctx in others:
                if (result := await _compact_history_held(capability.compact_history, cap_ctx, request)) is not None:
                    return result
        return None

    # --- Tool validate lifecycle hooks ---

    async def before_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: str | dict[str, Any],
    ) -> str | dict[str, Any]:
        for capability in self._dispatch:
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                args = await capability.before_tool_validate(cap_ctx, call=call, tool_def=tool_def, args=args)
        return args

    async def after_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        for capability in reversed(self._dispatch):
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                args = await capability.after_tool_validate(cap_ctx, call=call, tool_def=tool_def, args=args)
        return args

    async def wrap_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: str | dict[str, Any],
        handler: Callable[[str | dict[str, Any]], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        chain = handler
        for capability in reversed(self._dispatch):
            if _ctx_for_active_cap(capability, ctx) is not None:
                chain = _make_tool_validate_wrap(capability, ctx, call, tool_def, chain)
        return await chain(args)

    async def on_tool_validate_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: str | dict[str, Any],
        error: ValidationError | ModelRetry,
    ) -> dict[str, Any]:
        for capability in reversed(self._dispatch):
            cap_ctx = _ctx_for_active_cap(capability, ctx)
            if cap_ctx is None:
                continue
            try:
                return await capability.on_tool_validate_error(
                    cap_ctx, call=call, tool_def=tool_def, args=args, error=error
                )
            except (ValidationError, ModelRetry) as new_error:
                error = new_error
            except Exception:
                raise
        raise error

    # --- Tool execute lifecycle hooks ---

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        for capability in self._dispatch:
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                args = await capability.before_tool_execute(cap_ctx, call=call, tool_def=tool_def, args=args)
        return args

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        result: Any,
    ) -> Any:
        for capability in reversed(self._dispatch):
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                capability_id = _tool_hook_held(capability, cap_ctx, 'after_tool_execute')
                handed = None if capability_id is None else _tool_return_content(result)
                result = await capability.after_tool_execute(
                    cap_ctx, call=call, tool_def=tool_def, args=args, result=result
                )
                if capability_id is not None:
                    result = _hook_content_held(result, handed, capability_id)
        return result

    async def wrap_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        handler: Callable[[dict[str, Any]], Awaitable[Any]],
    ) -> Any:
        chain = handler
        for capability in reversed(self._dispatch):
            if _ctx_for_active_cap(capability, ctx) is not None:
                chain = _make_tool_execute_wrap(capability, ctx, call, tool_def, chain)
        return await chain(args)

    async def on_tool_execute_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        error: Exception,
    ) -> Any:
        try:
            for capability in reversed(self._dispatch):
                cap_ctx = _ctx_for_active_cap(capability, ctx)
                if cap_ctx is None:
                    continue
                try:
                    recovered = await capability.on_tool_execute_error(
                        cap_ctx, call=call, tool_def=tool_def, args=args, error=error
                    )
                except Exception as new_error:
                    error = new_error
                    continue
                # The tool returned nothing, so all the content of what the hook recovers with is the hook's.
                capability_id = _tool_hook_held(capability, cap_ctx, 'on_tool_execute_error')
                return recovered if capability_id is None else _hook_content_held(recovered, None, capability_id)
            raise error
        finally:
            # The raised error's traceback holds this frame; retaining error would keep ctx.deps in a cycle.
            del error

    # --- Output validate lifecycle hooks ---

    async def before_output_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: RawOutput,
    ) -> RawOutput:
        for capability in self._dispatch:
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                with _output_hook_held('before_output_validate', cap_ctx):
                    output = await capability.before_output_validate(
                        cap_ctx, output_context=output_context, output=output
                    )
        return output

    async def after_output_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
    ) -> Any:
        for capability in reversed(self._dispatch):
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                with _output_hook_held('after_output_validate', cap_ctx):
                    output = await capability.after_output_validate(
                        cap_ctx, output_context=output_context, output=output
                    )
        return output

    async def wrap_output_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: RawOutput,
        handler: WrapOutputValidateHandler,
    ) -> Any:
        chain = handler
        for capability in reversed(self._dispatch):
            if _ctx_for_active_cap(capability, ctx) is not None:
                chain = _make_output_validate_wrap(capability, ctx, output_context, chain)
        return await chain(output)

    async def on_output_validate_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: RawOutput,
        error: ValidationError | ModelRetry,
    ) -> Any:
        for capability in reversed(self._dispatch):
            cap_ctx = _ctx_for_active_cap(capability, ctx)
            if cap_ctx is None:
                continue
            try:
                with _output_hook_held('on_output_validate_error', cap_ctx, handed=error):
                    return await capability.on_output_validate_error(
                        cap_ctx, output_context=output_context, output=output, error=error
                    )
            except (ValidationError, ModelRetry) as new_error:
                error = new_error
            except Exception:  # pragma: no cover
                # Defensive.
                raise
        raise error

    # --- Output process lifecycle hooks ---

    async def before_output_process(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
    ) -> Any:
        for capability in self._dispatch:
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                with _output_hook_held('before_output_process', cap_ctx):
                    output = await capability.before_output_process(
                        cap_ctx, output_context=output_context, output=output
                    )
        return output

    async def after_output_process(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
    ) -> Any:
        for capability in reversed(self._dispatch):
            if (cap_ctx := _ctx_for_active_cap(capability, ctx)) is not None:
                with _output_hook_held('after_output_process', cap_ctx):
                    output = await capability.after_output_process(
                        cap_ctx, output_context=output_context, output=output
                    )
        return output

    async def wrap_output_process(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
        handler: WrapOutputProcessHandler,
    ) -> Any:
        chain = handler
        for capability in reversed(self._dispatch):
            if _ctx_for_active_cap(capability, ctx) is not None:
                chain = _make_output_process_wrap(capability, ctx, output_context, chain)
        return await chain(output)

    async def on_output_process_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
        error: Exception,
    ) -> Any:
        for capability in reversed(self._dispatch):
            cap_ctx = _ctx_for_active_cap(capability, ctx)
            if cap_ctx is None:
                continue
            try:
                with _output_hook_held('on_output_process_error', cap_ctx, handed=error):
                    return await capability.on_output_process_error(
                        cap_ctx, output_context=output_context, output=output, error=error
                    )
            except Exception as new_error:
                error = new_error
        raise error

    async def handle_deferred_tool_calls(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        requests: DeferredToolRequests,
    ) -> DeferredToolResults | None:
        accumulated = DeferredToolResults()
        remaining = requests
        any_handled = False
        for capability in self._dispatch:
            cap_ctx = _ctx_for_active_cap(capability, ctx)
            if cap_ctx is None:
                continue
            result = await capability.handle_deferred_tool_calls(cap_ctx, requests=remaining)
            if result is None or not (result.approvals or result.calls):
                continue
            if (held := _held_to_ceiling(cap_ctx, 'handle_deferred_tool_calls')) is not None and held[1] == 'none':
                # At `'user'`, the content goes out as plain user text whoever wrote it, as it already does.
                result = _handler_content_held(result, held[0])
            any_handled = True
            accumulated.update(result)
            remaining_or_none = remaining.remaining(result)
            if remaining_or_none is None:
                break
            remaining = remaining_or_none
        return accumulated if any_handled else None


def _tool_hook_held(capability: AbstractCapability[Any], cap_ctx: RunContext[Any], hook: _ToolHook) -> str | None:
    """The run id of `capability`, running the tool hook `hook` with `cap_ctx`, when it's at `'none'` and overrides it.

    At `'user'`, the content goes out as plain user text whoever wrote it, as a deferred-call handler's does. A
    capability without code of its own in `hook` hands the result on as it got it, so nothing is held, and the content
    isn't copied to tell: a tool's content that can't be compared, such as an array, stays the tool's.
    """
    if not _overrides_hook(capability, hook):
        return None
    held = _held_to_ceiling(cap_ctx, hook)
    return held[0] if held is not None and held[1] == 'none' else None


_ContentSnapshot: TypeAlias = tuple[str | Sequence[Any], str | list[Any]]
"""A `ToolReturn.content` as a tool hook was handed it, and `_content_snapshot` of it then."""


def _tool_return_content(result: Any) -> _ContentSnapshot | None:
    """The `ToolReturn.content` of `result`, with a copy that tells an edit in place apart, if it has any."""
    if not isinstance(result, ToolReturn):
        return None
    # `isinstance` doesn't narrow the generic's parameter.
    content = cast(ToolReturn[Any], result).content
    if content is None:
        return None
    return content, _content_snapshot(content)


_UNCOPYABLE = object()
"""What `_content_snapshot` records for an item it can't copy, which no item is the same as."""


def _content_snapshot(content: str | Sequence[Any]) -> str | list[Any]:
    """`content` as it is now, to compare with what it is later, whatever kind of sequence holds its items.

    Each item that is a dataclass, such as an `ImageUrl`, a `BinaryContent` or a `StructuredContent`, is copied
    deeply, so an edit in place anywhere in it shows, in a nested `value` or `vendor_metadata` too. `deepcopy` returns
    a `str` or `bytes` as it is, so a binary payload isn't copied: a `BinaryContent`'s `data` is validated to `bytes`
    when it's built, so it's never a `bytearray` or `memoryview` the copy would duplicate, and the memo needs no
    seeding. Every way the comparison can fail counts the content as the hook's, the side that holds it to the
    hook's authority, and none fails the run: an item `deepcopy` can't copy, such as an application object in
    `vendor_metadata`, is recorded as `_UNCOPYABLE`; a copied value without an `__eq__` of its own isn't equal to
    the original; and a comparison that raises, as an array's `==` does once it's made a `bool`, is no match.
    """
    if isinstance(content, str):
        return content
    return [_item_snapshot(item) for item in content]


def _item_snapshot(item: Any) -> Any:
    """A deep copy of `item` if it's a dataclass, else `item`; `_UNCOPYABLE` if it can't be copied."""
    if not is_dataclass(item):
        return item
    try:
        return deepcopy(item)
    except Exception:
        # Whatever the object raises, the snapshot never fails the run: the content just counts as the hook's.
        return _UNCOPYABLE


def _content_unchanged(content: str | Sequence[Any], snapshot: str | list[Any]) -> bool:
    """Whether `content` still has the items `_content_snapshot` recorded, item by item."""
    if isinstance(content, str):
        return content == snapshot
    items = list(content)
    return len(items) == len(snapshot) and all(map(_same_item, items, snapshot))


def _same_item(item: Any, recorded: Any) -> bool:
    """Whether `item` is what `recorded` copied, every dataclass field compared.

    Not `==`: it skips the fields declared with `compare=False`, such as a `FileUrl`'s `_identifier`, which some
    models send in the user turn. An item that couldn't be copied is never the same.
    """
    if recorded is _UNCOPYABLE:
        return False
    if not is_dataclass(recorded):
        return _equal(item, recorded)
    return type(item) is type(recorded) and all(
        _equal(getattr(item, each.name), getattr(recorded, each.name)) for each in fields(recorded)
    )


def _equal(value: Any, recorded: Any) -> bool:
    """Whether `value == recorded` is true; `False` if the comparison raises, so the content counts as the hook's.

    A value whose `==` returns something array-like, such as a NumPy array or a pandas `DataFrame`, raises once
    that's made a `bool`, which must not fail the run.
    """
    try:
        return bool(value == recorded)
    except Exception:
        return False


def _hook_content_held(result: Any, handed: _ContentSnapshot | None, capability_id: str) -> Any:
    """`result`, with the `ToolReturn.content` a tool hook at `'none'` wrote marked as the hook's own.

    That content is the hook's text, not the tool's, so it's held to the hook's ceiling as well as to the tool owner's,
    as a deferred-call handler's is (`_handler_content_held`). The content the tool returned, which `handed` holds as
    the hook got it, keeps the tool owner's ceiling alone when the hook passes it on unchanged.
    """
    if not isinstance(result, ToolReturn):
        return result
    tool_return = cast(ToolReturn[Any], result)
    content = tool_return.content
    if content is None or (handed is not None and content is handed[0] and _content_unchanged(content, handed[1])):
        return tool_return
    # Imported here: `_tool_execution` imports the capabilities package's dependencies.
    from pydantic_ai._tool_execution import NestedCallContent, NestedCallSegment

    segment = NestedCallSegment(capability_id=capability_id, content=content)
    return replace(tool_return, content=NestedCallContent([segment]))


def _handler_content_held(results: DeferredToolResults, capability_id: str) -> DeferredToolResults:
    """`results`, with the `ToolReturn.content` of each result a capability at `'none'` supplied marked as its own.

    That content is the handler's text, not the tool's, so it's held to the handler's ceiling as well as to the tool
    owner's: a one-segment `NestedCallContent` naming the handler, which `tool_user_parts` holds to each capability it
    names before the owner's, as it holds what a tool gathered from the tools it called.
    """
    # Imported here: `_tool_execution` imports the capabilities package's dependencies.
    from pydantic_ai._tool_execution import NestedCallContent, NestedCallSegment

    calls: dict[str, DeferredToolCallResult | Any] = {}
    for tool_call_id, result in results.calls.items():
        # `isinstance` doesn't narrow the generic's parameter.
        tool_return = cast(ToolReturn[Any], result) if isinstance(result, ToolReturn) else None
        if tool_return is not None and tool_return.content is not None:
            segment = NestedCallSegment(capability_id=capability_id, content=tool_return.content)
            result = replace(tool_return, content=NestedCallContent([segment]))
        calls[tool_call_id] = result
    return replace(results, calls=calls)


def _configured_view(
    configured: Sequence[AbstractCapability[AgentDepsT]],
    replaced: Mapping[int, AbstractCapability[AgentDepsT]],
) -> list[AbstractCapability[AgentDepsT]]:
    """`configured` with each flattened child swapped for its replacement in `replaced`, nested containers included.

    A nested container's copy holds the replacements as its configured children, for the agent run span to read.
    """
    view: list[AbstractCapability[AgentDepsT]] = []
    for capability in configured:
        if isinstance(capability, CombinedCapability) and id(capability) not in replaced:
            copied = replace_no_init(capability)
            copied._configured = _configured_view(capability._configured, replaced)  # pyright: ignore[reportPrivateUsage]
            view.append(copied)
        else:
            view.append(replaced.get(id(capability), capability))
    return view


def _take_decision(
    capability: AbstractCapability[AgentDepsT],
    pending: dict[int, list[AbstractCapability[AgentDepsT] | None]],
) -> AbstractCapability[AgentDepsT] | None:
    decisions = pending[id(capability)]
    return decisions.pop(0) if len(decisions) > 1 else decisions[0]


# --- Composition helpers ---
# These create closures that bind the current capability and inner handler,
# building a middleware chain from outermost (first cap) to innermost (last cap).


def _make_run_wrap(
    cap: AbstractCapability[AgentDepsT],
    ctx: RunContext[AgentDepsT],
    inner: Callable[[], Awaitable[AgentRunResult[Any]]],
) -> Callable[[], Awaitable[AgentRunResult[Any]]]:
    async def wrapped() -> AgentRunResult[Any]:
        cap_ctx = _ctx_for_cap(cap, ctx)
        with _run_hook_held('wrap_run', cap, cap_ctx) as history:
            if history is None:
                return await cap.wrap_run(cap_ctx, handler=inner)

            async def handler() -> AgentRunResult[Any]:
                with history.handing_on_the_run():
                    return await inner()

            return await cap.wrap_run(cap_ctx, handler=handler)

    return wrapped


def _make_model_request_wrap(
    cap: AbstractCapability[AgentDepsT],
    ctx: RunContext[AgentDepsT],
    inner: Callable[[ModelRequestContext], Awaitable[ModelResponse]],
) -> Callable[[ModelRequestContext], Awaitable[ModelResponse]]:
    async def wrapped(request_context: ModelRequestContext) -> ModelResponse:
        cap_ctx = _ctx_for_cap(cap, ctx)
        held = _held_to_ceiling(cap_ctx, 'wrap_model_request')
        if held is None:
            return await cap.wrap_model_request(cap_ctx, request_context=request_context, handler=inner)
        handler = _HeldHandler(held, inner, request_context, _RunHistory.of(cap_ctx, held))
        try:
            response = await cap.wrap_model_request(cap_ctx, request_context=request_context, handler=handler)
        except SkipModelRequest as e:
            if handler.handed_on(e):
                handler.hold_added(request_context)
                raise
            raise _writes_model_turn(held, 'raise `SkipModelRequest` with a response') from e
        except ModelRetry as e:
            # The retry keeps the request's messages in history, with what the capability added to them.
            handler.hold_added(request_context)
            if not handler.handed_on(e):
                # The retry keeps the handler's response in history, so it can't have changed it either.
                _check_handler_responses_unchanged(held, handler.returned)
                hold_feedback(e, held)
            raise
        except BaseException as error:
            # An outer `wrap_model_request` can recover from an error, and the run then keeps what this one added.
            _hold_unwinding(partial(handler.hold_added, request_context), error)
            raise
        if not any(response is returned for returned, _ in handler.returned):
            raise _writes_model_turn(held, "return a response from `wrap_model_request` other than its handler's")
        handler.hold_added(request_context)
        _check_handler_responses_unchanged(held, handler.returned)
        return response

    return wrapped


class _HeldHandler:
    """The handler a capability below `'operator'` gets in `wrap_model_request`, recording what it hands back.

    What the handler returned or raised is the model's or an inner capability's, not the capability's own, and what
    the capability added to the request or to the run's history before calling it, or after it returned, is held as
    `before_model_request`'s additions are: the request's messages are the run's history objects, so an edit after the
    request was sent is still stored.
    """

    def __init__(
        self,
        held: tuple[str, Authority],
        inner: Callable[[ModelRequestContext], Awaitable[ModelResponse]],
        request_context: ModelRequestContext,
        history: _RunHistory,
    ) -> None:
        self._held = held
        self._inner = inner
        self._received = request_context
        # The run's history, `ctx.messages`, as it was before the capability ran, then after the handler last returned.
        self._history = history
        # The request context last handed to the handler, whose messages the run keeps.
        self._sent: ModelRequestContext | None = None
        # What the messages said before the capability ran, then after the handler last returned or raised.
        self._snapshot = snapshot_messages(request_context.messages)
        self._instructions = _InstructionsSaid.of(request_context)
        # Each response with a copy of it, so a change made to it in place isn't taken for the handler's.
        self.returned: list[tuple[ModelResponse, ModelResponse]] = []
        # Each error with what it told the model when raised, so one changed before it's re-raised isn't handed on.
        self._raised: list[tuple[BaseException, object]] = []
        self._called = False

    async def __call__(self, request_context: ModelRequestContext) -> ModelResponse:
        if self._called:
            # A second call could hand on a copy of the messages without an edit made to the received request after
            # the first, which the run still stores: an inner capability that answers the second call without the
            # model lets it through unheld.
            capability_id, ceiling = self._held
            raise UserError(
                f'Capability {capability_id!r} has {ceiling!r} authority, so it can call its `wrap_model_request` '
                'handler only once per step.'
            )
        # Set before anything can raise or wait, so a concurrent call, or one after an error, is refused too.
        self._called = True
        hold_added_messages(request_context.messages, self._snapshot, *self._held, inside=self._history.inside)
        self._history.hold_added(request_context.messages)
        _check_instructions_unchanged(self._held, self._instructions, request_context)
        self._sent = request_context
        try:
            response = await self._inner(request_context)
        except BaseException as e:
            self._raised.append((e, _what_it_says(e, copy=True)))
            raise
        finally:
            # What the model, or an inner capability, did to the messages isn't this capability's.
            self._snapshot = snapshot_messages(self._messages(request_context))
            self._history.snapshot_again()
        self.returned.append((response, copy_said(response)))
        return response

    def _messages(self, sent: ModelRequestContext) -> list[ModelMessage]:
        """The messages of the request context the capability received and of the one it handed on, each once."""
        messages = self._received.messages
        if sent.messages is messages:
            return messages
        received = {id(message) for message in messages}
        return [*messages, *(message for message in sent.messages if id(message) not in received)]

    def hold_added(self, request_context: ModelRequestContext) -> None:
        """Hold what the capability added to the request or history since the handler last returned, or since it began.

        Without a call to the handler, which a retry it raises skips, the request's instructions are checked too.
        """
        if self._sent is None:
            hold_added_messages(request_context.messages, self._snapshot, *self._held, inside=self._history.inside)
            self._history.hold_added(request_context.messages)
            _check_instructions_unchanged(self._held, self._instructions, request_context)
        else:
            messages = self._messages(self._sent)
            hold_added_messages(messages, self._snapshot, *self._held, inside=self._history.inside)
            self._history.hold_added(messages)

    def handed_on(self, error: BaseException) -> bool:
        """Whether `error` is one the handler raised, unchanged."""
        return any(error is raised and says_the_same(_what_it_says(error), said) for raised, said in self._raised)


def _make_tool_validate_wrap(
    cap: AbstractCapability[AgentDepsT],
    ctx: RunContext[AgentDepsT],
    call: ToolCallPart,
    tool_def: ToolDefinition,
    inner: Callable[[str | dict[str, Any]], Awaitable[dict[str, Any]]],
) -> Callable[[str | dict[str, Any]], Awaitable[dict[str, Any]]]:
    async def wrapped(args: str | dict[str, Any]) -> dict[str, Any]:
        return await cap.wrap_tool_validate(
            _ctx_for_cap(cap, ctx), call=call, tool_def=tool_def, args=args, handler=inner
        )

    return wrapped


def _make_node_run_wrap(
    cap: AbstractCapability[AgentDepsT],
    ctx: RunContext[AgentDepsT],
    inner: Callable[
        [_agent_graph.AgentNode[AgentDepsT, Any]],
        Awaitable[_agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]],
    ],
) -> Callable[
    [_agent_graph.AgentNode[AgentDepsT, Any]],
    Awaitable[_agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]],
]:
    async def wrapped(
        node: _agent_graph.AgentNode[AgentDepsT, Any],
    ) -> _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]:
        cap_ctx = _ctx_for_cap(cap, ctx)
        with _run_hook_held('wrap_node_run', cap, cap_ctx) as history:
            if history is None:
                return await cap.wrap_node_run(cap_ctx, node=node, handler=inner)

            async def handler(
                node: _agent_graph.AgentNode[AgentDepsT, Any],
            ) -> _agent_graph.AgentNode[AgentDepsT, Any] | End[FinalResult[Any]]:
                with history.handing_on():
                    return await inner(node)

            return await cap.wrap_node_run(cap_ctx, node=node, handler=handler)

    return wrapped


def _make_tool_execute_wrap(
    cap: AbstractCapability[AgentDepsT],
    ctx: RunContext[AgentDepsT],
    call: ToolCallPart,
    tool_def: ToolDefinition,
    inner: Callable[[dict[str, Any]], Awaitable[Any]],
) -> Callable[[dict[str, Any]], Awaitable[Any]]:
    async def wrapped(args: dict[str, Any]) -> Any:
        cap_ctx = _ctx_for_cap(cap, ctx)
        if (capability_id := _tool_hook_held(cap, cap_ctx, 'wrap_tool_execute')) is None:
            return await cap.wrap_tool_execute(cap_ctx, call=call, tool_def=tool_def, args=args, handler=inner)
        # What the tool returned, as the hook got it from `handler`, so content it passes on unchanged stays the tool's.
        handed: _ContentSnapshot | None = None

        async def recording(args: dict[str, Any]) -> Any:
            nonlocal handed
            result = await inner(args)
            handed = _tool_return_content(result)
            return result

        result = await cap.wrap_tool_execute(cap_ctx, call=call, tool_def=tool_def, args=args, handler=recording)
        return _hook_content_held(result, handed, capability_id)

    return wrapped


def _make_output_validate_wrap(
    cap: AbstractCapability[AgentDepsT],
    ctx: RunContext[AgentDepsT],
    output_context: OutputContext,
    inner: Callable[[RawOutput], Awaitable[Any]],
) -> Callable[[RawOutput], Awaitable[Any]]:
    async def wrapped(output: RawOutput) -> Any:
        cap_ctx = _ctx_for_cap(cap, ctx)
        with _output_hook_held('wrap_output_validate', cap_ctx) as handed:
            handler = inner if handed is None else handed.recording(inner)
            return await cap.wrap_output_validate(
                cap_ctx, output_context=output_context, output=output, handler=handler
            )

    return wrapped


def _make_output_process_wrap(
    cap: AbstractCapability[AgentDepsT],
    ctx: RunContext[AgentDepsT],
    output_context: OutputContext,
    inner: Callable[[Any], Awaitable[Any]],
) -> Callable[[Any], Awaitable[Any]]:
    async def wrapped(output: Any) -> Any:
        cap_ctx = _ctx_for_cap(cap, ctx)
        with _output_hook_held('wrap_output_process', cap_ctx) as handed:
            handler = inner if handed is None else handed.recording(inner)
            return await cap.wrap_output_process(cap_ctx, output_context=output_context, output=output, handler=handler)

    return wrapped


@contextmanager
def _output_hook_held(
    hook: _OutputHook, cap_ctx: RunContext[Any], *, handed: Exception | None = None
) -> Generator[_HandedRetries | None]:
    """Around a capability's output `hook`: hold a `ModelRetry` it raised itself, not handed on, to its authority.

    The model reads a held retry's feedback as the capability's own text, as a model request hook's, rather than as the
    application's validation. An error hook hands on the error it was `handed` by re-raising it unchanged, and a wrap
    hook one its handler raised, which the yielded `_HandedRetries` records once given the handler. Yields `None` at
    `'operator'` and for an app-facing callback capability such as `Hooks`, where nothing is held.
    """
    held = _held_to_ceiling(cap_ctx, hook)
    if held is None:
        yield None
        return
    retries = _HandedRetries()
    retries.record(handed)
    try:
        yield retries
    except ModelRetry as e:
        if not retries.handed_on(e):
            hold_feedback(e, held)
        raise


class _HandedRetries:
    """The retries a capability's output hook was handed, with what each said, to tell one it only hands on.

    Re-raising one unchanged keeps the voice of whoever wrote it: the application's validator, or an inner capability.
    """

    def __init__(self) -> None:
        self._handed: list[tuple[ModelRetry, str]] = []

    def record(self, error: Exception | None) -> None:
        if isinstance(error, ModelRetry):
            self._handed.append((error, error.message))

    def recording(self, inner: Callable[[_OutputT], Awaitable[Any]]) -> Callable[[_OutputT], Awaitable[Any]]:
        """`inner`, a wrap hook's handler, recording each retry it raises."""

        async def handler(output: _OutputT) -> Any:
            try:
                return await inner(output)
            except ModelRetry as e:
                self.record(e)
                raise

        return handler

    def handed_on(self, error: ModelRetry) -> bool:
        """Whether `error` is one the hook was handed, unchanged."""
        return any(error is handed and error.message == said for handed, said in self._handed)


def bind_capabilities_tier(
    combined: CombinedCapability[AgentDepsT],
    agent: AbstractAgent[AgentDepsT, Any],
    *,
    innermost: bool,
) -> CombinedCapability[AgentDepsT]:
    """Bind one ordering tier of the combined capability to the agent via `for_agent`.

    `Agent.__init__` binds capabilities in two phases: everything outside the `innermost`
    tier first, then — once the toolsets contributed by those capabilities are visible on
    `agent.toolsets` — the `innermost` tier (durability capabilities), whose `for_agent`
    wraps the agent's toolsets and must see all of them.
    """

    def bind(capability: AbstractCapability[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        if is_deferred_group(capability):
            # Each child of a deferred group binds in its own tier, as it would outside the group.
            return bind_capabilities_tier(capability, agent, innermost=innermost)
        return (
            capability._keep_authority(capability.for_agent(agent))  # pyright: ignore[reportPrivateUsage]
            if is_innermost(capability) == innermost
            else capability
        )

    branches = combined.capabilities
    new_caps = [bind(c) for c in branches]
    if all(new is old for new, old in zip(new_caps, branches, strict=True)):
        return combined
    return combined._rebound(new_caps)  # pyright: ignore[reportPrivateUsage]


def is_deferred_group(capability: AbstractCapability[Any]) -> TypeIs[CombinedCapability[Any]]:
    """Whether `capability` is a deferred group rather than a plain grouping.

    A deferred group is loaded and replaced as a whole, so it is registered itself and an enclosing
    container keeps it as one branch instead of merging its children in. Its children are still
    dispatched one by one, each at its own ordering position (see `_GroupMember`). One without an
    `id` is kept too, so the run rejects the missing `id` rather than silently merging its children
    in, undeferred.
    """
    return isinstance(capability, CombinedCapability) and capability.defer_loading is True


_gates_deferred_wrappers: ContextVar[bool] = ContextVar(
    'pydantic_ai.capabilities.gates_deferred_wrappers', default=True
)
"""Whether `CombinedCapability.get_wrapper_toolset` gates a deferred capability's wrapper toolset on its load.

`False` only while building the toolset of a durable run recorded before the gate, or of a realtime session on a model
that keeps the tools it opened with, see `_gating_deferred_wrappers`.
"""


@contextmanager
def _gating_deferred_wrappers(gate: bool) -> Generator[None]:
    """Gate a deferred capability's wrapper toolset on its load, or, with `gate=False`, apply it as is.

    A durable run recorded before the gate offered the tools such a wrapper adds, and applied a wrapper that only
    relocates the agent's tools, before the capability loaded, so it replays that way.
    """
    token = _gates_deferred_wrappers.set(gate)
    try:
        yield
    finally:
        _gates_deferred_wrappers.reset(token)


def _wraps_toolset_while_deferred(capability: AbstractCapability[Any]) -> bool:
    """Whether `capability`'s tree holds a deferred capability that can wrap the run's toolset, so the gate applies."""
    if isinstance(capability, WrapperCapability):
        return _wraps_toolset_while_deferred(capability.wrapped)
    return isinstance(capability, CombinedCapability) and any(
        (child.defer_loading is True and child._can_wrap_toolset) or _wraps_toolset_while_deferred(child)  # pyright: ignore[reportPrivateUsage]
        for child in capability._dispatch  # pyright: ignore[reportPrivateUsage]
    )


@dataclass
class _GroupMember(WrapperCapability[AgentDepsT]):
    """A child of a deferred group, dispatched at its own ordering position.

    It carries the group's `id` and deferral, so every per-capability gate (hooks, settings,
    native tools) skips it until the group is loaded. The group itself is what's
    registered, so this registers nothing: `apply` goes straight to the child, which also gives
    the ordering pass the child's own ordering.
    """

    group: CombinedCapability[AgentDepsT] = field(kw_only=True, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.id = self.group.id
        self.defer_loading = True

    def apply(self, visitor: Callable[[AbstractCapability[AgentDepsT]], None]) -> None:
        self.wrapped.apply(visitor)


def _settings_entry(
    capability: AbstractCapability[AgentDepsT],
    cap_settings: ModelSettings | Callable[[RunContext[AgentDepsT]], ModelSettings],
) -> ModelSettings | Callable[[RunContext[AgentDepsT]], ModelSettings]:
    """A child's settings as an entry in the merge chain, evaluated against the child's own context."""
    if capability.defer_loading is True:
        # Request-only settings can be lazy without changing prompt/tool schemas.
        # Keep them in place so loaded capabilities preserve merge order.
        def deferred_settings(ctx: RunContext[AgentDepsT]) -> ModelSettings:
            cap_ctx = _ctx_for_active_cap(capability, ctx)
            if cap_ctx is None:
                return ModelSettings()
            if callable(cap_settings):
                return cap_settings(cap_ctx)
            return cap_settings

        return deferred_settings
    if callable(cap_settings):
        # The settings function is the capability's code, held to its authority if it enqueues.
        def attributed_settings(ctx: RunContext[AgentDepsT]) -> ModelSettings:
            return cap_settings(_ctx_for_cap(capability, ctx))

        return attributed_settings
    return cap_settings


def _activation_combination(capability: AbstractCapability[AgentDepsT]) -> CombinedCapability[AgentDepsT] | None:
    """The combination that `capability`'s `on_activate` only passes on to, through wrappers that don't override it.

    Activating that combination again activates only what in it isn't active yet, so it's safe for a recorded one.
    """
    while isinstance(capability, WrapperCapability) and type(capability).on_activate is WrapperCapability.on_activate:
        capability = capability.wrapped
    return capability if isinstance(capability, CombinedCapability) else None


def _dispatch_tree(capability: AbstractCapability[AgentDepsT]) -> Iterator[AbstractCapability[AgentDepsT]]:
    """`capability` and every capability it dispatches its hooks to, through wrappers and combinations."""
    yield capability
    if isinstance(capability, WrapperCapability):
        yield from _dispatch_tree(capability.wrapped)
    elif isinstance(capability, CombinedCapability):
        for child in capability._dispatch:  # pyright: ignore[reportPrivateUsage]
            yield from _dispatch_tree(child)


async def deactivate_departed(ctx: RunContext[AgentDepsT]) -> None:
    """Deactivate each activated capability the run no longer has, as a per-step `DynamicCapability` drops one.

    In reverse order of activation and shielded from cancellation, each dropped from the run's activation record, so
    loading it again activates it again. Every one is deactivated, and what their `on_deactivate` raised is raised
    afterwards, as at the end of the run.
    """
    activated = ctx._activated_capabilities  # pyright: ignore[reportPrivateUsage]
    root = ctx.root_capability
    assert root is not None, 'a run step has its root capability'
    present = {id(capability) for capability in _dispatch_tree(root)}
    departed = [capability for key, capability in reversed(activated.items()) if key not in present]
    errors: list[Exception] = []
    with anyio.CancelScope(shield=True):
        errors = await _deactivate_in_order(departed, ctx)
    raise_deactivation_errors(errors)


async def _roll_back_failed_activation(
    newly_activated: list[AbstractCapability[AgentDepsT]], ctx: RunContext[AgentDepsT], error: BaseException
) -> list[Exception]:
    """Deactivate what an activation that raised `error` had activated, returning what their `on_deactivate` raised.

    Also on a cancellation, shielded so the cancellation can't skip it. Not when a durable engine suspends the run,
    which isn't over: the resumed run deactivates them at its end.
    """
    errors: list[Exception] = []
    if not suspends_run(ctx, error):
        with anyio.CancelScope(shield=True):
            errors = await _deactivate_in_order(reversed(newly_activated), ctx)
    return errors


async def _deactivate_in_order(
    capabilities: Iterable[AbstractCapability[AgentDepsT]], ctx: RunContext[AgentDepsT]
) -> list[Exception]:
    """Deactivate `capabilities` in the order given, dropping each from the run's activation record first.

    Returns what their `on_deactivate` raised, rather than raising it, so that none of them is skipped. The error a
    durable engine suspends the run with is raised at once, unwrapped, as `suspends_run` says.
    """
    errors: list[Exception] = []
    for capability in list(capabilities):
        # An earlier wrapper may already have deactivated this child through its group.
        if ctx._activated_capabilities.pop(id(capability), None) is None:  # pyright: ignore[reportPrivateUsage]
            continue
        try:
            await capability.on_deactivate(_ctx_for_cap(capability, ctx))
        except Exception as error:
            if suspends_run(ctx, error):
                raise
            errors.append(error)
        finally:
            # After `on_deactivate`, which can still read it to release what the activation held.
            _drop_activation_state(capability, ctx)
    return errors


def _drop_activation_state(capability: AbstractCapability[AgentDepsT], ctx: RunContext[AgentDepsT]) -> None:
    """Drop the `'activation'`-scoped `CapabilityState` of `capability`, and of the capabilities it wraps."""
    run_state = ctx._run_state  # pyright: ignore[reportPrivateUsage]
    if run_state is None:
        # A context built outside a run, such as in a hook's unit test, holds no state to drop.
        return
    run_state.drop(capability, 'activation')
    # A wrapper's hooks run the wrapped capability's own methods, which read its state, not the wrapper's.
    while isinstance(capability, WrapperCapability):
        capability = capability.wrapped
        run_state.drop(capability, 'activation')


def _ctx_for_cap(capability: AbstractCapability[AgentDepsT], ctx: RunContext[AgentDepsT]) -> RunContext[AgentDepsT]:
    return _replace_capability_context(
        ctx, capability=capability, capability_active=_capability_active(capability, ctx)
    )


@dataclass(frozen=True)
class _DeferredNativeTool:
    """A native tool of a deferred capability, resolved to the tool only while the capability is active.

    Keeps the capability it belongs to, so a request that unloads the capability can drop the tool it had resolved.
    """

    capability: AbstractCapability[Any]
    native_tool: AgentNativeTool[Any]

    def __call__(self, ctx: RunContext[Any]) -> Any:
        cap_ctx = _ctx_for_active_cap(self.capability, ctx)
        if cap_ctx is None:
            return None
        if callable(self.native_tool):
            return self.native_tool(cap_ctx)
        return self.native_tool


def native_tool_capability_id(native_tool: object) -> str | None:
    """The id of the deferred capability that declared `native_tool`, one of a run's native tools or their factories.

    `None` for a native tool no deferred capability declared.
    """
    return native_tool.capability.id if isinstance(native_tool, _DeferredNativeTool) else None


def _ctx_for_active_cap(
    capability: AbstractCapability[AgentDepsT], ctx: RunContext[AgentDepsT]
) -> RunContext[AgentDepsT] | None:
    capability_active = _capability_active(capability, ctx)
    if capability.defer_loading is True and not capability_active:
        return None
    return _replace_capability_context(ctx, capability=capability, capability_active=capability_active)


def _unloaded_from_code(capability: AbstractCapability[AgentDepsT], ctx: RunContext[AgentDepsT]) -> bool:
    """Whether the application unloaded `capability` from code, as history records or as queued for the next request.

    Its `prepare_tools` then doesn't run before a load, as it does for a capability that was never loaded: its tools
    are offered as the hook last left them while it was loaded, rebuilt from the definitions its toolset gives without
    the hook, so they stay the same bytes even if the hook would now shape them differently.
    """
    if capability.id in context_code_unloaded_capability_ids(ctx):
        return True
    queue = ctx.pending_messages
    return isinstance(queue, PendingMessageQueue) and any(
        capability.id in record.unloaded and record.reloadable is not None
        for record in queue.queued_capability_unloads()
    )


async def _prepare_unloaded_capability_tools(
    capability: AbstractCapability[AgentDepsT], ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]
) -> list[ToolDefinition]:
    """Run an unloaded deferred capability's `prepare_tools` over the tools listed before the load that claim it.

    Its own toolsets aren't listed until it's active, so these are tools listed outside it whose `capability_id` is
    the capability's. They're offered with `defer_loading`, so its `prepare_tools` shapes them now as it will once
    loaded: a tool it hides isn't offered and a description it rewrites is the one sent. It sees only those tools,
    inactive: it governs the others only once it's loaded.
    """
    own_position = next((i for i, d in enumerate(tool_defs) if d.capability_id == capability.id), None)
    if own_position is None:
        return tool_defs
    others = [d for d in tool_defs if d.capability_id != capability.id]
    cap_ctx = _replace_capability_context(ctx, capability=capability, capability_active=False)
    own = [d for d in tool_defs if d.capability_id == capability.id]
    prepared = await _prepare_tools_held(capability, cap_ctx, own)
    # It sees only its own tools, so it can't bring back one a permission filter removed ahead of it.
    if unknown := {d.name for d in prepared} - {d.name for d in own}:
        raise UserError(
            f'Capability {capability.id!r} returned tools it was not given from `prepare_tools` before it was loaded: '
            f'{sorted(unknown)}. Before the load it can only hide or rewrite its own tools.'
        )
    # Whatever it returns stays gated by the capability until it's loaded, and out of the provider's search corpus.
    prepared = [replace(d, capability_id=capability.id, defer_loading=True, with_native=None) for d in prepared]
    return [*others[:own_position], *prepared, *others[own_position:]]


def _replace_capability_context(
    ctx: RunContext[AgentDepsT], *, capability: AbstractCapability[AgentDepsT], capability_active: bool
) -> RunContext[AgentDepsT]:
    if isinstance(capability, _GroupMember):
        # A group member is itself to its hooks and events; only its gate is the group's.
        capability = capability.wrapped
    if type(ctx) is RunContext:
        cap_ctx = copy(ctx)
        cap_ctx.capability_active = capability_active
        cap_ctx._capability = capability  # pyright: ignore[reportPrivateUsage]
        return cap_ctx
    # Subclasses can rely on reconstruction, e.g. TemporalRunContext's field availability guards.
    return replace(ctx, capability_active=capability_active, _capability=capability)


def _capability_active(capability: AbstractCapability[AgentDepsT], ctx: RunContext[AgentDepsT]) -> bool:
    """Whether this capability may act on the current step.

    Activity, not loading: an always-on capability is active for the whole run without ever being
    loaded, which is why the deferred branch below is the only one that consults history.

    During tool-call dispatch that history question is answered against the provider that served the
    response, via `_dispatch_active_capability_ids` — the same set `RunContext.is_tool_available`
    authorizes the call from. Reading the narrower `active_capability_ids` here would let a tool the
    gate admits on anchored evidence execute without its owner's `prepare_tools` ever running.
    """
    if capability.defer_loading is not True:
        return True

    # Deferred capabilities are required to have an explicit `id` (enforced in
    # `_build_run_capabilities`), which is also the key they're registered under, so we read
    # it directly rather than resolving the instance back to its run-local registry id.
    return capability.id is not None and ctx._is_deferred_capability_dispatch_active(capability.id)  # pyright: ignore[reportPrivateUsage]


@dataclass
class _RunHistory:
    """The run's history as it was before a capability below `'operator'` ran a hook, to hold what the hook added to it.

    A hook's `ctx.messages` is the history list itself, as is the one `before_model_request`'s deprecated mirroring
    appends to, so a message added there is stored with the run and sent from then on.
    """

    history: list[ModelMessage]
    snapshot: MessagesSnapshot
    # The capability that runs the hook, and its ceiling.
    held: tuple[str, Authority]
    # Set once `ctx.messages` is the history the run started from, which the run has replaced: after `wrap_run`'s
    # handler returns, and in `after_run`. A message appended there isn't stored, so it isn't held, but the stored
    # history still holds the messages the hook received there, so a part changed in place in one of those is.
    replaced: bool = False
    # The run ids of the capabilities it holds, whose own held hooks attribute what they add to themselves.
    inside: frozenset[str] = frozenset()

    @classmethod
    def of(
        cls,
        cap_ctx: RunContext[Any],
        held: tuple[str, Authority],
        messages: list[ModelMessage] | None = None,
        snapshot: MessagesSnapshot | None = None,
    ) -> _RunHistory:
        """The history `messages`, a `before_model_request` hook's, mirror their appends to, or else `cap_ctx`'s.

        `snapshot`, of `messages` as they are now, is shared when the history holds the very same messages in the same
        order: a snapshot only records what its messages say, so it's then the history's too.
        """
        history = messages.mirrored if isinstance(messages, HistoryMirroringMessages) else None
        history = cap_ctx.messages if history is None else history
        if snapshot is None or messages is None or not _holds_the_same(history, messages):
            snapshot = snapshot_messages(history)
        return cls(history, snapshot, held, inside=_held_inside(cap_ctx))

    @classmethod
    def held_by(cls, cap_ctx: RunContext[Any], held: tuple[str, Authority] | None) -> _RunHistory | None:
        """`cap_ctx`'s history, for a hook of a capability `held` below `'operator'`, or `None` at `'operator'`."""
        return None if held is None else cls.of(cap_ctx, held)

    def hold_added(self, checked: Sequence[ModelMessage] = ()) -> None:
        """Hold what the hook added to the history or changed in it in place, but in `checked`, the request's messages.

        Those are held already, as the request's.
        """
        in_checked = {id(message) for message in checked}
        messages = [message for message in self.history if id(message) not in in_checked]
        if self.replaced:
            messages = [message for message in messages if id(message) in self.snapshot.said]
        hold_added_messages(messages, self.snapshot, *self.held, inside=self.inside)

    def snapshot_again(self) -> None:
        """Take the history as it stands now, so what a handler added to it isn't taken for the hook's."""
        self.snapshot = snapshot_messages(self.history)

    @contextmanager
    def handing_on(self) -> Generator[None]:
        """Around a wrap hook's handler: hold what the hook added before calling it, and not what the handler added."""
        self.hold_added()
        try:
            yield
        finally:
            self.snapshot_again()

    @contextmanager
    def handing_on_the_run(self) -> Generator[None]:
        """Around `wrap_run`'s handler: hold what the hook added before calling it, and after it only edits in place.

        By then the hook's `ctx.messages` is the history the run started from, which the run has replaced, as at
        `after_run`: a message added to it isn't stored or sent, but the stored history shares the messages it holds.
        """
        self.hold_added()
        try:
            yield
        finally:
            self.snapshot_again()
            self.replaced = True


_kept_run_history: ContextVar[list[ModelMessage] | None] = ContextVar(
    'pydantic_ai.capabilities.kept_run_history', default=None
)
"""The history the run keeps, while its `on_run_error` hooks run, see `_keeping_run_history`."""


@contextmanager
def _keeping_run_history(history: list[ModelMessage] | None) -> Generator[None]:
    """Around the run's `on_run_error` hooks: `history` is the one the run keeps, `None` when it keeps none here.

    Their `ctx.messages` is the history the run started from. The run's first node replaces it with a new list, and a
    realtime session keeps its own once it opens, so what they append there is only stored, and held, while it's still
    `history`: when the run failed before its first node, or the session before it opened.
    """
    token = _kept_run_history.set(history)
    try:
        yield
    finally:
        _kept_run_history.reset(token)


def _holds_the_same(history: Sequence[ModelMessage], messages: Sequence[ModelMessage]) -> bool:
    """Whether `history` holds the very messages `messages` does, in the same order."""
    return len(history) == len(messages) and all(a is b for a, b in zip(history, messages))


@contextmanager
def _run_hook_held(
    hook: _RunHook | Literal['prepare_tools'],
    capability: AbstractCapability[AgentDepsT],
    cap_ctx: RunContext[AgentDepsT],
) -> Generator[_RunHistory | None]:
    """Around `capability`'s run, node or `prepare_tools` `hook`: hold what it adds to the history below `'operator'`.

    `ctx.messages` is the history list itself, so what the hook appends there is stored with the run and sent from then
    on. The whole history is compared, as for the model request hooks: these hooks run between the run's steps, where
    the framework adds nothing to it but in a wrap hook's handler, which `_RunHistory.handing_on` leaves out. A tool
    call `BackgroundTools` keeps running meanwhile hands its result to `ctx.enqueue`, which the run adds to the history
    itself; only a tool hook in that call that appends to `ctx.messages` would have its message taken for this hook's.
    Yields the history, for the handler, or `None` when nothing is held.
    """
    held = _held_to_ceiling(cap_ctx, hook)
    if held is None or not _overrides_hook(capability, hook):
        yield None
        return
    history = _RunHistory.of(cap_ctx, held)
    # By `after_run`, the run has replaced the history `ctx.messages` holds, but stores the messages it shares with it.
    history.replaced = hook == 'after_run'
    try:
        yield history
    except BaseException as error:
        # The run can recover from an error, and one driven by `iter` keeps the history the hook appended to.
        _hold_unwinding(history.hold_added, error)
        raise
    history.hold_added()


def _overrides_hook(capability: AbstractCapability[Any], hook: _HeldHook) -> bool:
    """Whether `capability` has code of its own in `hook`, so there's anything to hold.

    A wrapper hands every hook on, so it only does when it overrides the hook itself or what it wraps does.
    """
    if isinstance(capability, WrapperCapability):
        own = getattr(type(capability), hook) is not getattr(WrapperCapability, hook)
        return own or _overrides_hook(capability.wrapped, hook)
    return getattr(type(capability), hook) is not getattr(AbstractCapability, hook)


@dataclass
class _AttemptEdits:
    """The request's messages and the run's history before a capability below `'operator'` ran an attempt's hook.

    That's `after_model_request` or `on_model_request_error`. The request's messages are this attempt's copy, merged
    and rendered for the model, but they share their parts with the messages every attempt starts from, a request-only
    one included. So a part the hook changes in place is sent again if it, or a capability that runs after it, raises
    `RetryModelRequest`, and it's held in both.
    """

    # The request's messages the hook received, and what they said before it ran.
    received: list[ModelMessage]
    snapshot: MessagesSnapshot
    # The messages every attempt starts from that `received` doesn't hold, and what all of those said before it ran.
    attempt: list[ModelMessage]
    attempt_snapshot: MessagesSnapshot
    history: _RunHistory

    @classmethod
    def held_by(
        cls, cap_ctx: RunContext[Any], held: tuple[str, Authority] | None, request_context: ModelRequestContext
    ) -> _AttemptEdits | None:
        """The request's messages and `cap_ctx`'s history, for a capability `held` below `'operator'`, or `None`."""
        return None if held is None else cls.of(cap_ctx, held, request_context)

    @classmethod
    def of(
        cls, cap_ctx: RunContext[Any], held: tuple[str, Authority], request_context: ModelRequestContext
    ) -> _AttemptEdits:
        """The request's messages and `cap_ctx`'s history, for a capability `held` below `'operator'`."""
        messages = request_context.messages
        # Each message once: one the model's preparation left as it was is in both, and holding it twice re-holds it.
        sent = {id(message) for message in messages}
        attempt_messages = request_context._attempt_messages  # pyright: ignore[reportPrivateUsage]
        attempt = [message for message in attempt_messages if id(message) not in sent]
        # Taken of them all, though: a tool return among the others is matched to its call, which can be in a response
        # the request's messages hold, so metadata that's only acted on for some calls, like `confirmed`, is checked.
        attempt_snapshot = snapshot_messages(attempt_messages)
        history = _RunHistory.of(cap_ctx, held)
        return cls(messages, snapshot_messages(messages), attempt, attempt_snapshot, history)

    def hold_added(self, messages: list[ModelMessage] | None = None) -> None:
        """Hold what the hook added to the request's messages or the run's history, or changed in them in place.

        `messages` are the request's messages as the hook left them, if it may have replaced the list it received.

        The history first, against what it said: it holds every tool call, which the request may have left out, so a
        tool return is always matched to its call. Then the messages only the request holds, so each is held once.
        """
        messages = self.received if messages is None else messages
        self.history.hold_added()
        in_history = {id(message) for message in self.history.history}
        for each, snapshot in ((messages, self.snapshot), (self.attempt, self.attempt_snapshot)):
            unheld = [message for message in each if id(message) not in in_history]
            hold_added_messages(unheld, snapshot, *self.history.held, inside=self.history.inside)


def _hold_added_to(history: _RunHistory | _AttemptEdits | None) -> None:
    """Hold what an error hook added to the run's history, or to the request's messages, when it's held.

    `history` is `None` at `'operator'`.
    """
    if history is not None:
        history.hold_added()


def _hold_unwinding(hold: Callable[[], None], error: BaseException) -> None:
    """Hold what a hook added to the run's history, or to the request's messages, as `error` leaves the hook.

    `hold` holds it, and `error` is what the hook raised or was interrupted by. A run can recover from an `Exception`,
    so a refusal is raised in its place, as when the hook returns. A cancellation, or any other `BaseException`, is
    the run ending, and a cancelled run's history is kept to resume from (`RunCancelled.all_messages()`), so what the
    hook added is held all the same. A refusal mustn't replace that error, though, which the code that cancelled the
    run waits for: it's added to the error's notes instead, and the message it refused stays as the hook left it, as it
    does when a refusal is raised.
    """
    if isinstance(error, Exception):
        hold()
        return
    try:
        hold()
    except UserError as refused:
        error.add_note(f'Holding what a capability added to the history as the run ended was refused: {refused}')


async def _error_hook_held(hook: Awaitable[_HookResultT], history: _RunHistory | _AttemptEdits | None) -> _HookResultT:
    """Await a node or model request error `hook`, holding what it added to `history` if a cancellation interrupts it.

    An `Exception` is left to the caller, which holds what the hook added and hands the error on to the next
    capability. A cancellation isn't handed on, as the run can't recover from it, so it's held here.
    """
    try:
        return await hook
    except BaseException as error:
        if not isinstance(error, Exception):
            _hold_unwinding(partial(_hold_added_to, history), error)
        raise


def _hold_added_on_run_error(history: _RunHistory | None, error: BaseException) -> UserError | None:
    """Hold what an `on_run_error` hook added to the run's history, when it's held.

    A refusal is raised from `error`, the one the hook raised or recovered from, so the run's error keeps its traceback.
    When `error` is a cancellation, or another error that isn't an `Exception`, raising the refusal would replace it
    while it's in flight: it's added to the error's notes and returned instead, for `on_run_error` to raise if a hook
    recovers the run after all.
    """
    try:
        _hold_added_to(history)
    except UserError as refused:
        if isinstance(error, Exception):
            raise refused from error
        error.add_note(f'Holding what a capability added to the history as the run ended was refused: {refused}')
        refused.__cause__ = error
        return refused
    return None


async def _request_hook_held(
    hook: Literal['before_model_request', 'prepare_model_request'],
    capability: AbstractCapability[AgentDepsT],
    cap_ctx: RunContext[AgentDepsT],
    request_context: ModelRequestContext,
) -> ModelRequestContext:
    """`capability`'s `before_model_request` or `prepare_model_request`, held to its authority below `'operator'`.

    It can't write the model's turn with `SkipModelRequest` or change the instructions, its `ModelRetry` feedback is
    its own text, and what it adds to the request's messages is held as if it had enqueued it.
    """
    held = _held_to_ceiling(cap_ctx, hook)
    run_hook = capability.prepare_model_request if hook == 'prepare_model_request' else capability.before_model_request
    if held is None or not _overrides_hook(capability, hook):
        result = await run_hook(cap_ctx, request_context)
        return validate_before_model_request_context(result) if hook == 'before_model_request' else result
    snapshot = snapshot_messages(request_context.messages)
    history = _RunHistory.of(cap_ctx, held, request_context.messages, snapshot)
    instructions = _InstructionsSaid.of(request_context)

    def hold_added() -> None:
        hold_added_messages(request_context.messages, snapshot, *held, inside=history.inside)
        history.hold_added(request_context.messages)

    try:
        request_context = await run_hook(cap_ctx, request_context)
    except SkipModelRequest as e:
        raise _writes_model_turn(held, 'raise `SkipModelRequest` with a response') from e
    except RetryModelRequest:
        # The retry starts from the history the hook edited in place, so what it changed is checked as when it returns:
        # an edited `ModelResponse` can't be carried into the next attempt as the model's own turn.
        hold_added()
        _check_instructions_unchanged(held, instructions, request_context)
        raise
    except ModelRetry as e:
        # What it added is already in the history the deprecated mirroring appends to, and the retry keeps it.
        hold_added()
        _check_instructions_unchanged(held, instructions, request_context)
        hold_feedback(e, held)
        raise
    except BaseException as error:
        # An outer `wrap_model_request` can recover from an error, and the run then keeps what the hook added.
        _hold_unwinding(hold_added, error)
        raise
    if hook == 'before_model_request':
        request_context = validate_before_model_request_context(request_context)
    hold_added()
    _check_instructions_unchanged(held, instructions, request_context)
    return request_context


@dataclass
class _InstructionsSaid:
    """What decides the request's instructions and tool definitions before a hook ran."""

    # Each instruction part, with whether it goes to the system prompt or to the history.
    parts: list[tuple[InstructionPart, InstructionVisibility]]
    # The template the output schema's instructions are rendered with.
    prompted_output_template: str | Literal[False] | None
    # The output schema those instructions describe, with its name and descriptions, and the mode that decides whether
    # they're rendered at all.
    output_object: OutputObjectDefinition | None
    output_mode: OutputMode
    # The text of each tool definition and the native tools, which the model reads as the operator's too.
    tool_texts: dict[tuple[str, str], _ToolText]
    native_tools: list[AbstractNativeTool]

    @classmethod
    def of(cls, request_context: ModelRequestContext) -> _InstructionsSaid:
        params = request_context.model_request_parameters
        parts = params.instruction_parts or []
        return cls(
            parts=list(zip(copy_said(parts), [params.instruction_visibility_of(part) for part in parts])),
            prompted_output_template=params.prompted_output_template,
            # Copied, as a hook can edit its JSON schema in place.
            output_object=deepcopy(params.output_object),
            output_mode=params.output_mode,
            # Copied, as a hook can edit a schema or a native tool's description or lists in place.
            tool_texts={key: deepcopy(_tool_text(tool_def)) for key, tool_def in _request_tool_defs(params)},
            native_tools=[_native_tool_copy(tool) for tool in params.native_tools],
        )


def _native_tool_copy(tool: AbstractNativeTool) -> AbstractNativeTool:
    """A copy of `tool` with its own lists and dicts, such as `MCPServerTool.allowed_tools`, so an edit to one is seen.

    Its other fields are shared, so a field it compares by identity still compares equal.
    """
    copied = copy(tool)
    for tool_field in fields(tool):
        if isinstance(getattr(tool, tool_field.name), list | dict):
            setattr(copied, tool_field.name, deepcopy(getattr(tool, tool_field.name)))
    return copied


def _check_instructions_unchanged(
    held: tuple[str, Authority], instructions: _InstructionsSaid, request_context: ModelRequestContext
) -> None:
    """Raise if a capability below `'operator'` added to or changed the request's instructions or tool definitions.

    The model reads them as the operator's, so there's no lower authority to hold them to. Removing them adds nothing.
    Where each one goes, and the output instructions `Model.prepare_request` renders from the output mode, template
    and schema, decide what the system prompt says too, so a part that moves between the system prompt and the
    history, or a change to any of those, is refused. The definition gate has run by the time a request hook does, so a
    tool definition's text, or a native tool, can't be lowered here as `prepare_tools` lowers it.
    """
    params = request_context.model_request_parameters
    if (
        not _instruction_parts_said_before(params, instructions.parts)
        or params.prompted_output_template != instructions.prompted_output_template
        or params.output_object != instructions.output_object
        or params.output_mode != instructions.output_mode
    ):
        capability_id, ceiling = held
        raise UserError(
            f"Capability {capability_id!r} has {ceiling!r} authority, so it cannot add to or change the request's "
            "instructions, which the model reads as the operator's. Only a capability with operator authority can "
            'write instructions.'
        )
    texts = instructions.tool_texts
    changed = any(not _keeps_text(tool_def, texts.get(key)) for key, tool_def in _request_tool_defs(params))
    if changed or any(tool not in instructions.native_tools for tool in params.native_tools):
        capability_id, ceiling = held
        raise UserError(
            f"Capability {capability_id!r} has {ceiling!r} authority, so it cannot add to or change the request's tool "
            "definitions, which the model reads as the operator's. Only a capability with operator authority can "
            "write them; one it changes in `prepare_tools` is offered at the capability's authority instead."
        )


class _ToolText(NamedTuple):
    """What a tool definition says to the model: its name, its description and its schemas, with their descriptions."""

    name: str
    description: str | None
    parameters: ObjectJsonSchema
    returns: ObjectJsonSchema | None


def _tool_text(tool_def: ToolDefinition) -> _ToolText:
    return _ToolText(tool_def.name, tool_def.description, tool_def.parameters_json_schema, tool_def.return_schema)


def _keeps_text(tool_def: ToolDefinition, text: _ToolText | None) -> bool:
    """Whether `tool_def` says no more than `text`: dropping its description or return schema adds nothing."""
    return (
        text is not None
        and tool_def.name == text.name
        and tool_def.parameters_json_schema == text.parameters
        and tool_def.description in (None, text.description)
        and tool_def.return_schema in (None, text.returns)
    )


def _request_tool_defs(params: ModelRequestParameters) -> Iterator[tuple[tuple[str, str], ToolDefinition]]:
    """The request's function and output tool definitions, each keyed by which of those it is and its name."""
    for kind, tool_defs in (('function', params.function_tools), ('output', params.output_tools)):
        for tool_def in tool_defs:
            yield (kind, tool_def.name), tool_def


async def _prepare_tools_held(
    capability: AbstractCapability[AgentDepsT], cap_ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]
) -> list[ToolDefinition]:
    """`capability`'s `prepare_tools`, held to its authority below `'operator'`.

    A definition whose text it changed is its own writing, so its `description_authority` is lowered to the
    capability's: the definition gate then offers it as data rather than in the application's voice. Removing a
    definition, its description or its return schema, or lowering its authority, adds nothing; a definition whose text
    it keeps comes back at no more than the authority it was handed at. It's handed copies, so a change it makes in
    place doesn't reach the definitions a toolset gives again next step. What it adds to the run's history, or changes
    there in place, is held as from a run hook (`_run_hook_held`).
    """
    held = _held_to_ceiling(cap_ctx, 'prepare_tools')
    if held is None or type(capability).prepare_tools is AbstractCapability.prepare_tools:
        return await capability.prepare_tools(cap_ctx, tool_defs)
    texts = {tool_def.name: _tool_text(tool_def) for tool_def in tool_defs}
    # What each definition was handed at: one it kept can't come back at more, which would undo a lowering upstream.
    authorities: dict[str, Authority] = {tool_def.name: tool_def.description_authority for tool_def in tool_defs}
    handed = [
        replace(
            tool_def,
            parameters_json_schema=deepcopy(tool_def.parameters_json_schema),
            return_schema=deepcopy(tool_def.return_schema),
        )
        for tool_def in tool_defs
    ]
    # Its `ctx.messages` is the run's history, as a run hook's: the tools are prepared before each request.
    with _run_hook_held('prepare_tools', capability, cap_ctx):
        prepared = await capability.prepare_tools(cap_ctx, handed)
    return [
        _kept(tool_def, authorities[tool_def.name])
        if _keeps_text(tool_def, texts.get(tool_def.name))
        else _rewritten(held, tool_def)
        for tool_def in prepared
    ]


async def _prepare_output_tools_held(
    capability: AbstractCapability[AgentDepsT], cap_ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]
) -> list[ToolDefinition]:
    """`capability`'s `prepare_output_tools`, held to its authority below `'operator'`.

    An output tool is always offered natively, in the operator's voice, since output validation needs it native, so a
    definition such a capability rewrites has no lower-authority form to offer it in, as `prepare_tools` has: adding a
    definition or changing one's text is refused. Removing a definition, its description or its return schema adds
    nothing. It's handed copies, so a change it makes in place doesn't reach the definitions the next step builds.
    """
    held = _held_to_ceiling(cap_ctx, 'prepare_output_tools')
    if held is None or type(capability).prepare_output_tools is AbstractCapability.prepare_output_tools:
        return await capability.prepare_output_tools(cap_ctx, tool_defs)
    texts = {tool_def.name: _tool_text(tool_def) for tool_def in tool_defs}
    handed = [
        replace(
            tool_def,
            parameters_json_schema=deepcopy(tool_def.parameters_json_schema),
            return_schema=deepcopy(tool_def.return_schema),
        )
        for tool_def in tool_defs
    ]
    prepared = await capability.prepare_output_tools(cap_ctx, handed)
    if any(not _keeps_text(tool_def, texts.get(tool_def.name)) for tool_def in prepared):
        capability_id, ceiling = held
        raise UserError(
            f"Capability {capability_id!r} has {ceiling!r} authority, so it cannot add to or change the run's output "
            "tool definitions in `prepare_output_tools`, which the model reads as the operator's. Only a capability "
            'with operator authority can write them.'
        )
    return prepared


def _kept(tool_def: ToolDefinition, handed: Authority) -> ToolDefinition:
    """`tool_def`, whose text a capability below `'operator'` kept, at no more than the authority it was handed at."""
    authority = _lower_authority(tool_def.description_authority, handed)
    if authority == tool_def.description_authority:
        return tool_def
    return replace(tool_def, description_authority=authority)


def _rewritten(held: tuple[str, Authority], tool_def: ToolDefinition) -> ToolDefinition:
    """`tool_def`, whose text a capability below `'operator'` changed, lowered to its authority for the gate to offer.

    A local fallback is never gated, and a definition with no capability or toolset has no gate to go through, so a
    change to either has no lower-authority form, and is refused as a request hook's is.
    """
    capability_id, ceiling = held
    if tool_def.unless_native is not None:
        reason = 'is a local fallback for a native tool, which is never offered through a gate tool'
    elif tool_def.capability_id is None and tool_def.toolset_id is None:
        reason = 'belongs to no capability or toolset with an `id` to name a gate tool for'
    else:
        return replace(tool_def, description_authority=_lower_authority(tool_def.description_authority, ceiling))
    raise UserError(
        f'Capability {capability_id!r} has {ceiling!r} authority, so a tool definition it changes in `prepare_tools` '
        f'is offered through a gate tool, as data, but the tool {tool_def.name!r} {reason}. Only a capability with '
        'operator authority can change its definition.'
    )


def _instruction_parts_said_before(
    params: ModelRequestParameters, said: Sequence[tuple[InstructionPart, InstructionVisibility]]
) -> bool:
    """Whether each of `params`' instruction parts says what one in `said` did, and goes where that one went.

    Unchanged parts are where they were, so they're compared in order first, and each with every part only if not.
    """
    parts = params.instruction_parts or []
    if len(parts) == len(said) and all(_said_as(params, part, *old) for part, old in zip(parts, said)):
        return True
    return all(any(_said_as(params, part, *old) for old in said) for part in parts)


def _said_as(
    params: ModelRequestParameters, part: InstructionPart, old: InstructionPart, visibility: InstructionVisibility
) -> bool:
    """Whether instruction part `part` says what `old` did, and goes where it went, per its `visibility`."""
    return says_the_same(part, old) and params.instruction_visibility_of(part) == visibility


async def _after_model_request_held(
    capability: AbstractCapability[AgentDepsT],
    cap_ctx: RunContext[AgentDepsT],
    request_context: ModelRequestContext,
    response: ModelResponse,
) -> ModelResponse:
    """`capability`'s `after_model_request`, held to its authority when that's below `'operator'`.

    It can't replace the response, change its parts in place or skip with a response of its own, its `ModelRetry`
    feedback is its own text, and what it adds to the request's messages, the run's history objects, or to the history
    itself, `ctx.messages`, is held as if it had enqueued it.
    """
    held = _held_to_ceiling(cap_ctx, 'after_model_request')
    if held is None or type(capability).after_model_request is AbstractCapability.after_model_request:
        return await capability.after_model_request(cap_ctx, request_context=request_context, response=response)
    said = copy_said(response)
    edits = _AttemptEdits.of(cap_ctx, held, request_context)

    def hold_added() -> None:
        # Whichever way it ends: a capability that runs after it can still raise `RetryModelRequest`.
        edits.hold_added(request_context.messages)

    try:
        returned = await capability.after_model_request(cap_ctx, request_context=request_context, response=response)
    except SkipModelRequest as e:
        raise _writes_model_turn(held, 'raise `SkipModelRequest` with a response') from e
    except RetryModelRequest:
        # The next attempt starts from the request's messages as the hook left them.
        hold_added()
        raise
    except ModelRetry as e:
        # The retry keeps the request and the response in history, so it can't have changed either.
        hold_added()
        _check_handler_responses_unchanged(held, [(response, said)], 'in `after_model_request`')
        hold_feedback(e, held)
        raise
    except BaseException as error:
        # An outer `wrap_model_request` can recover from an error, and the run then keeps what the hook added.
        _hold_unwinding(hold_added, error)
        raise
    hold_added()
    # A durable hook's return comes back through its engine as a new object, so what the model reads is compared.
    if returned is not response and not says_the_same(returned, said):
        raise _writes_model_turn(held, 'return a different response from `after_model_request`')
    _check_handler_responses_unchanged(held, [(response, said)], 'in `after_model_request`')
    return returned


def _what_it_says(error: BaseException, *, copy: bool = False) -> object:
    """What an error tells the model: a skip's response, provider fields included, or a retry's feedback, or `None`."""
    if isinstance(error, SkipModelRequest):
        return copy_said(error.response) if copy else error.response
    if isinstance(error, ModelRetry):
        return error.message
    return None


def _check_handler_responses_unchanged(
    held: tuple[str, Authority],
    responses: Sequence[tuple[ModelResponse, ModelResponse]],
    where: str = 'its handler returned in `wrap_model_request`',
) -> None:
    """Raise if a capability below operator authority changed a response in place since it was copied.

    That covers its provider fields, which the next request can continue from, as well as its parts.
    """
    if any(not says_the_same(response, said) for response, said in responses):
        raise _writes_model_turn(held, f'change the response {where}')


def _hold_raised_from_error_hook(
    held: tuple[str, Authority] | None, raised: Exception, *, handed: Exception, said: object
) -> None:
    """Hold what a capability's `on_model_request_error` raised itself, rather than handed on, to its authority.

    `held` is the capability and its authority below `'operator'`, or `None` at `'operator'`, where nothing is held.
    Re-raising the error it was `handed` hands it on, unless the hook changed what it says (`said` before the hook ran).
    """
    if held is None or (raised is handed and says_the_same(_what_it_says(raised), said)):
        return
    if isinstance(raised, SkipModelRequest):
        raise _writes_model_turn(held, 'raise `SkipModelRequest` with a response') from raised
    if isinstance(raised, ModelRetry):
        hold_feedback(raised, held)


def _writes_model_turn(held: tuple[str, Authority], what: str) -> UserError:
    capability_id, ceiling = held
    return UserError(
        f'Capability {capability_id!r} has {ceiling!r} authority, so it cannot {what}, which the model reads as its '
        "own turn. Only a capability with operator authority can write the model's turns."
    )
