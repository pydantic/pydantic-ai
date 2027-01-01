from __future__ import annotations

from collections.abc import AsyncIterable, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, Self

from pydantic import ValidationError

from pydantic_ai._instructions import AgentInstructions, SourcedInstruction, normalize_instructions
from pydantic_ai._utils import aclose_all, await_maybe, replace_no_init
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import (
    AgentStreamEvent,
    Authority,
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    _lower_authority,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.network import Network
from pydantic_ai.tools import (
    AgentDepsT,
    AgentNativeTool,
    DeferredToolRequests,
    DeferredToolResults,
    RunContext,
    ToolDefinition,
)
from pydantic_ai.toolsets import AbstractToolset, AgentToolset
from pydantic_ai.toolsets._definition_authority import GateWording
from pydantic_ai.workspaces import Workspace, WorkspaceBackend, WorkspaceRef

from ._on_event import collect_on_event_methods, marked_listens_to
from ._ordering import collect_leaves
from .abstract import (
    AbstractCapability,
    AgentModel,
    AgentNode,
    CapabilityDescription,
    DurableTraits,
    NodeResult,
    RawOutput,
    RawToolArgs,
    ValidatedToolArgs,
    WrapModelRequestHandler,
    WrapNodeRunHandler,
    WrapOutputProcessHandler,
    WrapOutputValidateHandler,
    WrapRunHandler,
    WrapToolExecuteHandler,
    WrapToolValidateHandler,
    _HeldHook,  # pyright: ignore[reportPrivateUsage]
    _LoweredInstructionSource,  # pyright: ignore[reportPrivateUsage]
    _RunIdInputsFactory,  # pyright: ignore[reportPrivateUsage]
    _state_context,  # pyright: ignore[reportPrivateUsage]
    _StateSource,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from pydantic_ai._instrumentation import _CapabilityTelemetryRecord  # pyright: ignore[reportPrivateUsage]
    from pydantic_ai.agent.abstract import AbstractAgent, AgentModelSettings
    from pydantic_ai.capabilities.compaction import CompactionRequest, CompactionResult
    from pydantic_ai.durable_exec import DurabilityEngineSpec
    from pydantic_ai.models import KnownModelName, Model, ModelRequestContext, ModelResolutionContext
    from pydantic_ai.output import OutputContext
    from pydantic_ai.run import AgentRunResult
    from pydantic_ai.settings import ModelSettings


def _registers_children(wrapped: AbstractCapability[Any], collected: Sequence[AbstractCapability[Any]]) -> bool:
    """Whether `collected` -- what `wrapped.apply` yielded -- is more than `wrapped` itself."""
    return len(collected) != 1 or collected[0] is not wrapped


@dataclass
class WrapperCapability(AbstractCapability[AgentDepsT]):
    """A capability that wraps another capability and delegates all methods.

    Analogous to [`WrapperToolset`][pydantic_ai.toolsets.WrapperToolset] for toolsets.
    Subclass and override specific methods to modify behavior while delegating the rest.

    When the wrapped capability returns a fresh instance from
    [`for_agent`][pydantic_ai.capabilities.AbstractCapability.for_agent] or
    [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run], the wrapper is rebound
    as a shallow copy holding the new `wrapped`: subclass state is carried over verbatim and
    `__init__`/`__post_init__` are not re-run. Compute values derived from `wrapped` on
    access (e.g. via a property) rather than caching them at construction, so they can't go
    stale across a rebind.
    """

    wrapped: AbstractCapability[AgentDepsT]

    _adopted_wrapped_id = False
    """Whether the `id` came from `wrapped` rather than being given to this wrapper.

    Not a dataclass field, so it isn't part of the constructor, comparison or spec; set when the
    identity is adopted and carried over verbatim on a rebind.
    """

    def __post_init__(self) -> None:
        self.__adopt_wrapped_identity()

    # Name-mangled deliberately: this upholds a base-class invariant on rebinds, so a
    # subclass attribute of the same name must not be able to override it.
    def __readopt_wrapped_identity(self) -> None:
        # An adopted `id` belongs to the instance it was adopted from. The new wrapped capability
        # can be a container holding that instance, which keeps the `id` itself, so adopt afresh.
        if self._adopted_wrapped_id:
            self.id = None
            self._adopted_wrapped_id = False
        self.__adopt_wrapped_identity()

    def __adopt_wrapped_identity(self) -> None:
        # A wrapper is transparent by default: with no explicit `id` of its own, it adopts
        # the wrapped capability's `id` and `defer_loading`. This is what lets a wrapper sit
        # over a deferred capability without losing its deferral or its place in the load
        # catalog. `for_agent`/`for_run` re-run this on the rebound copy, so it re-resolves
        # against the new wrapped instance — e.g. one a `DynamicCapability` produced at run
        # time, whose `id` only becomes known once the factory has run.
        if self.id is None:
            self._adopted_wrapped_id = True
            self.id = self.wrapped.id
            self.defer_loading = self.wrapped.defer_loading
        elif self.wrapped.defer_loading is True:
            # An `id` of its own makes the wrapper its own capability, but its tools are still the
            # wrapped capability's, so it carries the deferral over rather than revealing them early.
            self.defer_loading = True

    def _derived_id_source(self) -> str | None:
        # A wrapper that adopted the wrapped capability's `id` is that capability under the same
        # name, so it derived the id from the same source. One given an `id` chose it, even an id
        # that happens to equal the wrapped capability's.
        return self.wrapped._derived_id_source() if self._adopted_wrapped_id else None

    def _id_is_content(self) -> bool:
        # Likewise, an adopted `id` is content when the wrapped capability's is.
        return self._adopted_wrapped_id and self.wrapped._id_is_content()

    def _telemetry_record(self, *, include_content: bool) -> _CapabilityTelemetryRecord:
        return self.wrapped._telemetry_record(include_content=include_content)

    def apply(self, visitor: Callable[[AbstractCapability[AgentDepsT]], None]) -> None:
        visitor(self)
        # Collected once and replayed rather than walking the subtree twice: two walks per level
        # turns a chain of `n` wrappers into `2**n` traversals, so a stack of `prefix_tools()`
        # calls stops resolving in any reasonable time. One walk per level keeps the cost of the
        # chain linear in its depth.
        wrapped_capabilities: list[AbstractCapability[AgentDepsT]] = []
        self.wrapped.apply(wrapped_capabilities.append)
        if _registers_children(self.wrapped, wrapped_capabilities):
            for capability in wrapped_capabilities:
                if not self._stands_in_for(capability):
                    visitor(capability)

    def visit_and_replace(
        self, visitor: Callable[[AbstractCapability[AgentDepsT]], AbstractCapability[AgentDepsT] | None]
    ) -> AbstractCapability[AgentDepsT] | None:
        """Visit the wrapper first; a replaced or removed wrapper takes its subtree with it.

        When the wrapper survives, the visit descends into `wrapped` and this wrapper is rebuilt
        around whatever remains; see
        [`AbstractCapability.visit_and_replace`][pydantic_ai.capabilities.AbstractCapability.visit_and_replace]
        for the tree-walking contract.
        """
        replacement = visitor(self)
        if replacement is not self:
            # The wrapper is what's registered for the subtree, so replacing or removing it takes
            # the subtree with it — visiting children the caller just discarded would be pointless.
            return replacement
        # A wrapper over a leaf capability is the registered proxy for that leaf: if the wrapped
        # subtree registers nothing of its own, there is nothing beneath this wrapper to visit.
        wrapped_capabilities: list[AbstractCapability[AgentDepsT]] = []
        self.wrapped.apply(wrapped_capabilities.append)
        if not _registers_children(self.wrapped, wrapped_capabilities):
            return self
        new_wrapped = self.wrapped.visit_and_replace(
            lambda capability: capability if self._stands_in_for(capability) else visitor(capability)
        )
        if new_wrapped is None:
            # `wrapped` is required, and a wrapper whose subtree is gone has nothing left to modify.
            return None
        if new_wrapped is self.wrapped:
            return self
        new_self = replace_no_init(self, wrapped=new_wrapped)
        new_self.__adopt_wrapped_identity()
        return new_self

    def _stands_in_for(self, capability: AbstractCapability[AgentDepsT]) -> bool:
        """Whether `capability` is the wrapped capability registering itself under this wrapper's own `id`.

        A deferred group (see `CombinedCapability`) is registered itself, and the wrapper over it is
        deferred too, whether it adopted the group's `id` or carried its deferral over to its own, so
        only the wrapper is registered for the pair.
        """
        return capability is self.wrapped and capability.defer_loading is True and self.defer_loading is True

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None

    def get_description(self) -> CapabilityDescription[AgentDepsT] | None:
        return self.description if self.description is not None else self.wrapped.get_description()

    @property
    def _has_wrap_node_run(self) -> bool:
        return type(self).wrap_node_run is not WrapperCapability.wrap_node_run or self.wrapped._has_wrap_node_run

    @property
    def _has_on_node_run_error(self) -> bool:
        return (
            type(self).on_node_run_error is not WrapperCapability.on_node_run_error
            or self.wrapped._has_on_node_run_error
        )

    @property
    def _has_wrap_model_request(self) -> bool:
        return (
            type(self).wrap_model_request is not WrapperCapability.wrap_model_request
            or self.wrapped._has_wrap_model_request
        )

    @property
    def _has_on_model_request_error(self) -> bool:
        return (
            type(self).on_model_request_error is not WrapperCapability.on_model_request_error
            or self.wrapped._has_on_model_request_error
        )

    def _handles_model_request_error(self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext) -> bool:
        if type(self).on_model_request_error is not WrapperCapability.on_model_request_error:
            return True
        return self.wrapped._handles_model_request_error(ctx, request_context)

    @property
    def _has_prepare_model_request(self) -> bool:
        return (
            type(self).prepare_model_request is not WrapperCapability.prepare_model_request
            or self.wrapped._has_prepare_model_request
        )

    @property
    def _has_process_history(self) -> bool:
        return type(self).process_history is not WrapperCapability.process_history or self.wrapped._has_process_history

    @property
    def _has_after_model_request(self) -> bool:
        return (
            type(self).after_model_request is not WrapperCapability.after_model_request
            or self.wrapped._has_after_model_request
        )

    @property
    def _screens_request_input(self) -> bool:
        return self.wrapped._screens_request_input

    @property
    def _has_compact_history(self) -> bool:
        return type(self).compact_history is not WrapperCapability.compact_history or self.wrapped._has_compact_history

    def _handles_compact_history(self, ctx: RunContext[AgentDepsT]) -> bool:
        if type(self).compact_history is not WrapperCapability.compact_history:
            return True
        return self.wrapped._handles_compact_history(ctx)

    def _handles_deferred_tool_calls(self, ctx: RunContext[AgentDepsT]) -> bool:
        overridden = type(self).handle_deferred_tool_calls is not WrapperCapability.handle_deferred_tool_calls
        return overridden or self.wrapped._handles_deferred_tool_calls(ctx)

    async def _hands_streamed_deferred_calls_to_handlers(self, ctx: RunContext[AgentDepsT]) -> bool:
        return await self.wrapped._hands_streamed_deferred_calls_to_handlers(ctx)

    async def _refuses_calls_to_withdrawn_tools(self, ctx: RunContext[AgentDepsT]) -> bool:
        return await self.wrapped._refuses_calls_to_withdrawn_tools(ctx)

    async def _refuses_output_while_pending(self, ctx: RunContext[AgentDepsT]) -> bool:
        return await self.wrapped._refuses_output_while_pending(ctx)

    @property
    def has_wrap_run_event_stream(self) -> bool:
        return (
            type(self).wrap_run_event_stream is not WrapperCapability.wrap_run_event_stream
            or self.wrapped.has_wrap_run_event_stream
        )

    @property
    def has_on_event(self) -> bool:
        return (
            type(self).on_event is not WrapperCapability.on_event
            or bool(collect_on_event_methods(type(self)))
            or self.wrapped.has_on_event
        )

    def listens_to(self, event: AgentStreamEvent) -> bool:
        return (
            type(self).on_event is not WrapperCapability.on_event
            or marked_listens_to(type(self), event)
            or self.wrapped.listens_to(event)
        )

    @property
    def _emits_app_events(self) -> bool:
        # The `RunContext.emit` gate must see through wrappers: wrapping an app-facing
        # `Hooks`/`ProcessEventStream` must not revoke its user callbacks' permission to emit
        # `CustomEvent`s.
        return self.wrapped._emits_app_events

    def _runs_app_callbacks(self, hook: _HeldHook) -> bool:
        # Only a hook the wrapper hands on runs the application's functions: an override of its own is its code, held to
        # its authority, even around `Hooks`.
        return getattr(type(self), hook) is getattr(WrapperCapability, hook) and self.wrapped._runs_app_callbacks(hook)

    @property
    def _effective_authority(self) -> Authority:
        # What the wrapped capability enqueues may reach `RunContext.enqueue` through the wrapper, so the wrapper
        # carries the lower of its own authority and the wrapped one's: wrapping never raises a capability's authority.
        return _lower_authority(super()._effective_authority, self.wrapped._effective_authority)

    def with_authority(self, authority: Authority) -> Self:
        """Return a copy whose wrapped capability, and so everything it holds and enqueues, carries no more than `authority`.

        The wrapper delegates to `wrapped`, and a container it wraps dispatches each of its children on its own, so the
        ceiling is set on the whole subtree as well as on the wrapper. Each keeps the lower of its own authority and
        `authority`.
        """
        return replace_no_init(super().with_authority(authority), wrapped=self.wrapped.with_authority(authority))

    def for_agent(self, agent: AbstractAgent[AgentDepsT, Any]) -> AbstractCapability[AgentDepsT]:
        new_wrapped = self.wrapped._keep_authority(self.wrapped.for_agent(agent))
        if new_wrapped is self.wrapped:
            return self
        new_self = replace_no_init(self, wrapped=new_wrapped)
        new_self.__readopt_wrapped_identity()
        return new_self

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        # When the run knows the wrapped capability only as this wrapper, its `for_run` runs as the wrapper's code, as
        # its hooks do.
        new_wrapped = await self.wrapped._for_run_keeping_authority(ctx, attribute=self._registers_wrapped())
        if new_wrapped is self.wrapped:
            return self
        new_self = replace_no_init(self, wrapped=new_wrapped)
        new_self.__readopt_wrapped_identity()
        return new_self

    def _prepare_run_context(self, ctx: RunContext[AgentDepsT]) -> None:
        self.wrapped._prepare_run_context(ctx)

    def _gate_wording(self) -> GateWording:
        # The gate tool is the wrapped capability's: `PrefixTools` around an `MCP` still offers an MCP server's tools.
        return self.wrapped._gate_wording()

    def _prepare_event_dispatch(self, ctx: RunContext[AgentDepsT], event: AgentStreamEvent) -> None:
        self.wrapped._prepare_event_dispatch(ctx, event)

    def _validate_runtime_capabilities(
        self, ctx: RunContext[AgentDepsT], capabilities: Sequence[AbstractCapability[AgentDepsT]]
    ) -> None:
        self.wrapped._validate_runtime_capabilities(ctx, capabilities)

    def _validate_override_capabilities(self, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> None:
        self.wrapped._validate_override_capabilities(capabilities)

    def durable_unsupported_reason(self, spec: DurabilityEngineSpec) -> str | None:
        return self.wrapped.durable_unsupported_reason(spec)

    def _durable_container_spec(self) -> DurabilityEngineSpec | None:
        return self.wrapped._durable_container_spec()

    def _needs_replay_patch(self, ctx: RunContext[AgentDepsT], patch_id: str) -> bool:
        return self.wrapped._needs_replay_patch(ctx, patch_id)

    def durable_traits(self) -> DurableTraits:
        # `safe_at_runtime` covers what the wrapper itself contributes, so a wrapper that is safe overrides this.
        return replace(self.wrapped.durable_traits(), safe_at_runtime=False)

    # --- Get methods ---

    def is_bundled_default(self) -> bool:
        return self.wrapped.is_bundled_default()

    def get_instructions(self) -> AgentInstructions[AgentDepsT] | None:
        return self.wrapped.get_instructions()

    def get_state(self, ctx: RunContext[AgentDepsT]) -> Mapping[str, Any] | None | Awaitable[Mapping[str, Any] | None]:
        return self.wrapped.get_state(_state_context(ctx, self.wrapped))

    async def _collect_state(self, ctx: RunContext[AgentDepsT]) -> list[_StateSource[AgentDepsT]]:
        # A subclass that overrides `get_state` decides what the wrapper says. Otherwise the wrapped tree's state passes
        # through, at no more authority than the wrapper has, as does what its `get_state` enqueues. A wrapper that
        # defers loading keeps the wrapped tree's state back until it's loaded.
        if not self._states_now(ctx):
            return []
        if type(self).get_state is not WrapperCapability.get_state:
            # What it says can be the wrapped tree's state, so it's stated at no more authority than any capability in
            # that tree has, as a container's override is.
            state = await await_maybe(self.get_state(_state_context(ctx, self)))
            return [_StateSource(self, state or {}, self._state_authority)]
        return [
            replace(source, authority=_lower_authority(source.authority, self._effective_authority))
            for source in await self.wrapped._collect_state(_state_context(ctx, self))
        ]

    @property
    def _state_authority(self) -> Authority:
        authority = self._effective_authority
        for leaf in collect_leaves(self.wrapped):
            authority = _lower_authority(authority, leaf._state_authority)
        return authority

    def _collect_instructions(self) -> list[SourcedInstruction[AgentDepsT]]:
        if type(self).get_instructions is not WrapperCapability.get_instructions:
            relayed = self.wrapped._collect_instructions()
            collected = self._attribute_container_instructions(normalize_instructions(self.get_instructions()), relayed)
        else:
            # Pass through the wrapped capability's own attribution: a wrapper adopts the id of the
            # capability it wraps, but a wrapper over a container has none to adopt and would
            # otherwise flatten every leaf's contribution into one unaddressable part.
            collected = self.wrapped._collect_instructions()
        if self._registers_wrapped():
            return collected
        # The run knows the wrapped capability only as this wrapper, so its instruction functions run as the wrapper's
        # code, as its hooks do. Only the context they get changes: their parts keep the wrapped capability's ids.
        return [replace(sourced, owner=self) if sourced.owner is self.wrapped else sourced for sourced in collected]

    def _registers_wrapped(self) -> bool:
        """Whether the run registers `wrapped` in `capabilities` itself, rather than only as this wrapper."""
        registered: list[AbstractCapability[AgentDepsT]] = []
        self.apply(registered.append)
        return any(capability is self.wrapped for capability in registered)

    def _lowered_instruction_sources(
        self, *, wrappers_relay: bool = True
    ) -> list[_LoweredInstructionSource[AgentDepsT]]:
        # A wrapper passes its wrapped capability's instructions along, so any below operator authority are the wrapped
        # tree's. Below operator itself, the wrapper states what it relays and the toolsets it owns as its own block,
        # which stands in for the wrapped capability's; the wrapped tree's other lowered capabilities, such as a
        # container's children, which the relay leaves out, each state their own. One that took `get_instructions` over
        # decides what they say instead, but not what their toolsets say, which is still stated.
        if not wrappers_relay and (
            self.defer_loading is True or (self._authority_ceiling is None and self._effective_authority != 'operator')
        ):
            # Before it relayed them, a wrapper below operator authority stated only its own block, and a deferred one
            # nothing, not even once loaded and whatever lowered it, so a run recorded then left out what the wrapped
            # tree's lowered capabilities say, and replays that way.
            return super()._lowered_instruction_sources()
        sources = [
            source
            for source in self.wrapped._lowered_instruction_sources(wrappers_relay=wrappers_relay)
            if source.capability is not self.wrapped
        ]
        if type(self).get_instructions is not WrapperCapability.get_instructions:
            sources = self._replace_lowered_instructions(sources)
        sources = [*super()._lowered_instruction_sources(), *sources]
        if self.defer_loading is True:
            # Like a deferred group's members, the wrapped tree's lowered capabilities stay classified as lowered, so
            # loading the wrapper never promotes their text to its authority, but each states its block only once
            # the wrapper is loaded.
            return [replace(source, gate=self) for source in sources]
        return sources

    def get_model_settings(self) -> AgentModelSettings[AgentDepsT] | None:
        return self.wrapped.get_model_settings()

    def get_model(self) -> AgentModel[AgentDepsT] | None:
        return self.wrapped.get_model()

    @property
    def _can_supply_model(self) -> bool:
        return type(self).get_model is not WrapperCapability.get_model or self.wrapped._can_supply_model

    def _model_is_default(self) -> bool:
        # A subclass that supplies its own model makes a selection of its own, not a stand-in.
        return type(self).get_model is WrapperCapability.get_model and self.wrapped._model_is_default()

    @property
    def has_resolve_model_id(self) -> bool:
        return (
            type(self).resolve_model_id is not WrapperCapability.resolve_model_id or self.wrapped.has_resolve_model_id
        )

    async def resolve_model_id(
        self,
        ctx: ModelResolutionContext[AgentDepsT],
        *,
        model_id: KnownModelName | str,
    ) -> Model | None:
        return await self.wrapped.resolve_model_id(ctx, model_id=model_id)

    async def resolve_model_settings(
        self,
        ctx: ModelResolutionContext[AgentDepsT],
        *,
        model: Model,
    ) -> ModelSettings | None:
        return await self.wrapped.resolve_model_settings(ctx, model=model)

    def get_toolset(self) -> AgentToolset[AgentDepsT] | None:
        return self.wrapped.get_toolset()

    def get_native_tools(self) -> Sequence[AgentNativeTool[AgentDepsT]]:
        return self.wrapped.get_native_tools()

    def get_wrapper_toolset(self, toolset: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        return self.wrapped.get_wrapper_toolset(toolset)

    def get_wrapper_model(self, model: Model) -> Model | None:
        return self.wrapped.get_wrapper_model(model)

    @property
    def _can_wrap_model(self) -> bool:
        return type(self).get_wrapper_model is not WrapperCapability.get_wrapper_model or self.wrapped._can_wrap_model

    @property
    def _can_wrap_toolset(self) -> bool:
        return (
            type(self).get_wrapper_toolset is not WrapperCapability.get_wrapper_toolset
            or self.wrapped._can_wrap_toolset
        )

    @property
    def _wrapper_toolset_only_relocates_tools(self) -> bool:
        # A wrapper of its own may restrict tools, whatever the capability it wraps declares.
        return (
            type(self).get_wrapper_toolset is WrapperCapability.get_wrapper_toolset
            and self.wrapped._wrapper_toolset_only_relocates_tools
        )

    @property
    def _moves_tools_behind_its_own(self) -> bool:
        # A wrapper capability, like `prefix_tools()`, stands in for the capability it wraps in the run's tree.
        return self.wrapped._moves_tools_behind_its_own

    def _realtime_uncalled_hooks(self) -> tuple[str, ...]:
        # Every hook here delegates to `wrapped`, which the session asks for itself.
        return self._realtime_uncalled_hooks_overriding(WrapperCapability)

    @property
    def _has_get_workspace(self) -> bool:
        return type(self).get_workspace is not WrapperCapability.get_workspace or self.wrapped._has_get_workspace

    @property
    def _has_configure_network(self) -> bool:
        return (
            type(self)._configure_network is not WrapperCapability._configure_network
            or self.wrapped._has_configure_network
        )

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        return self.wrapped.get_workspace(ctx, ref=ref)

    def _prepare_workspace(self, ctx: RunContext[AgentDepsT], workspace: Workspace, *, explicit: bool) -> Workspace:
        return self.wrapped._prepare_workspace(ctx, workspace, explicit=explicit)

    def _configure_network(self, ctx: RunContext[AgentDepsT], network: Network) -> Network:
        return self.wrapped._configure_network(ctx, network)

    def get_default_run_id(self) -> str | None:
        return self.wrapped.get_default_run_id()

    async def _get_default_run_id_for_inputs(self, get_inputs: _RunIdInputsFactory) -> str | None:
        if type(self).get_default_run_id is not WrapperCapability.get_default_run_id:
            return self.get_default_run_id()
        return await self.wrapped._get_default_run_id_for_inputs(get_inputs)

    def get_default_conversation_id(self, run_id: str) -> str | None:
        return self.wrapped.get_default_conversation_id(run_id)

    def get_run_clock(self) -> Callable[[], datetime] | None:
        return self.wrapped.get_run_clock()

    async def get_run_start_time(self, run_id: str) -> datetime | None:
        return await self.wrapped.get_run_start_time(run_id)

    async def prepare_tools(
        self,
        ctx: RunContext[AgentDepsT],
        tool_defs: list[ToolDefinition],
    ) -> list[ToolDefinition]:
        return await self.wrapped.prepare_tools(ctx, tool_defs)

    async def prepare_output_tools(
        self,
        ctx: RunContext[AgentDepsT],
        tool_defs: list[ToolDefinition],
    ) -> list[ToolDefinition]:
        return await self.wrapped.prepare_output_tools(ctx, tool_defs)

    # --- Run lifecycle hooks ---

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        await self.wrapped.before_run(ctx)

    async def on_activate(self, ctx: RunContext[AgentDepsT]) -> None:
        await self.wrapped.on_activate(ctx)

    async def on_deactivate(self, ctx: RunContext[AgentDepsT]) -> None:
        await self.wrapped.on_deactivate(ctx)

    async def after_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        result: AgentRunResult[Any],
    ) -> AgentRunResult[Any]:
        return await self.wrapped.after_run(ctx, result=result)

    async def wrap_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        handler: WrapRunHandler,
    ) -> AgentRunResult[Any]:
        return await self.wrapped.wrap_run(ctx, handler=handler)

    async def on_run_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        error: BaseException,
    ) -> AgentRunResult[Any]:
        return await self.wrapped.on_run_error(ctx, error=error)

    # --- Node run lifecycle hooks ---

    async def before_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: AgentNode[AgentDepsT],
    ) -> AgentNode[AgentDepsT]:
        return await self.wrapped.before_node_run(ctx, node=node)

    async def after_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: AgentNode[AgentDepsT],
        result: NodeResult[AgentDepsT],
    ) -> NodeResult[AgentDepsT]:
        return await self.wrapped.after_node_run(ctx, node=node, result=result)

    async def wrap_node_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: AgentNode[AgentDepsT],
        handler: WrapNodeRunHandler[AgentDepsT],
    ) -> NodeResult[AgentDepsT]:
        return await self.wrapped.wrap_node_run(ctx, node=node, handler=handler)

    async def on_node_run_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        node: AgentNode[AgentDepsT],
        error: Exception,
    ) -> NodeResult[AgentDepsT]:
        return await self.wrapped.on_node_run_error(ctx, node=node, error=error)

    # --- Event hooks ---

    async def on_event(self, ctx: RunContext[AgentDepsT], *, event: AgentStreamEvent) -> None:
        await super().on_event(ctx, event=event)
        if self.wrapped.listens_to(event):
            await self.wrapped.on_event(ctx, event=event)

    async def wrap_run_event_stream(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        stream: AsyncIterable[AgentStreamEvent],
    ) -> AsyncIterable[AgentStreamEvent]:
        wrapped_stream = self.wrapped.wrap_run_event_stream(ctx, stream=stream)
        try:
            async for event in wrapped_stream:
                yield event
        finally:
            await aclose_all((wrapped_stream, stream))

    # --- Model request lifecycle hooks ---

    async def process_history(self, ctx: RunContext[AgentDepsT], messages: list[ModelMessage]) -> list[ModelMessage]:
        return await self.wrapped.process_history(ctx, messages)

    async def _process_history_step(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if type(self).process_history is WrapperCapability.process_history:
            # The wrapped capability's step runs here, so a wrapper that overrides only `before_model_request`
            # leaves its history processing where it is.
            return await self.wrapped._process_history_step(ctx, request_context)
        # A wrapper that processes the history itself runs its own `process_history`.
        return await super()._process_history_step(ctx, request_context)

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        return await self.wrapped.before_model_request(ctx, request_context)

    async def prepare_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        return await self.wrapped.prepare_model_request(ctx, request_context)

    async def after_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        return await self.wrapped.after_model_request(ctx, request_context=request_context, response=response)

    async def wrap_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        handler: WrapModelRequestHandler,
    ) -> ModelResponse:
        return await self.wrapped.wrap_model_request(ctx, request_context=request_context, handler=handler)

    async def compact_history(self, ctx: RunContext[AgentDepsT], request: CompactionRequest) -> CompactionResult | None:
        return await self.wrapped.compact_history(ctx, request)

    async def on_model_request_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        error: Exception,
    ) -> ModelResponse:
        return await self.wrapped.on_model_request_error(ctx, request_context=request_context, error=error)

    # --- Tool validate lifecycle hooks ---

    async def before_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
    ) -> RawToolArgs:
        return await self.wrapped.before_tool_validate(ctx, call=call, tool_def=tool_def, args=args)

    async def after_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        return await self.wrapped.after_tool_validate(ctx, call=call, tool_def=tool_def, args=args)

    async def wrap_tool_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
        handler: WrapToolValidateHandler,
    ) -> ValidatedToolArgs:
        return await self.wrapped.wrap_tool_validate(ctx, call=call, tool_def=tool_def, args=args, handler=handler)

    async def on_tool_validate_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
        error: ValidationError | ModelRetry,
    ) -> ValidatedToolArgs:
        return await self.wrapped.on_tool_validate_error(ctx, call=call, tool_def=tool_def, args=args, error=error)

    # --- Tool execute lifecycle hooks ---

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        return await self.wrapped.before_tool_execute(ctx, call=call, tool_def=tool_def, args=args)

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        return await self.wrapped.after_tool_execute(ctx, call=call, tool_def=tool_def, args=args, result=result)

    async def wrap_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        return await self.wrapped.wrap_tool_execute(ctx, call=call, tool_def=tool_def, args=args, handler=handler)

    async def on_tool_execute_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> Any:
        return await self.wrapped.on_tool_execute_error(ctx, call=call, tool_def=tool_def, args=args, error=error)

    # --- Output validate lifecycle hooks ---

    async def before_output_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: RawOutput,
    ) -> RawOutput:
        return await self.wrapped.before_output_validate(ctx, output_context=output_context, output=output)

    async def after_output_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
    ) -> Any:
        return await self.wrapped.after_output_validate(ctx, output_context=output_context, output=output)

    async def wrap_output_validate(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: RawOutput,
        handler: WrapOutputValidateHandler,
    ) -> Any:
        return await self.wrapped.wrap_output_validate(
            ctx, output_context=output_context, output=output, handler=handler
        )

    async def on_output_validate_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: RawOutput,
        error: ValidationError | ModelRetry,
    ) -> Any:
        return await self.wrapped.on_output_validate_error(
            ctx, output_context=output_context, output=output, error=error
        )

    # --- Output process lifecycle hooks ---

    async def before_output_process(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
    ) -> Any:
        return await self.wrapped.before_output_process(ctx, output_context=output_context, output=output)

    async def after_output_process(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
    ) -> Any:
        return await self.wrapped.after_output_process(ctx, output_context=output_context, output=output)

    async def wrap_output_process(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
        handler: WrapOutputProcessHandler,
    ) -> Any:
        return await self.wrapped.wrap_output_process(
            ctx, output_context=output_context, output=output, handler=handler
        )

    async def on_output_process_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
        error: Exception,
    ) -> Any:
        return await self.wrapped.on_output_process_error(
            ctx, output_context=output_context, output=output, error=error
        )

    async def handle_deferred_tool_calls(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        requests: DeferredToolRequests,
    ) -> DeferredToolResults | None:
        return await self.wrapped.handle_deferred_tool_calls(ctx, requests=requests)
