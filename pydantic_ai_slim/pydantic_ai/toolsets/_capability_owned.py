from __future__ import annotations

import sys
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Generic, Self

import anyio

from .._capability_code import UnownedCapabilityId, capability_code, operator_scope
from .._run_context import AgentDepsT, RunContext, running_capability_code
from ..messages import InstructionPart
from ._definition_authority import DefinitionAuthorityToolset
from ._definition_gate import _gets_gate  # pyright: ignore[reportPrivateUsage]
from ._instruction_collection import InstructionContribution
from .abstract import AbstractToolset, ToolsetTool
from .combined import CombinedToolset
from .external import TOOL_SCHEMA_VALIDATOR
from .wrapper import WrapperToolset

if TYPE_CHECKING:
    from ..capabilities import AbstractCapability
    from ..tools import ToolDefinition


@dataclass(eq=False)
class _ActivationGate(Generic[AgentDepsT]):
    """The run's state for a deferred capability's toolset: whether it has been entered, and the toolset that was.

    Shared by every copy of the `CapabilityOwnedToolset` the run makes, so that stepping the run's toolset tree
    never loses track of what was entered.
    """

    tool_names: list[str] = field(default_factory=list[str])
    lock: anyio.Lock = field(default_factory=anyio.Lock)
    entered: AbstractToolset[AgentDepsT] | None = None
    """The toolset that was entered, which is what exits."""
    toolset: AbstractToolset[AgentDepsT] | None = None
    """The entered toolset as the latest step left it, `None` until the capability is activated."""


@dataclass
class CapabilityOwnedToolset(WrapperToolset[AgentDepsT]):
    """Binds a contributed toolset to the capability that owns it.

    For a deferred capability, the toolset waits for the capability to be active: until then it isn't entered and its
    tools aren't offered (a toolset that lists without entering, like a `FunctionToolset`, is still listed each step for
    its tool kinds, see `_unloaded_tool_kinds`), so a capability that's never loaded costs nothing, and one that can't
    be set up (an MCP server that is down) can't fail a run that never loads it. The toolset is entered once, when the
    capability first becomes active: inside the `load_capability` call, or at the step a load from code, or a load in
    the run's history, makes it active. It stays entered, and exits with the run.
    """

    _telemetry_internal = True

    capability: AbstractCapability[AgentDepsT]
    member_index: int = field(default=0, repr=False)

    _gate: _ActivationGate[AgentDepsT] | None = field(default=None, repr=False, compare=False)
    """The run's state for a deferred capability's toolset, set by `for_run`."""

    # Packaging only: the toolset it wraps is judged on its own.
    _executes_tools = False

    # The contributed toolset is the capability's code: a factory or hook in it that enqueues is held to the
    # capability's authority, as its tools are through the `capability_id` stamped on their definitions.

    @property
    def live(self) -> AbstractToolset[AgentDepsT]:
        """The toolset that lists and runs tools: the one entered at activation if there is one, else `wrapped`."""
        gate = self._gate
        return gate.toolset if gate is not None and gate.toolset is not None else self.wrapped

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        if self.capability.defer_loading is not True:
            attributed = ctx._attributed_to(self.capability)  # pyright: ignore[reportPrivateUsage]
            with running_capability_code(attributed):
                return await super().for_run(attributed)
        # Prepared at activation instead, so a factory in it doesn't run for a capability that never loads.
        return replace(self, _gate=_ActivationGate())

    async def for_run_step(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        gate = self._gate
        attributed = ctx._attributed_to(self.capability)  # pyright: ignore[reportPrivateUsage]
        if gate is None:
            with running_capability_code(attributed):
                return await super().for_run_step(attributed)
        if self._is_active(ctx) and not await self._activate(ctx):
            assert gate.toolset is not None
            with running_capability_code(attributed):
                gate.toolset = await gate.toolset.for_run_step(attributed)
        return self

    async def __aenter__(self) -> Self:
        # A deferred capability's toolset is entered at activation, never here: not at the start of a run, and not by
        # `async with agent` either.
        if self.capability.defer_loading is not True:
            await super().__aenter__()
        return self

    async def __aexit__(self, *args: Any) -> bool | None:
        gate = self._gate
        if self.capability.defer_loading is not True:
            return await super().__aexit__(*args)
        if gate is None:
            return None
        entered, gate.entered, gate.toolset = gate.entered, None, None
        return await entered.__aexit__(*args) if entered is not None else None

    def _is_active(self, ctx: RunContext[AgentDepsT]) -> bool:
        # The ids dispatch authorizes from, so a load the provider saw but a conservative window dropped counts.
        return resolve_capability_id(ctx, self.capability) in ctx._dispatch_active_capability_ids  # pyright: ignore[reportPrivateUsage]

    async def _activate(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Prepare and enter the toolset if it hasn't been, returning whether this call did.

        Under a lock, so parallel callers connect once. A toolset that fails to enter or prepare is left unentered
        and the capability inactive, so the next attempt starts over.
        """
        gate = self._gate
        assert gate is not None
        async with gate.lock:
            if gate.toolset is not None:
                return False
            attributed = ctx._attributed_to(self.capability)  # pyright: ignore[reportPrivateUsage]
            with running_capability_code(attributed):
                toolset = await self.wrapped.for_run(attributed)
            # Entered as the framework's code, as a toolset that isn't deferred is: a task it starts to serve the
            # connection, like an MCP session's, isn't the capability's code.
            with operator_scope():
                await toolset.__aenter__()
            try:
                with running_capability_code(attributed):
                    gate.toolset = await toolset.for_run_step(attributed)
            except BaseException:
                await toolset.__aexit__(*sys.exc_info())
                raise
            gate.entered = toolset
            return True

    async def deactivate(self) -> None:
        """Exit the toolset entered at activation, if any, leaving the capability as if it had never been active."""
        await self.__aexit__(None, None, None)

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        if self._gate is not None:
            if not self._is_active(ctx):
                # Reconstruct the last offered definitions without activating an unloaded capability.
                if not self._was_unloaded(ctx):
                    return {}
                if self._gate.toolset is None and not self._lists_without_entering_any():
                    return self._stored_tools(ctx)
                return await self.list_tools(ctx)
            await self._activate(ctx)
        return await self.list_tools(ctx)

    def _stored_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        """The definitions the unload stored for a toolset that has to be entered to list them, which it isn't.

        Calls to them are refused before they reach the toolset, so they only need a definition.
        """
        from .._deferred_capabilities import code_unloaded_prepared_tools, stored_tool_definitions

        record = code_unloaded_prepared_tools(ctx.messages).get(resolve_capability_id(ctx, self.capability))
        if record is None:
            return {}
        tool_defs = stored_tool_definitions(record)
        if record.member_tools:
            names = record.member_tools[self.member_index : self.member_index + 1]
            tool_defs = [tool for tool in tool_defs or () if names and tool.name in names[0]]
        return {
            tool_def.name: ToolsetTool(
                toolset=self,
                tool_def=tool_def,
                # The run's tool-retry default, which a refusal of the tool counts against like a refusal of an unknown one.
                max_retries=ctx.max_retries,
                args_validator=TOOL_SCHEMA_VALIDATOR,
            )
            for tool_def in tool_defs or ()
        }

    def _was_unloaded(self, ctx: RunContext[AgentDepsT]) -> bool:
        from .._deferred_capabilities import context_code_unloaded_capability_ids

        return resolve_capability_id(ctx, self.capability) in context_code_unloaded_capability_ids(ctx)

    async def _unloaded_tool_kinds(self, ctx: RunContext[AgentDepsT]) -> list[str]:
        """The kinds of the tools this deferred capability will offer once loaded, if they're known without entering.

        These only let `unless_tool_kind` see what a load will bring, so a tool that a deferred tool supersedes
        isn't offered meanwhile. They aren't tools: nothing is listed, revealed or callable before the load.
        An MCP server or dynamic toolset can't list without being entered, so it contributes none.
        """
        # After a code unload, get_tools already supplies the kinds alongside the frozen definitions.
        if (
            self._gate is None
            or self._is_active(ctx)
            or self._was_unloaded(ctx)
            or not self._leaves_list_without_entering()
        ):
            return []
        tools = await self.list_tools(ctx)
        return [tool.tool_def.tool_kind for tool in tools.values() if tool.tool_def.tool_kind is not None]

    async def _unloaded_tools_get_gate(self, ctx: RunContext[AgentDepsT]) -> bool:
        """Whether this deferred capability, not yet loaded, will offer tools through a gate tool once loaded.

        Known without entering, as `_unloaded_tool_kinds` knows kinds: from the definitions of a toolset that lists
        without entering, so a lowered capability with no tools gets no gate, else from a `DefinitionAuthorityToolset`
        below `'operator'` beneath it, as a lowered `MCP` has. Definitions only a `prepare_tools` hook or a wrapper
        toolset outside the capability lowers, or that a toolset which needs entering lowers itself, aren't known until
        the load.
        """
        if self._gate is None or self._is_active(ctx):
            return False
        if not self._leaves_list_without_entering():
            return _lowered_beneath(self.wrapped)
        tools = await self.list_tools(ctx)
        return any(_gets_gate(tool.tool_def) for tool in tools.values())

    def _leaves_list_without_entering(self) -> bool:
        """Whether every leaf toolset beneath this one lists its tools without being entered, like a `FunctionToolset`.

        Wrappers and combinations are looked through, whatever their own `__aenter__` does.
        """
        needs_entering = False

        def visit(toolset: AbstractToolset[AgentDepsT]) -> None:
            nonlocal needs_entering
            if not isinstance(toolset, WrapperToolset | CombinedToolset) and (
                type(toolset).__aenter__ is not AbstractToolset.__aenter__
            ):
                needs_entering = True

        self.wrapped.apply(visit)
        return not needs_entering

    def _lists_without_entering_any(self) -> bool:
        """Whether no toolset beneath this one, a wrapper or combination included, has to be entered to list its tools.

        Stricter than `_leaves_list_without_entering`, for the tools of a capability unloaded from code, which are
        offered again without the capability being active: a toolset with its own `__aenter__` is never entered then.
        """

        def can_list(toolset: AbstractToolset[AgentDepsT]) -> bool:
            if isinstance(toolset, WrapperToolset):
                return type(toolset).__aenter__ is WrapperToolset.__aenter__ and can_list(toolset.wrapped)
            if isinstance(toolset, CombinedToolset):
                return type(toolset).__aenter__ is CombinedToolset.__aenter__ and all(map(can_list, toolset.toolsets))
            return type(toolset).__aenter__ is AbstractToolset.__aenter__

        return can_list(self.wrapped)

    async def activate_and_list_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        """Enter the toolset if the capability hasn't been active yet, and list its tools: what a load does first.

        The load isn't in history yet, so the capability isn't active; the caller records the load once this returns.
        """
        await self._activate(ctx)
        return await self.list_tools(ctx)

    async def list_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        attributed = ctx._attributed_to(self.capability)  # pyright: ignore[reportPrivateUsage]
        with running_capability_code(attributed):
            tools = await self.live.get_tools(attributed)
        capability_id = resolve_capability_id(ctx, self.capability)
        defer_loading = self.capability.defer_loading is True
        if self._gate is not None:
            self._gate.tool_names = list(tools)
        result: dict[str, ToolsetTool[AgentDepsT]] = {}
        for name, tool in tools.items():
            tool_def = tool.tool_def
            result[name] = replace(
                tool,
                tool_def=replace(
                    tool_def,
                    # A deferred capability claims every tool beneath it, so loading it reveals them all.
                    capability_id=capability_id
                    if defer_loading or tool_def.capability_id is None
                    else tool_def.capability_id,
                    defer_loading=defer_loading or tool_def.defer_loading,
                ),
            )
        return result

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        # The tool is the capability's code. Its call's context isn't copied to say so: inside a durable unit, the
        # context may not carry the fields a copy reads.
        authority = self.capability._effective_authority  # pyright: ignore[reportPrivateUsage]
        running = None if authority == 'operator' else (_running_capability_id(ctx, self.capability), authority)
        with capability_code(running):
            return await self.live.call_tool(name, tool_args, ctx, tool)

    async def get_instructions(
        self, ctx: RunContext[AgentDepsT]
    ) -> str | InstructionPart | Sequence[str | InstructionPart] | None:
        # A deferred capability's instructions are delivered when it's loaded, and those of one below operator authority
        # are stated in history (see `LoweredInstructions`): neither enters the prefix.
        if self.capability.defer_loading is True or self.capability._effective_authority != 'operator':  # pyright: ignore[reportPrivateUsage]
            return None
        attributed = ctx._attributed_to(self.capability)  # pyright: ignore[reportPrivateUsage]
        with running_capability_code(attributed):
            return await super().get_instructions(attributed)

    def apply(self, visitor: Callable[[AbstractToolset[AgentDepsT]], None]) -> None:
        visitor(self)
        self.live.apply(visitor)


def capability_wrapper_toolset(
    capability: AbstractCapability[AgentDepsT], toolset: AbstractToolset[AgentDepsT]
) -> AbstractToolset[AgentDepsT] | None:
    """`capability.get_wrapper_toolset(toolset)`, with the wrapper it returns run as the capability's own code.

    The wrapper's `for_run`, `for_run_step`, `get_tools` and instructions get a context attributed to `capability`, as
    its hooks do, so `ctx.attributed_capability_id` names it there. The toolset it wraps gets an unattributed context,
    as the run gives every toolset, so the tools beneath aren't taken for the capability's. A tool call isn't attributed
    here: it's attributed through its tool's `capability_id`.
    """
    result = capability.get_wrapper_toolset(_AttributingToolset(wrapped=toolset, capability=None))
    return None if result is None else _AttributingToolset(wrapped=result, capability=capability)


@dataclass
class _AttributingToolset(WrapperToolset[AgentDepsT]):
    """Runs the toolset it wraps, but not its tool calls, under a context attributed to `capability`, or to none.

    It also runs as `capability`'s code (see `running_capability_code`), or, with none, as the framework's, so a
    `SystemPromptPart` the wrapper builds there carries the capability's source and one the toolset beneath it builds
    doesn't. Entering it is the framework's, as for a capability's other toolsets.
    """

    capability: AbstractCapability[AgentDepsT] | None

    def _context(self, ctx: RunContext[AgentDepsT]) -> RunContext[AgentDepsT]:
        return ctx._attributed_to(self.capability)  # pyright: ignore[reportPrivateUsage]

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        attributed = self._context(ctx)
        with running_capability_code(attributed):
            return await super().for_run(attributed)

    async def for_run_step(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        attributed = self._context(ctx)
        with running_capability_code(attributed):
            return await super().for_run_step(attributed)

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        attributed = self._context(ctx)
        with running_capability_code(attributed):
            return await super().get_tools(attributed)

    async def _collect_child_instruction_contributions(
        self, ctx: RunContext[AgentDepsT]
    ) -> list[InstructionContribution[AgentDepsT]]:
        # Both the normal collection walk and a wrapper calling get_instructions directly delegate here.
        attributed = self._context(ctx)
        with running_capability_code(attributed):
            return await super()._collect_child_instruction_contributions(attributed)


def _lowered_beneath(toolset: AbstractToolset[AgentDepsT]) -> bool:
    """Whether a `DefinitionAuthorityToolset` below `'operator'` is in `toolset`'s tree.

    Walked by hand: `apply` only visits the leaves, and this one is a wrapper.
    """
    if isinstance(toolset, DefinitionAuthorityToolset) and toolset.authority != 'operator':
        return True
    if isinstance(toolset, WrapperToolset):
        return _lowered_beneath(toolset.wrapped)
    if isinstance(toolset, CombinedToolset):
        return any(_lowered_beneath(member) for member in toolset.toolsets)
    return False


def resolve_capability_id(ctx: RunContext[AgentDepsT], capability: AbstractCapability[AgentDepsT]) -> str:
    """Recover the id a capability was registered under in `ctx.capabilities` for the current run.

    A capability with no explicit `id` is registered under a derived id (see
    `_build_run_capabilities`), so the resolved id only exists as a registry key. One with an explicit `id` is
    registered under it, which a durable unit whose run context carries no registry can still resolve.
    """
    if capability.id is not None:
        return capability.id
    for capability_id, registered_capability in ctx.capabilities.items():
        if registered_capability is capability:
            return capability_id
    raise RuntimeError(  # pragma: no cover
        f'Capability {capability!r} is not registered in this run; this is an internal error in Pydantic AI.'
    )


def _running_capability_id(ctx: RunContext[AgentDepsT], capability: AbstractCapability[AgentDepsT]) -> str:
    """The id `capability` is registered under, as `resolve_capability_id` finds it, else its class's name.

    The registry is read from the context's `__dict__`: a durable unit's context, such as one rebuilt inside a Temporal
    activity, doesn't carry it, and reading the field there raises.
    """
    if capability.id is not None:
        return capability.id
    registry: dict[str, AbstractCapability[AgentDepsT]] = ctx.__dict__.get('capabilities') or {}
    return next(
        (capability_id for capability_id, registered in registry.items() if registered is capability),
        UnownedCapabilityId(type(capability).__name__),
    )


def stored_tool_members(
    toolset: AbstractToolset[AgentDepsT], ctx: RunContext[AgentDepsT], capability_ids: Collection[str]
) -> list[list[str]]:
    """Names by toolset, or an empty list if none needs to be entered to list its tools.

    The unload of one stores the definitions the model was last given, which a later run offers without entering it.
    """
    found = False
    members: list[list[str]] = []

    def visit(owned: AbstractToolset[AgentDepsT]) -> None:
        nonlocal found
        if (
            isinstance(owned, CapabilityOwnedToolset)
            and owned._gate is not None  # pyright: ignore[reportPrivateUsage]
            and resolve_capability_id(ctx, owned.capability) in capability_ids
        ):
            members.append(owned._gate.tool_names)  # pyright: ignore[reportPrivateUsage]
            if not owned._lists_without_entering_any():  # pyright: ignore[reportPrivateUsage]
                found = True

    toolset.apply(visit)
    return members if found else []


def is_gated_by_deferred_capability(ctx: RunContext[Any], tool_def: ToolDefinition) -> bool:
    """Whether an on-demand capability decides when this tool becomes available.

    Such a tool is hidden until its owning capability loads, and it is never searchable: no query
    should surface it, because the model isn't meant to reach it by asking. That's the line between
    the two things a deferred tool can be — hidden until something reveals it, which every deferred
    tool is, and a member of the searchable corpus, which only the ungated ones are. Which side a
    tool falls on depends on how the run is configured, not on the model serving it, so it's settled
    here rather than in `Model.prepare_request`.
    """
    return (
        (capability_id := tool_def.capability_id) is not None
        and (cap := ctx.capabilities.get(capability_id)) is not None
        and cap.defer_loading is True
    )


def tool_defs_from_pre_definition_load_returns(
    ctx: RunContext[Any], tool_defs: Iterable[ToolDefinition]
) -> dict[str, ToolDefinition]:
    """Reconstruct definitions for histories serialized before load returns carried tool definitions."""
    result: dict[str, ToolDefinition] = {}
    for tool_def in tool_defs:
        capability_id = tool_def.capability_id
        if capability_id is None or capability_id not in ctx.loaded_capability_ids:
            continue
        capability = ctx.capabilities.get(capability_id)
        if capability is not None and capability.defer_loading is True:
            result[tool_def.name] = tool_def
    return result
