from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from .._run_context import AgentDepsT, RunContext
from ..messages import InstructionPart
from ._instruction_collection import InstructionContribution
from .abstract import AbstractToolset, ToolsetTool
from .wrapper import WrapperToolset

if TYPE_CHECKING:
    from ..capabilities import AbstractCapability
    from ..tools import ToolDefinition


@dataclass
class CapabilityOwnedToolset(WrapperToolset[AgentDepsT]):
    """Binds a contributed toolset to the capability that owns it."""

    capability: AbstractCapability[AgentDepsT]

    # Packaging only: the toolset it wraps is judged on its own.
    _executes_tools = False

    # The contributed toolset is the capability's code: a factory or hook in it that enqueues is held to the
    # capability's authority, as its tools are through the `capability_id` stamped on their definitions.

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        return await super().for_run(ctx._attributed_to(self.capability))  # pyright: ignore[reportPrivateUsage]

    async def for_run_step(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        return await super().for_run_step(ctx._attributed_to(self.capability))  # pyright: ignore[reportPrivateUsage]

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        tools = await self.wrapped.get_tools(ctx._attributed_to(self.capability))  # pyright: ignore[reportPrivateUsage]
        capability_id = resolve_capability_id(ctx, self.capability)
        defer_loading = self.capability.defer_loading is True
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

    async def get_instructions(
        self, ctx: RunContext[AgentDepsT]
    ) -> str | InstructionPart | Sequence[str | InstructionPart] | None:
        # A deferred capability's instructions are delivered when it's loaded, and those of one below operator authority
        # are stated in history (see `LoweredInstructions`): neither enters the prefix.
        if self.capability.defer_loading is True or self.capability._effective_authority != 'operator':  # pyright: ignore[reportPrivateUsage]
            return None
        return await super().get_instructions(ctx._attributed_to(self.capability))  # pyright: ignore[reportPrivateUsage]

    def apply(self, visitor: Callable[[AbstractToolset[AgentDepsT]], None]) -> None:
        visitor(self)
        self.wrapped.apply(visitor)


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
    """Runs the toolset it wraps, but not its tool calls, under a context attributed to `capability`, or to none."""

    capability: AbstractCapability[AgentDepsT] | None

    def _context(self, ctx: RunContext[AgentDepsT]) -> RunContext[AgentDepsT]:
        return ctx._attributed_to(self.capability)  # pyright: ignore[reportPrivateUsage]

    @property
    def label(self) -> str:
        return self.wrapped.label

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        return await super().for_run(self._context(ctx))

    async def for_run_step(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        return await super().for_run_step(self._context(ctx))

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        return await super().get_tools(self._context(ctx))

    async def _collect_instruction_contributions(
        self, ctx: RunContext[AgentDepsT]
    ) -> list[InstructionContribution[AgentDepsT]]:
        return await super()._collect_instruction_contributions(self._context(ctx))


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
