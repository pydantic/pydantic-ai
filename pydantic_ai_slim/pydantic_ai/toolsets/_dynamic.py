from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Self, TypeAlias

from .._run_context import AgentDepsT, RunContext, without_tool_name_path
from ..messages import Authority, InstructionPart, _lower_authority  # pyright: ignore[reportPrivateUsage]
from ..tools import ToolDefinition
from .abstract import AbstractToolset, ToolsetTool

ToolsetFunc: TypeAlias = Callable[
    [RunContext[AgentDepsT]],
    AbstractToolset[AgentDepsT] | None | Awaitable[AbstractToolset[AgentDepsT] | None],
]
"""A sync/async function which takes a run context and returns a toolset."""


class DynamicToolset(AbstractToolset[AgentDepsT]):
    """A toolset that dynamically builds a toolset using a function that takes the run context."""

    def __init__(
        self,
        toolset_func: ToolsetFunc[AgentDepsT],
        *,
        per_run_step: bool = True,
        id: str | None = None,
    ):
        """Build a new dynamic toolset.

        Args:
            toolset_func: A function that takes the run context and returns a toolset or None.
            per_run_step: Whether to re-evaluate the toolset for each run step. Either way, the toolset it
                returns gets `for_run` before it is entered and `for_run_step` on every step.
            id: An optional unique ID for the toolset. Required for durable execution environments like Temporal.
        """
        self.toolset_func = toolset_func
        self.per_run_step = per_run_step
        self._id = id
        self._toolset: AbstractToolset[AgentDepsT] | None = None
        self._factory_toolset: AbstractToolset[AgentDepsT] | None = None
        self._entered_toolset: AbstractToolset[AgentDepsT] | None = None
        self._lowest_owner_authority: Authority | None = None

    @property
    def id(self) -> str | None:
        return self._id

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, DynamicToolset)
            and self.toolset_func is other.toolset_func  # pyright: ignore[reportUnknownMemberType]
            and self.per_run_step == other.per_run_step
            and self._id == other._id
        )

    async def _evaluate_factory(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        """Evaluate the toolset factory function.

        Each leaf of the toolset it returns is told the authority of a capability below `'operator'` that contributes
        this toolset, as `lower_definitions` tells the leaves of a toolset built ahead of the run (see
        `_note_lowered_owner`).
        """
        toolset = self.toolset_func(without_tool_name_path(ctx))
        if inspect.isawaitable(toolset):
            toolset = await toolset
        if toolset is not None and (authority := self._lowest_owner_authority) is not None:
            toolset.apply(lambda leaf: leaf._note_lowered_owner(authority))  # pyright: ignore[reportPrivateUsage]
        return toolset

    def _note_lowered_owner(self, authority: Authority) -> None:
        """Remember the authority, to tell the leaves of each toolset the factory builds (see `_evaluate_factory`).

        Called by `lower_definitions` while the agent is built, before the factory has built anything. The lowest
        authority noted wins, and the per-run copies `for_run` and `visit_and_replace` make keep it.
        """
        lowest = self._lowest_owner_authority
        self._lowest_owner_authority = authority if lowest is None else _lower_authority(lowest, authority)

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        """Create a per-run copy with the factory evaluated.

        For `per_run_step=False`, evaluates the factory now (only chance).
        For `per_run_step=True`, defers factory evaluation to `for_run_step`.
        """
        new = DynamicToolset(
            self.toolset_func,
            per_run_step=self.per_run_step,
            id=self._id,
        )
        new._lowest_owner_authority = self._lowest_owner_authority
        if not self.per_run_step:
            new._factory_toolset = await new._evaluate_factory(ctx)
            if new._factory_toolset is not None:
                new._toolset = await new._factory_toolset.for_run(ctx)
        return new

    async def for_run_step(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        """If per_run_step, re-evaluate factory and manage transitions in-place.

        Prepares each new inner toolset before entry and forwards every step to the active
        toolset, even when the factory is not re-evaluated. Returns self.
        """
        if self.per_run_step:
            factory_toolset = await self._evaluate_factory(ctx)
            # Compare the factory result, not its per-run replacement: an unchanged factory
            # result must keep the prepared instance and its entered resources across steps.
            if factory_toolset is not self._factory_toolset:
                # Detach first so a failed exit, preparation or entry cannot double-exit the
                # old toolset or exit a replacement that was never entered.
                old_toolset = self._entered_toolset
                self._toolset = None
                self._entered_toolset = None
                self._factory_toolset = None
                if old_toolset is not None:
                    await old_toolset.__aexit__(None, None, None)
                if factory_toolset is not None:
                    new_toolset = await factory_toolset.for_run(ctx)
                    await self._enter_inner_toolset(new_toolset)
                    self._factory_toolset = factory_toolset

        if self._toolset is not None:
            self._toolset = await self._toolset.for_run_step(ctx)
        return self

    async def __aenter__(self) -> Self:
        await self._enter_inner_toolset(self._toolset)
        return self

    async def _enter_inner_toolset(self, toolset: AbstractToolset[AgentDepsT] | None) -> None:
        # Only register `toolset` as the active inner toolset after a successful
        # `__aenter__`, so `__aexit__` cannot be called on a toolset that was
        # never entered.
        self._toolset = None
        self._entered_toolset = None
        if toolset is None:
            return
        await toolset.__aenter__()
        self._toolset = toolset
        # Step preparation can replace the operational toolset without transferring its
        # entered context (e.g. CombinedToolset's exit stack). Keep that context's owner.
        self._entered_toolset = toolset

    async def __aexit__(self, *args: Any) -> bool | None:
        try:
            result = None
            if self._entered_toolset is not None:
                result = await self._entered_toolset.__aexit__(*args)
            return result
        finally:
            self._toolset = None
            self._factory_toolset = None
            self._entered_toolset = None

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        if self._toolset is None:
            return {}
        return await self._toolset.get_tools(ctx)

    async def get_instructions(
        self, ctx: RunContext[AgentDepsT]
    ) -> str | InstructionPart | Sequence[str | InstructionPart] | None:
        if self._toolset is None:
            return None
        return await self._toolset.get_instructions(ctx)

    async def get_tool_for_tool_def(
        self, tool_def: ToolDefinition, ctx: RunContext[AgentDepsT]
    ) -> ToolsetTool[AgentDepsT]:
        if self._toolset is None:
            raise KeyError(tool_def.name)
        return await self._toolset.get_tool_for_tool_def(tool_def, ctx)

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        assert self._toolset is not None
        return await self._toolset.call_tool(name, tool_args, ctx, tool)

    def apply(self, visitor: Callable[[AbstractToolset[AgentDepsT]], None]) -> None:
        if self._toolset is None:
            super().apply(visitor)
        else:
            self._toolset.apply(visitor)

    def visit_and_replace(
        self, visitor: Callable[[AbstractToolset[AgentDepsT]], AbstractToolset[AgentDepsT]]
    ) -> AbstractToolset[AgentDepsT]:
        if self._toolset is None:
            return super().visit_and_replace(visitor)
        else:
            new = DynamicToolset(
                self.toolset_func,
                per_run_step=self.per_run_step,
                id=self._id,
            )
            new._lowest_owner_authority = self._lowest_owner_authority
            new._toolset = self._toolset.visit_and_replace(visitor)
            new._factory_toolset = self._factory_toolset
            new._entered_toolset = self._entered_toolset
            return new
