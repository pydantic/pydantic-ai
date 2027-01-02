from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, replace
from typing import Any, Self

from .._run_context import AgentDepsT, RunContext
from .._utils import gather
from ..exceptions import UserError
from ..messages import InstructionPart
from ..tools import ToolDefinition
from ._instruction_collection import flatten_instruction_contributions
from .abstract import AbstractToolset, ToolsetTool


@dataclass(kw_only=True)
class _CombinedToolsetTool(ToolsetTool[AgentDepsT]):
    """A tool definition for a combined toolset tools that keeps track of the source toolset and tool."""

    source_toolset: AbstractToolset[AgentDepsT]
    source_tool: ToolsetTool[AgentDepsT]


@dataclass
class CombinedToolset(AbstractToolset[AgentDepsT]):
    """A toolset that combines multiple toolsets.

    Each successful entry opens its own child contexts. Nested entries close in reverse order.

    See [toolset docs](../toolsets.md#combining-toolsets) for more information.
    """

    toolsets: Sequence[AbstractToolset[AgentDepsT]]

    _exit_stacks: list[AsyncExitStack] = field(init=False, default_factory=list[AsyncExitStack])

    @property
    def id(self) -> str | None:
        return None

    @property
    def label(self) -> str:
        return f'{self.__class__.__name__}({", ".join(toolset.label for toolset in self.toolsets)})'  # pragma: no cover

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        new_toolsets = await gather(*(t.for_run(ctx) for t in self.toolsets))
        return replace(self, toolsets=new_toolsets)

    async def for_run_step(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        new_toolsets = await gather(*(t.for_run_step(ctx) for t in self.toolsets))
        if all(new is old for new, old in zip(new_toolsets, self.toolsets)):
            return self
        return replace(self, toolsets=new_toolsets)

    async def __aenter__(self) -> Self:
        async with AsyncExitStack() as exit_stack:
            for toolset in self.toolsets:
                await exit_stack.enter_async_context(toolset)
            self._exit_stacks.append(exit_stack.pop_all())
        return self

    async def __aexit__(self, *args: Any) -> bool | None:
        if self._exit_stacks:
            # Detach before child teardown can suspend and another context can enter.
            await self._exit_stacks.pop().aclose()

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        return self._merge_tools(self.toolsets, await gather(*(toolset.get_tools(ctx) for toolset in self.toolsets)))

    async def get_tool_for_tool_def(
        self, tool_def: ToolDefinition, ctx: RunContext[AgentDepsT]
    ) -> ToolsetTool[AgentDepsT]:
        # For an MCP server, listing is a round trip, so skip the children that don't need it.
        toolsets = [toolset for toolset in self.toolsets if toolset._needs_listing_for(tool_def.name)]
        # A subclass that takes over `get_tools` decides what there is to call.
        if type(self).get_tools is not CombinedToolset.get_tools or len(toolsets) == len(self.toolsets):
            return await super().get_tool_for_tool_def(tool_def, ctx)
        toolsets_tools = await gather(*(toolset.get_tools(ctx) for toolset in toolsets))
        return self._merge_tools(toolsets, toolsets_tools)[tool_def.name]

    def _merge_tools(
        self,
        toolsets: Sequence[AbstractToolset[AgentDepsT]],
        toolsets_tools: Sequence[dict[str, ToolsetTool[AgentDepsT]]],
    ) -> dict[str, ToolsetTool[AgentDepsT]]:
        """Merge each of `toolsets`' tools, in the same order, into one set of this toolset's tools."""
        all_tools: dict[str, ToolsetTool[AgentDepsT]] = {}

        for toolset, tools in zip(toolsets, toolsets_tools):
            for name, tool in tools.items():
                tool_toolset = tool.toolset
                if existing_tool := all_tools.get(name):
                    capitalized_toolset_label = tool_toolset.label[0].upper() + tool_toolset.label[1:]
                    raise UserError(
                        f'{capitalized_toolset_label} defines a tool whose name conflicts with existing tool from {existing_tool.toolset.label}: {name!r}. {toolset.tool_name_conflict_hint}'
                    )

                tool_def = tool.tool_def
                # Only an `id` chosen for the toolset is stamped: a hostname-derived one would change tool
                # definitions that durable engines hash and serialize, and that telemetry exports.
                if tool_def.toolset_id is None and (toolset_id := tool_toolset._explicit_id) is not None:
                    tool_def = replace(tool_def, toolset_id=toolset_id)

                all_tools[name] = _CombinedToolsetTool(
                    toolset=tool_toolset,
                    tool_def=tool_def,
                    max_retries=tool.max_retries,
                    args_validator=tool.args_validator,
                    args_validator_func=tool.args_validator_func,
                    source_toolset=toolset,
                    source_tool=tool,
                )
        return all_tools

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        assert isinstance(tool, _CombinedToolsetTool)
        # Dispatch with the `tool_def` from the tool we were handed, not the one `source_tool` cached at
        # `get_tools()` time: a toolset wrapping this one (like `PreparedToolset`) may have changed it since.
        # The `toolset_id` on our outward-facing `tool_def` is ours to set, so the source toolset gets its own back.
        source_tool_def = replace(tool.tool_def, toolset_id=tool.source_tool.tool_def.toolset_id)
        return await tool.source_toolset.call_tool(
            name, tool_args, ctx, replace(tool.source_tool, tool_def=source_tool_def)
        )

    def apply(self, visitor: Callable[[AbstractToolset[AgentDepsT]], None]) -> None:
        for toolset in self.toolsets:
            toolset.apply(visitor)

    def visit_and_replace(
        self, visitor: Callable[[AbstractToolset[AgentDepsT]], AbstractToolset[AgentDepsT]]
    ) -> AbstractToolset[AgentDepsT]:
        return replace(self, toolsets=[toolset.visit_and_replace(visitor) for toolset in self.toolsets])

    async def get_instructions(
        self, ctx: RunContext[AgentDepsT]
    ) -> str | InstructionPart | Sequence[str | InstructionPart] | None:
        return flatten_instruction_contributions(await self._collect_child_instruction_contributions(ctx)) or None

    def _instruction_children(self) -> Sequence[AbstractToolset[AgentDepsT]]:
        return self.toolsets

    def _authors_own_instructions(self) -> bool:
        return type(self).get_instructions is not CombinedToolset.get_instructions
