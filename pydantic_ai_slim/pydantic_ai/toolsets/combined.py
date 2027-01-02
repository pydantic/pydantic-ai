from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, replace
from typing import Any, Self

from .._run_context import AgentDepsT, RunContext
from .._utils import gather
from ..exceptions import UserError
from ..messages import InstructionPart
from ..tools import ToolDefinition, _copy_tool_def_with  # pyright: ignore[reportPrivateUsage]
from ._instruction_collection import flatten_instruction_contributions
from .abstract import (
    _OBJECT_NEW,  # pyright: ignore[reportPrivateUsage]
    _PLAIN_TOOLSET_TOOL_CLONERS,  # pyright: ignore[reportPrivateUsage]
    AbstractToolset,
    ToolsetTool,
)


@dataclass(kw_only=True)
class _CombinedToolsetTool(ToolsetTool[AgentDepsT]):
    """A tool definition for a combined toolset tools that keeps track of the source toolset and tool."""

    source_toolset: AbstractToolset[AgentDepsT]
    source_tool: ToolsetTool[AgentDepsT]


def _new_combined_toolset_tool() -> _CombinedToolsetTool[Any]:
    return _OBJECT_NEW(_CombinedToolsetTool)


def _clone_combined_toolset_tool(
    new_tool: _CombinedToolsetTool[Any], tool: _CombinedToolsetTool[Any], tool_def: ToolDefinition
) -> None:
    new_tool.toolset = tool.toolset
    new_tool.tool_def = tool_def
    new_tool.max_retries = tool.max_retries
    new_tool.args_validator = tool.args_validator
    new_tool.args_validator_func = tool.args_validator_func
    new_tool.source_toolset = tool.source_toolset
    new_tool.source_tool = tool.source_tool


_PLAIN_TOOLSET_TOOL_CLONERS[_CombinedToolsetTool] = (_new_combined_toolset_tool, _clone_combined_toolset_tool)


@dataclass
class CombinedToolset(AbstractToolset[AgentDepsT]):
    """A toolset that combines multiple toolsets.

    See [toolset docs](../toolsets.md#combining-toolsets) for more information.
    """

    toolsets: Sequence[AbstractToolset[AgentDepsT]]

    _exit_stack: AsyncExitStack | None = field(init=False, default=None)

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
            self._exit_stack = exit_stack.pop_all()
        return self

    async def __aexit__(self, *args: Any) -> bool | None:
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
            self._exit_stack = None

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
        last_toolset: AbstractToolset[AgentDepsT] | None = None
        last_explicit_id: str | None = None

        for toolset, tools in zip(toolsets, toolsets_tools):
            if not tools:
                continue
            last_toolset, last_explicit_id = self._merge_toolset_tools(
                all_tools, toolset, tools, last_toolset, last_explicit_id
            )
        return all_tools

    @staticmethod
    def _merge_toolset_tools(
        all_tools: dict[str, ToolsetTool[AgentDepsT]],
        toolset: AbstractToolset[AgentDepsT],
        tools: dict[str, ToolsetTool[AgentDepsT]],
        last_toolset: AbstractToolset[AgentDepsT] | None,
        last_explicit_id: str | None,
    ) -> tuple[AbstractToolset[AgentDepsT] | None, str | None]:
        new_combined = _new_combined_toolset_tool
        copy_tool_def_with = _copy_tool_def_with
        for name, tool in tools.items():
            if name in all_tools:
                existing_tool = all_tools[name]
                tool_toolset = tool.toolset
                capitalized_toolset_label = tool_toolset.label[0].upper() + tool_toolset.label[1:]
                raise UserError(
                    f'{capitalized_toolset_label} defines a tool whose name conflicts with existing tool from {existing_tool.toolset.label}: {name!r}. {toolset.tool_name_conflict_hint}'
                )

            tool_def = tool.tool_def
            tool_toolset = tool.toolset
            # Only an `id` chosen for the toolset is stamped: a hostname-derived one would change tool
            # definitions that durable engines hash and serialize, and that telemetry exports.
            if tool_def.toolset_id is None:
                if tool_toolset is not last_toolset:
                    last_toolset = tool_toolset
                    last_explicit_id = tool_toolset._explicit_id
                if last_explicit_id is not None:
                    tool_def = copy_tool_def_with(tool_def, 'toolset_id', last_explicit_id)

            combined_tool: _CombinedToolsetTool[AgentDepsT] = new_combined()
            combined_tool.toolset = tool_toolset
            combined_tool.tool_def = tool_def
            combined_tool.max_retries = tool.max_retries
            combined_tool.args_validator = tool.args_validator
            combined_tool.args_validator_func = tool.args_validator_func
            combined_tool.source_toolset = toolset
            combined_tool.source_tool = tool
            all_tools[name] = combined_tool
        return last_toolset, last_explicit_id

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
