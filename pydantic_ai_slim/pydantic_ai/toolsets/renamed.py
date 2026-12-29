from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .._run_context import AgentDepsT, RunContext, with_tool_name_layer
from ..exceptions import UserError
from .abstract import ToolsetTool
from .wrapper import WrapperToolset


@dataclass
class RenamedToolset(WrapperToolset[AgentDepsT]):
    """A toolset that renames the tools it contains using a dictionary mapping new names to original names.

    See [toolset docs](../toolsets.md#renaming-tools) for more information.
    """

    name_map: dict[str, str]

    def _lists_without_user_functions(self) -> bool:
        return type(self) is RenamedToolset and self.wrapped._lists_without_user_functions()

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        original_to_new_name_map = {v: k for k, v in self.name_map.items()}
        original_tools = await super().get_tools(with_tool_name_layer(ctx, original_to_new_name_map))
        tools: dict[str, ToolsetTool[AgentDepsT]] = {}
        for original_name, tool in original_tools.items():
            new_name = original_to_new_name_map.get(original_name, None)
            final_name = new_name or original_name
            if final_name in tools:
                if final_name != original_name:
                    raise UserError(f'Renaming tool {original_name!r} to {final_name!r} conflicts with existing tool.')
                else:
                    raise UserError(f'Tool name conflicts with previously renamed tool: {final_name!r}.')
            if new_name:
                tools[new_name] = replace(
                    tool,
                    toolset=self,
                    tool_def=replace(tool.tool_def, name=new_name),
                )
            else:
                tools[original_name] = tool
        self._check_unrenamed_mapped_names(tools, original_tools, original_to_new_name_map)
        return tools

    def _check_unrenamed_mapped_names(
        self,
        tools: dict[str, ToolsetTool[AgentDepsT]],
        original_tools: dict[str, ToolsetTool[AgentDepsT]],
        original_to_new_name_map: dict[str, str],
    ) -> None:
        """Raise if a tool is listed under a name the map renames another tool to, but not as that rename.

        `call_tool` maps every name through `name_map`, so a call to that tool would run the other one.
        """
        for new_name, original_name in self.name_map.items():
            renamed_here = original_name in original_tools and original_to_new_name_map[original_name] == new_name
            if new_name in tools and not renamed_here:
                raise UserError(f'Tool {new_name!r} conflicts with the rename of {original_name!r} to {new_name!r}.')

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        original_name = self.name_map.get(name, name)
        ctx = replace(ctx, tool_name=original_name)
        tool = replace(tool, tool_def=replace(tool.tool_def, name=original_name))
        return await super().call_tool(original_name, tool_args, ctx, tool)
