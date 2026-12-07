"""Marks the definitions of a toolset that builds them from data its operator doesn't control."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .._run_context import AgentDepsT, RunContext
from ..messages import Authority, _lower_authority  # pyright: ignore[reportPrivateUsage]
from .abstract import ToolsetTool
from .wrapper import WrapperToolset


@dataclass
class DefinitionAuthorityToolset(WrapperToolset[AgentDepsT]):
    """The wrapped toolset's definitions, with a `description_authority` no higher than `authority`.

    A toolset that builds its definitions from a source below `'operator'` (an MCP server, an OpenAPI spec) is wrapped
    in this, with the source's authority. It only lowers: a definition that already carries a lower level keeps it.
    """

    authority: Authority

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        tools = await super().get_tools(ctx)
        if self.authority == 'operator':
            return tools
        return {
            name: replace(
                tool,
                tool_def=replace(
                    tool.tool_def,
                    description_authority=_lower_authority(tool.tool_def.description_authority, self.authority),
                ),
            )
            for name, tool in tools.items()
        }
