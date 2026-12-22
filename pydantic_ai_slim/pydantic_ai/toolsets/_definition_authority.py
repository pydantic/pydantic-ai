"""Marks the definitions of a toolset that builds them from data its operator doesn't control."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .._run_context import AgentDepsT, RunContext
from ..messages import Authority, _lower_authority  # pyright: ignore[reportPrivateUsage]
from .abstract import AbstractToolset, ToolsetTool
from .wrapper import WrapperToolset


@dataclass(frozen=True)
class GateWording:
    """How the gate tool of a toolset below `'operator'` names its source, in text the framework writes.

    Fixed strings chosen by whoever wraps the toolset, never taken from the toolset's own definitions.
    """

    source: str = 'toolset'
    """What the toolset is called: `MCP server`."""

    kind: str = 'toolset'
    """What the gate tool's name says the toolset is, before the hash of its namespace: `mcp`."""

    catalog_key: str = 'toolset'
    """The key the catalog names the namespace under, as data: `server`."""

    author: str = 'Its author'
    """Who the sentence about the lack of authority is about: `The server`."""

    provenance: str = ''
    """Where the conversation gets the catalog from, after `as data`: ` from the capability that connects to it`."""

    namespace: str | None = None
    """What the gate tool's name is a hash of and the catalog names, in place of the capability's `id`.

    For a capability with no `id`, whose key a run derives anew, so the gate tool keeps its name across runs and
    restarts: an `MCP`'s `tool_prefix`.
    """


@dataclass
class DefinitionAuthorityToolset(WrapperToolset[AgentDepsT]):
    """The wrapped toolset's definitions, with a `description_authority` no higher than `authority`.

    A toolset that builds its definitions from a source below `'operator'` (an MCP server, an OpenAPI spec) is wrapped
    in this, with the source's authority, as is the toolset of a capability below `'operator'` (see
    `lower_definitions`). It only lowers: a definition that already carries a lower level keeps it.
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


def lower_definitions(toolset: AbstractToolset[AgentDepsT], authority: Authority) -> AbstractToolset[AgentDepsT]:
    """`toolset`, with definitions no higher than `authority`.

    At `'operator'` it's `toolset` itself, so an operator capability's toolset is collected as it always was. A toolset
    that already lowers its own definitions that far, as an `MCP` capability below `'operator'` does, isn't wrapped
    again: lowering is idempotent, so a second wrapper would change nothing but the tree.

    Below `'operator'`, each of its leaves is told the authority (see `AbstractToolset._note_lowered_owner`).
    """
    if authority == 'operator':
        return toolset
    toolset.apply(lambda leaf: leaf._note_lowered_owner(authority))  # pyright: ignore[reportPrivateUsage]
    if (
        isinstance(toolset, DefinitionAuthorityToolset)
        and _lower_authority(toolset.authority, authority) == toolset.authority
    ):
        return toolset
    return DefinitionAuthorityToolset(toolset, authority=authority)
