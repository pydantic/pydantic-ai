from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass

from .. import _utils
from .._run_context import AgentDepsT, RunContext, without_tool_name_path
from ..exceptions import UserError
from ..messages import Authority, _lower_authority  # pyright: ignore[reportPrivateUsage]
from ..tools import (
    ToolDefinition,
    ToolsPrepareFunc,
    _copy_tool_def_with,  # pyright: ignore[reportPrivateUsage]
    _replace_tool_def,  # pyright: ignore[reportPrivateUsage]
)
from .abstract import (
    _PLAIN_TOOLSET_TOOL_CLONERS,  # pyright: ignore[reportPrivateUsage]
    ToolsetTool,
    _copy_tool_with_def,  # pyright: ignore[reportPrivateUsage]
)
from .wrapper import WrapperToolset

logger = logging.getLogger(__name__)


@dataclass
class PreparedToolset(WrapperToolset[AgentDepsT]):
    """A toolset that prepares the tools it contains using a prepare function that takes the agent context and the original tool definitions.

    See [toolset docs](../toolsets.md#preparing-tool-definitions) for more information.
    """

    prepare_func: ToolsPrepareFunc[AgentDepsT]

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        original_tools = await super().get_tools(ctx)
        original_tool_defs, came_in_with = _snapshot_tool_defs(original_tools)
        result = self.prepare_func(without_tool_name_path(ctx), original_tool_defs)
        if inspect.isawaitable(result):
            result = await result
        prepared_tool_defs_by_name = {
            tool_def.name: tool_def for tool_def in _utils.check_tools_prepare_func_result(result, self.prepare_func)
        }

        if not prepared_tool_defs_by_name.keys() <= original_tools.keys():
            raise UserError(
                'Prepare function cannot add or rename tools. Use `FunctionToolset.add_function()` or `RenamedToolset` instead.'
            )

        return _rebuild_prepared_tools(original_tools, prepared_tool_defs_by_name, came_in_with)


def _snapshot_tool_defs(
    original_tools: dict[str, ToolsetTool[AgentDepsT]],
) -> tuple[list[ToolDefinition], dict[str, Authority] | None]:
    # A prepare function may mutate a definition in place, so what each came in with is kept apart from it, and a
    # definition below `'operator'` is passed as a copy: a toolset that returns the same one each step would
    # otherwise come in with the raised authority on the next.
    original_tool_defs: list[ToolDefinition] = []
    came_in_with: dict[str, Authority] | None = None
    for name, tool in original_tools.items():
        tool_def = tool.tool_def
        if tool_def.description_authority == 'operator':
            original_tool_defs.append(tool_def)
        else:
            if came_in_with is None:
                came_in_with = {}
            came_in_with[name] = tool_def.description_authority
            original_tool_defs.append(_replace_tool_def(tool_def))
    return original_tool_defs, came_in_with


def _rebuild_prepared_tools(
    original_tools: dict[str, ToolsetTool[AgentDepsT]],
    prepared_tool_defs_by_name: dict[str, ToolDefinition],
    came_in_with: dict[str, Authority] | None,
) -> dict[str, ToolsetTool[AgentDepsT]]:
    prepared: dict[str, ToolsetTool[AgentDepsT]] = {}
    if came_in_with is None:
        for name, tool_def in prepared_tool_defs_by_name.items():
            original_tool = original_tools[name]
            orig_def = original_tool.tool_def
            if (
                tool_def is orig_def
                and orig_def.description_authority == 'operator'
                and type(original_tool) in _PLAIN_TOOLSET_TOOL_CLONERS
            ):
                prepared[name] = original_tool
            else:
                prepared[name] = _copy_tool_with_def(
                    original_tool,
                    _with_original_owner(tool_def, _as_it_came_in(orig_def, 'operator')),
                )
        return prepared
    for name, tool_def in prepared_tool_defs_by_name.items():
        original_tool = original_tools[name]
        orig_def = original_tool.tool_def
        orig_authority = came_in_with.get(name, 'operator')
        if (
            tool_def is orig_def
            and orig_def.description_authority == orig_authority
            and type(original_tool) in _PLAIN_TOOLSET_TOOL_CLONERS
        ):
            prepared[name] = original_tool
        else:
            prepared[name] = _copy_tool_with_def(
                original_tool,
                _with_original_owner(tool_def, _as_it_came_in(orig_def, orig_authority)),
            )
    return prepared


def _as_it_came_in(tool_def: ToolDefinition, authority: Authority) -> ToolDefinition:
    """`tool_def` at the authority it came in with, which a prepare function may have lowered in place."""
    if tool_def.description_authority == authority:
        return tool_def
    return _copy_tool_def_with(tool_def, 'description_authority', authority)


def _with_original_owner(tool_def: ToolDefinition, original: ToolDefinition) -> ToolDefinition:
    """`tool_def`, still owned by the capability that contributed the tool, and no more authoritative than it came in.

    The owning capability is fixed for the run, and the tool's content is held to its authority. A prepare function
    that builds a new `ToolDefinition` instead of `replace()`-ing the one it was given would otherwise drop it. The
    authority of the definition's text only goes down: a prepare function is the operator's code, but the text it
    rewrites isn't all its own, so a raise is clamped to what the definition came in with.
    """
    if tool_def.capability_id != original.capability_id:
        tool_def = _copy_tool_def_with(tool_def, 'capability_id', original.capability_id)
    return _clamp_description_authority(tool_def, original)


def _clamp_description_authority(tool_def: ToolDefinition, original: ToolDefinition) -> ToolDefinition:
    """`tool_def` with a `description_authority` no higher than `original`'s, logging a raise it undid."""
    clamped = _lower_authority(tool_def.description_authority, original.description_authority)
    if clamped == tool_def.description_authority:
        return tool_def
    logger.debug(
        'A prepare function raised the description authority of tool %r from %r to %r; keeping %r.',
        tool_def.name,
        original.description_authority,
        tool_def.description_authority,
        clamped,
    )
    return _copy_tool_def_with(tool_def, 'description_authority', clamped)
