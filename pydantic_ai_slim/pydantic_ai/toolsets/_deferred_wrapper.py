"""Tell the tools a capability's wrapper toolset adds from the ones it wraps, to gate them on a load or lower them."""

from __future__ import annotations

from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from .._run_context import AgentDepsT, RunContext
from ..messages import Authority, _lower_authority  # pyright: ignore[reportPrivateUsage]
from ._capability_owned import resolve_capability_id
from .abstract import AbstractToolset, ToolsetTool
from .wrapper import WrapperToolset

if TYPE_CHECKING:
    from ..capabilities import AbstractCapability
    from ..tools import ToolDefinition


@dataclass
class _Capture:
    """The tools the toolset a capability's wrapper wraps listed while the wrapper listed its own."""

    key: object
    toolset: WrappedToolsMarker[Any] | None = None
    tools: dict[str, ToolsetTool[Any]] = field(default_factory=dict[str, ToolsetTool[Any]])


_CAPTURES: ContextVar[tuple[_Capture, ...]] = ContextVar('_wrapper_captures', default=())
"""The captures of the gates listing tools now, innermost last: a deferred and a lowered gate share their marker."""


async def _list_capturing(
    toolset: AbstractToolset[AgentDepsT], key: object, ctx: RunContext[AgentDepsT]
) -> tuple[dict[str, ToolsetTool[AgentDepsT]], _Capture]:
    """`toolset`'s tools, with what the `WrappedToolsMarker` carrying `key` beneath it listed meanwhile."""
    capture = _Capture(key)
    token = _CAPTURES.set((*_CAPTURES.get(), capture))
    try:
        tools = await toolset.get_tools(ctx)
    finally:
        _CAPTURES.reset(token)
    return tools, capture


@dataclass
class WrappedToolsMarker(WrapperToolset[AgentDepsT]):
    """Marks the toolset a capability's wrapper wraps, so the gates around the wrapper can tell its tools apart.

    It passes everything through unchanged. When a gate whose `key` it carries is listing tools, it records the
    tools it listed, which are the tools the agent has without the wrapper, and itself, the instance that lists them
    in this run step.
    """

    _telemetry_internal = True

    key: object = field(default_factory=object, kw_only=True)

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        tools = await super().get_tools(ctx)
        for capture in _CAPTURES.get():
            if capture.key is self.key:
                capture.toolset = self
                # A copy: a wrapper may add its own tools to the dict it was handed and return that.
                capture.tools = dict(tools)
        return tools


@dataclass(kw_only=True)
class _WrappedTool(ToolsetTool[AgentDepsT]):
    """A tool of the wrapped toolset, offered past a wrapper that is skipped because its capability isn't loaded."""

    source_toolset: WrappedToolsMarker[AgentDepsT]
    source_tool: ToolsetTool[AgentDepsT]


@dataclass
class DeferredWrapperToolset(WrapperToolset[AgentDepsT]):
    """The wrapper toolset of a deferred capability, gated on the capability's load.

    The wrapper always applies, so a wrapper that hides, guards or renames the agent's tools keeps doing so before the
    capability loads. A tool the wrapper adds, one the toolset it wraps doesn't have, is claimed by the capability
    like the tools it contributes through `get_toolset`: it isn't listed until the capability loads, so a call to it
    before then is refused as an unknown tool.

    A wrapper whose capability declares it only moves the agent's tools behind tools it adds (code mode, a tool
    bridge) is skipped instead while the capability isn't loaded, so the agent's tools are offered as they would be
    without it. The wrapper's `get_tools` still runs then: what it lists of the wrapped toolset is what's offered.
    """

    _telemetry_internal = True

    capability: AbstractCapability[AgentDepsT]
    key: object
    """The `key` of the `WrappedToolsMarker` the wrapper was given."""

    skip_until_loaded: bool
    """Whether to skip the wrapper while the capability isn't loaded, rather than only hide the tools it adds."""

    _skipped: WrappedToolsMarker[AgentDepsT] | None = field(default=None, init=False, repr=False, compare=False)
    """The wrapped toolset the latest `get_tools` offered in place of the skipped wrapper, which also gives the instructions."""

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        tools, capture = await _list_capturing(self.wrapped, self.key, ctx)
        capability_id = resolve_capability_id(ctx, self.capability)
        active = ctx._is_deferred_capability_dispatch_active(capability_id)  # pyright: ignore[reportPrivateUsage]
        if self.skip_until_loaded and not active:
            self._skipped = skipped = capture.toolset
            # A wrapper that never listed the tools it wraps can't have them offered past it, so none are.
            return (
                {}
                if skipped is None
                else {
                    name: _WrappedTool(
                        toolset=tool.toolset,
                        tool_def=tool.tool_def,
                        max_retries=tool.max_retries,
                        args_validator=tool.args_validator,
                        args_validator_func=tool.args_validator_func,
                        source_toolset=skipped,
                        source_tool=tool,
                    )
                    for name, tool in capture.tools.items()
                }
            )
        self._skipped = None
        return {
            name: tool
            if name in capture.tools
            else replace(tool, tool_def=replace(tool.tool_def, capability_id=capability_id, defer_loading=True))
            for name, tool in tools.items()
            if active or name in capture.tools
        }

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        # Only a tool this gate offered past its own skipped wrapper bypasses it: one a nested gate offered goes
        # through this gate's wrapper like any other tool, so it can still guard or transform the call.
        if isinstance(tool, _WrappedTool) and tool.source_toolset.key is self.key:
            # Dispatch with the `tool_def` we were handed: a toolset wrapping this one may have changed it since.
            return await tool.source_toolset.call_tool(
                name, tool_args, ctx, replace(tool.source_tool, tool_def=tool.tool_def)
            )
        return await super().call_tool(name, tool_args, ctx, tool)

    def _instruction_children(self) -> Sequence[AbstractToolset[AgentDepsT]]:
        return (self._skipped or self.wrapped,)


@dataclass
class LoweredWrapperToolset(WrapperToolset[AgentDepsT]):
    """The wrapper toolset of a capability below `'operator'`, whose added tools carry no more than its authority.

    A tool the wrapper adds is the capability's, like the tools it contributes through `get_toolset`: its definition's
    `description_authority` is lowered to `authority`, so the definition gate offers it through the capability's gate
    tool and states its catalog as data, and it's claimed by the capability. A tool is added unless the toolset the
    wrapper wraps has a tool of its name, or it's a rename: the wrapped toolset has a tool with its description and
    input schema whose own name the wrapper no longer offers. The tools the wrapper passes through, renamed or not,
    keep their definitions' authority and owner. A tool it adds in place of one it hides, with that tool's exact
    description and schema, can't be told from a rename and stays native too: only its name is the capability's.
    """

    _telemetry_internal = True

    capability: AbstractCapability[AgentDepsT]
    key: object
    """The `key` of the `WrappedToolsMarker` the wrapper was given."""

    authority: Authority

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        tools, capture = await _list_capturing(self.wrapped, self.key, ctx)
        capability_id = resolve_capability_id(ctx, self.capability)
        # A rename takes a tool's name away, so only a wrapped tool whose name is no longer offered can be renamed.
        renamed_from = [tool.tool_def for name, tool in capture.tools.items() if name not in tools]
        return {
            name: tool
            if name in capture.tools or _renamed(tool.tool_def, renamed_from)
            else replace(
                tool,
                tool_def=replace(
                    tool.tool_def,
                    description_authority=_lower_authority(tool.tool_def.description_authority, self.authority),
                    capability_id=capability_id,
                ),
            )
            for name, tool in tools.items()
        }


def _renamed(tool_def: ToolDefinition, renamed_from: Sequence[ToolDefinition]) -> bool:
    """Whether `tool_def` has the description and input schema of one of `renamed_from`, as a tool renamed from it has."""
    return any(
        tool_def.description == other.description and tool_def.parameters_json_schema == other.parameters_json_schema
        for other in renamed_from
    )
