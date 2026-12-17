"""Gate the wrapper toolset of a deferred capability on its load."""

from __future__ import annotations

from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from .._run_context import AgentDepsT, RunContext
from ._capability_owned import resolve_capability_id
from .abstract import AbstractToolset, ToolsetTool
from .wrapper import WrapperToolset

if TYPE_CHECKING:
    from ..capabilities import AbstractCapability


@dataclass
class _Capture:
    """The tools the toolset a deferred capability's wrapper wraps listed while the wrapper listed its own."""

    key: object
    toolset: WrappedToolsMarker[Any] | None = None
    tools: dict[str, ToolsetTool[Any]] = field(default_factory=dict[str, ToolsetTool[Any]])


_CAPTURE: ContextVar[_Capture | None] = ContextVar('_deferred_wrapper_capture', default=None)


@dataclass
class WrappedToolsMarker(WrapperToolset[AgentDepsT]):
    """Marks the toolset a deferred capability's wrapper wraps, so the gate around the wrapper can tell its tools apart.

    It passes everything through unchanged. When the gate whose `key` it carries is listing tools, it records the
    tools it listed, which are the tools the agent has without the wrapper, and itself, the instance that lists them
    in this run step.
    """

    _telemetry_internal = True

    key: object = field(default_factory=object, kw_only=True)

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        tools = await super().get_tools(ctx)
        if (capture := _CAPTURE.get()) is not None and capture.key is self.key:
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
        capture = _Capture(self.key)
        token = _CAPTURE.set(capture)
        try:
            tools = await self.wrapped.get_tools(ctx)
        finally:
            _CAPTURE.reset(token)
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
