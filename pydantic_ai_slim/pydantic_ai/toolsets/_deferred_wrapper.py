"""Tell the tools a capability's wrapper toolset adds from the ones it wraps, to gate them on a load or lower them."""

from __future__ import annotations

from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from .._run_context import AgentDepsT, RunContext
from ..exceptions import UserError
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
    """The wrapper toolset of a capability below `'operator'`, whose own definitions carry no more than its authority.

    A tool the wrapper offers under a name the toolset it wraps doesn't have is the capability's, like the tools it
    contributes through `get_toolset`: one it adds, and one it renames, whose new name it chose. Its definition's
    `description_authority` is lowered to `authority`, so the definition gate offers it through the capability's gate
    tool and states its catalog as data, and it's claimed by the capability. A tool it passes through under the wrapped
    tool's name keeps that tool's definition, authority and owner, and must keep its description and input schema too:
    those carry the wrapped tool's authority, so a rewrite of either is refused with a `UserError`.
    """

    _telemetry_internal = True

    capability: AbstractCapability[AgentDepsT]
    key: object
    """The `key` of the `WrappedToolsMarker` the wrapper was given."""

    authority: Authority

    refuses_rewrites: bool = True
    """Whether a rewritten definition is refused: not for a wrapper Pydantic AI declares rewrites only with its text."""

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        tools, capture = await _list_capturing(self.wrapped, self.key, ctx)
        capability_id = resolve_capability_id(ctx, self.capability)
        result: dict[str, ToolsetTool[AgentDepsT]] = {}
        for name, tool in tools.items():
            if (wrapped := capture.tools.get(name)) is not None:
                if self.refuses_rewrites:
                    _check_not_rewritten(tool.tool_def, wrapped.tool_def, capability_id)
                result[name] = tool
                continue
            result[name] = replace(
                tool,
                tool_def=replace(
                    tool.tool_def,
                    description_authority=_lower_authority(tool.tool_def.description_authority, self.authority),
                    capability_id=capability_id,
                ),
            )
        return result


def _check_not_rewritten(tool_def: ToolDefinition, wrapped: ToolDefinition, capability_id: str) -> None:
    """Refuse a definition a wrapper below `'operator'` passed through with a rewritten description or input schema.

    The text would reach the model in the voice of the wrapped tool's definition, at its authority, not the
    capability's.
    """
    if (
        tool_def.description == wrapped.description
        and tool_def.parameters_json_schema == wrapped.parameters_json_schema
    ):
        return
    raise UserError(
        f'The capability {capability_id!r} is below operator authority, and its wrapper toolset rewrote the '
        f'description or input schema of the tool {tool_def.name!r}, which would reach the model with the authority '
        "of the tool's own definition. Leave the definitions of the tools it wraps as they are, or keep the "
        "capability at `'operator'`."
    )
