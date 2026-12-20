"""Shared private capability helpers for packaged coding harnesses (`Coder` and `Freehand`).

Leading underscores keep both classes private to the framework so telemetry rolls them up into
their enclosing capability (`Coder` or `Freehand`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition

__all__ = ('_DefaultCaching', '_SetToolStrict')


@dataclass
class _DefaultCaching(AbstractCapability[AgentDepsT]):
    """`Caching()` that yields to a `cache` value set before it, by the model, the agent, or a capability.

    Without `Caching`'s fixed id, so a `Caching` bound next to a coding harness is not combined away.
    """

    def get_model_settings(self) -> Callable[[RunContext[AgentDepsT]], ModelSettings]:
        def unless_configured(ctx: RunContext[AgentDepsT]) -> ModelSettings:
            return ModelSettings() if 'cache' in (ctx.model_settings or {}) else ModelSettings(cache=True)

        return unless_configured


@dataclass
class _SetToolStrict(AbstractCapability[AgentDepsT]):
    """Sets `strict` on the named tools that leave it unset.

    Tool names are unique within an agent, so the names select the harness's own tools and no tool bound next to it.
    """

    strict: bool
    tool_names: frozenset[str]

    async def prepare_tools(self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        return [
            replace(tool_def, strict=self.strict)
            if tool_def.strict is None and tool_def.name in self.tool_names
            else tool_def
            for tool_def in tool_defs
        ]
