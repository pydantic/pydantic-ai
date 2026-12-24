"""Give every function tool of an agent a default timeout, whichever toolset the tool comes from."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from pydantic_ai._utils import replace_no_init
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition

__all__ = ['ToolTimeout']


@dataclass
class ToolTimeout(AbstractCapability[AgentDepsT]):
    """Give every function tool of an agent a default timeout, whichever toolset the tool comes from.

    `Agent(tool_timeout=...)` reaches the tools registered on the agent. This reaches the tools of a
    `FunctionToolset` passed as `toolsets=`, the tools another capability contributes, and the tools a `CodeMode`
    snippet calls. A tool that declares its own `timeout=` keeps it. A call that runs past the timeout is
    abandoned and the model is told it timed out, as a retry counted in the tool's `retries`.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai_harness import ToolTimeout

    agent = Agent('anthropic:claude-opus-5-5', capabilities=[ToolTimeout(30)])
    ```
    """

    timeout: float
    """Seconds a tool call may run. It must be greater than zero."""

    id: str | None = field(default='tool_timeout', kw_only=True)
    """Fixed, so two `ToolTimeout` on one agent combine into one and a run-level instance replaces the agent's.

    Pass a distinct `id` to keep them apart.
    """

    def __post_init__(self) -> None:
        if not self.timeout > 0:
            raise UserError(f'`ToolTimeout.timeout` must be greater than zero, got {self.timeout}.')

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[AgentDepsT]]) -> AbstractCapability[AgentDepsT]:
        """Combine `ToolTimeout` sharing an id: the shorter `timeout` wins, so neither instance's bound is loosened."""
        merged = super().combine(capabilities)
        assert isinstance(merged, ToolTimeout)
        timeouts = [capability.timeout for capability in capabilities if isinstance(capability, ToolTimeout)]
        return replace_no_init(merged, timeout=min(timeouts))

    async def prepare_tools(self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        return [
            tool_def if tool_def.timeout is not None else replace(tool_def, timeout=self.timeout)
            for tool_def in tool_defs
        ]
