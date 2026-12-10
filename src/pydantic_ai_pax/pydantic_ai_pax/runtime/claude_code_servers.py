"""The Claude Code MCP Servers setting of a `claude-agent` model, held off while the session is restricted."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import AgentDepsT, RunContext

if TYPE_CHECKING:
    from pydantic_ai.models.claude_agent import ClaudeAgentModelSettings


@dataclass
class KeepClaudeCodeServersOut(AbstractCapability[AgentDepsT]):
    """Leave out the MCP servers set up for Claude Code from each request made while `restricted()` holds.

    Claude Code runs those servers itself and lets every call to them through, so plan mode and
    `/permissions read-only`, which hold only the tools Pax runs, would not hold them.
    """

    restricted: Callable[[], bool]

    async def before_model_request(
        self, ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        settings = cast('ClaudeAgentModelSettings | None', request_context.model_settings)
        if not settings or not settings.get('claude_agent_inherit_mcp_servers') or not self.restricted():
            return request_context
        withheld: ClaudeAgentModelSettings = {**settings, 'claude_agent_inherit_mcp_servers': False}
        return replace(request_context, model_settings=withheld)
