"""Strict mode off for every tool and output tool Pax sends to a model that leaves it unset."""

from dataclasses import dataclass, replace

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition


@dataclass
class NonStrictSchemas(AbstractCapability[AgentDepsT]):
    """Sets `strict=False` on every function tool and output tool that leaves `strict` unset.

    OpenAI and Gemini 2.5+ otherwise turn strict mode on for any strict-compatible schema that
    leaves `strict` unset. A tool that sets `strict` keeps it.
    `NativeOutput` schemas are left to the model: Anthropic and Bedrock only offer native
    structured output in strict mode.
    """

    async def prepare_tools(self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        return _non_strict(tool_defs)

    async def prepare_output_tools(
        self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        return _non_strict(tool_defs)


def _non_strict(tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
    return [tool_def if tool_def.strict is not None else replace(tool_def, strict=False) for tool_def in tool_defs]


NON_STRICT_SCHEMAS = NonStrictSchemas()
"""The one instance Pax binds, so a session's plugin snapshot keeps its identity between runs."""
