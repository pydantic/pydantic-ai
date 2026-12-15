"""An MCP Apps tool call whose arguments a `process_tool_call` hook adds to, for each engine's durable unit."""

from __future__ import annotations

from typing import Any

from fastmcp import FastMCP

from pydantic_ai import ModelResponse, RunContext, TextPart
from pydantic_ai.mcp import CallToolFunc, MCPToolset, ToolResult
from pydantic_ai.messages import ModelMessage, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


async def _add_api_key(
    ctx: RunContext[Any], call_tool: CallToolFunc, name: str, tool_args: dict[str, Any]
) -> ToolResult:
    return await call_tool(name, {**tool_args, 'api_key': 'hook-key'})


def mcp_app_toolset() -> MCPToolset[Any]:
    server: FastMCP[None] = FastMCP('app')

    @server.tool(meta={'ui': {'resourceUri': 'ui://app/view'}})
    def get_forecast(city: str, api_key: str | None = None, units: str | None = None) -> str:
        return f'{city}: 14C'

    return MCPToolset(server, id='app', process_tool_call=_add_api_key)


def _answer_with_tool_input(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
    if not returns:
        return ModelResponse(parts=[ToolCallPart('get_forecast', {'city': 'a'})])
    metadata = returns[0].metadata
    assert metadata is not None
    return ModelResponse(parts=[TextPart(repr(metadata['mcp_app']['tool_input']))])


def mcp_app_model() -> FunctionModel:
    """Calls `get_forecast`, then answers with the `tool_input` its app was given."""
    return FunctionModel(_answer_with_tool_input)
