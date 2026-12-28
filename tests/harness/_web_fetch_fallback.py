"""Run a harness search capability's `web_fetch_tool()` as core `WebFetch(local=...)`."""

from __future__ import annotations

from pydantic_ai import Agent, Tool
from pydantic_ai.capabilities import WebFetch
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.native_tools import AbstractNativeTool, WebFetchTool
from pydantic_ai.profiles import ModelProfile


async def fetch_through_core_web_fetch(tool: Tool[object], url: str) -> tuple[list[str], list[str], ToolReturnPart]:
    """The function tools sent to a model with and without native fetch, and the return of one `web_fetch` of `url`."""
    sent: list[list[str]] = []

    def fetch_once(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append([function_tool.name for function_tool in info.function_tools])
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('web_fetch', {'url': url})])
        return ModelResponse(parts=[TextPart('done')])

    def answer(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append([function_tool.name for function_tool in info.function_tools])
        return ModelResponse(parts=[TextPart('done')])

    native = FunctionModel(answer, profile=ModelProfile(supported_native_tools=frozenset({WebFetchTool})))
    await Agent(native, capabilities=[WebFetch[object](local=tool)]).run('Read it.')
    local = FunctionModel(
        fetch_once, profile=ModelProfile(supported_native_tools=frozenset[type[AbstractNativeTool]]())
    )
    result = await Agent(local, capabilities=[WebFetch[object](local=tool)]).run('Read it.')
    [returned] = [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'web_fetch'
    ]
    return sent[0], sent[1], returned
