"""Function-models shared by the Pax plugin tests."""

from collections.abc import AsyncIterator, Awaitable, Callable
from inspect import isawaitable

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel


def streamed(
    respond: Callable[[list[ModelMessage], AgentInfo], ModelResponse | Awaitable[ModelResponse]],
) -> FunctionModel:
    """Speculative runs stream, so replay each response as one delta per part."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        result = respond(messages, info)
        response = await result if isawaitable(result) else result
        for index, part in enumerate(response.parts):
            if isinstance(part, TextPart):
                yield part.content
            else:
                assert isinstance(part, ToolCallPart)
                yield {
                    index: DeltaToolCall(
                        name=part.tool_name, json_args=part.args_as_json_str(), tool_call_id=part.tool_call_id
                    )
                }

    return FunctionModel(respond, stream_function=stream)


def run_command_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call `run_command` once, then finish after its return."""
    if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('run_command', {'command': 'rm -rf doomed'})])
