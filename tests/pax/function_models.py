"""Function-models shared by the Pax plugin tests."""

from collections.abc import AsyncIterator, Callable

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel


def streamed(
    respond: Callable[[list[ModelMessage], AgentInfo], ModelResponse], *, keep_ids: bool = False
) -> FunctionModel:
    """Speculative runs stream, so replay each response as one delta per part, with its call ids if `keep_ids`."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        for index, part in enumerate(respond(messages, info).parts):
            if isinstance(part, TextPart):
                yield part.content
            else:
                assert isinstance(part, ToolCallPart)
                call_id = part.tool_call_id if keep_ids else None
                yield {
                    index: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str(), tool_call_id=call_id)
                }

    return FunctionModel(respond, stream_function=stream)


def run_command_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call `run_command` once, then finish after its return."""
    if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('run_command', {'command': 'rm -rf doomed'})])
