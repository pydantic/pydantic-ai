"""Function-models shared by the Pax plugin tests."""

from collections.abc import AsyncIterator, Callable
from types import TracebackType
from typing import Self

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel


def streamed(respond: Callable[[list[ModelMessage], AgentInfo], ModelResponse]) -> FunctionModel:
    """Speculative runs stream, so replay each response as one delta per part."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        for index, part in enumerate(respond(messages, info).parts):
            if isinstance(part, TextPart):
                yield part.content
            else:
                assert isinstance(part, ToolCallPart)
                yield {index: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}

    return FunctionModel(respond, stream_function=stream)


def run_command_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call `run_command` once, then finish after its return."""
    if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('run_command', {'command': 'rm -rf doomed'})])


class EnteredModel(FunctionModel):
    """A `FunctionModel` counting how often it is entered and how many entries are still open, as a provider's client."""

    entered = 0
    open = 0

    async def __aenter__(self) -> Self:
        self.entered += 1
        self.open += 1
        return await super().__aenter__()

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> bool | None:
        self.open -= 1
        return await super().__aexit__(exc_type, exc_val, exc_tb)
