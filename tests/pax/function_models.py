"""Function-models shared by the Pax plugin tests."""

from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import replace
from types import TracebackType
from typing import Self

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel


def _states_working_directory(part: ModelRequestPart) -> bool:
    if not isinstance(part, UserPromptPart) or isinstance(part.content, str):
        return False
    text = ''.join(item.content for item in part.content if isinstance(item, TextContent))
    return text.startswith(
        '<pyai:data kind="pydantic_ai.capability_instructions" capability="announce_working_directory">'
        'The working directory is '
    )


def without_working_directory(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """`messages` as a model was sent them, without the working directory stated as data, and the note before it.

    Pax runs in an untrusted folder, such as `tmp_path`, have a workspace below `'operator'`, so
    `AnnounceWorkingDirectory` states the path as a framed block on the user channel rather than in the instructions.
    A scripted model that reads the user's prompt from that channel leaves it out.
    """
    kept: list[ModelMessage] = []
    for message in messages:
        if not isinstance(message, ModelRequest):
            kept.append(message)
            continue
        parts: list[ModelRequestPart] = []
        for part in message.parts:
            if _states_working_directory(part):
                parts.pop()  # The note about the block, which comes right before it.
                continue
            parts.append(part)
        kept.append(replace(message, parts=parts))
    return kept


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
