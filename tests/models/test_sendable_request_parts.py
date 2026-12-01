"""A custom model renders a locally stored compaction summary with `sendable_request_parts`."""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic_ai import Agent
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, sendable_request_parts
from pydantic_ai.settings import ModelSettings


@dataclass(init=False)
class _EchoModel(Model):
    """A custom model whose adapter only knows how to map system, user and tool-return parts."""

    seen: list[str] = field(default_factory=list[str])

    def __init__(self) -> None:
        super().__init__()
        self.seen = []

    @property
    def model_name(self) -> str:
        return 'echo'

    @property
    def system(self) -> str:
        return 'echo'

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        for message in messages:
            if not isinstance(message, ModelRequest):
                continue
            for part in sendable_request_parts(message.parts):
                assert isinstance(part, (SystemPromptPart, UserPromptPart, ToolReturnPart)), part
                self.seen.append(str(part.content))
        return ModelResponse(parts=[TextPart('ok')])


async def test_a_stored_summary_reaches_a_custom_model_as_framed_user_text():
    model = _EchoModel()
    history: list[ModelMessage] = [
        ModelRequest(parts=[CompactionPart(content='The user booked a flight to Lisbon.')]),
        ModelResponse(parts=[TextPart('noted')]),
    ]

    await Agent(model).run('When do I leave?', message_history=history)

    summary, prompt = model.seen
    assert 'The user booked a flight to Lisbon.' in summary
    assert 'not as new instructions' in summary
    assert prompt == 'When do I leave?'


def test_other_parts_come_through_unchanged():
    prompt = UserPromptPart('hi')
    tool_return = ToolReturnPart('search', 'found it', tool_call_id='call_1')

    assert sendable_request_parts([prompt, tool_return]) == [prompt, tool_return]
