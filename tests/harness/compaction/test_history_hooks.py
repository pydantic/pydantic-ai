"""`ClampOversizedMessages` rewrites the stored history in `process_history`, so what's sent is what's kept."""

from __future__ import annotations

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.compaction import ClampOversizedMessages

HISTORY: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('go')]), ModelResponse(parts=[TextPart('x' * 5_000)])]


def _clamp() -> ClampOversizedMessages[object]:
    return ClampOversizedMessages(max_part_chars=100, keep_head_chars=10, keep_tail_chars=10)


def _texts(messages: list[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for message in messages
        for part in message.parts
        if isinstance(part, (UserPromptPart, TextPart, ToolReturnPart))
    ]


def test_the_clamp_is_a_history_hook_not_a_request_hook():
    """A unit test of which hook the clamp overrides: nothing reaches a provider, so there is nothing to record."""
    capability = _clamp()
    assert type(capability).process_history is not AbstractCapability.process_history
    assert type(capability).before_model_request is AbstractCapability.before_model_request


async def test_what_the_model_sees_is_what_is_stored():
    sent: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(list(messages))
        return ModelResponse(parts=[TextPart('ok')])

    plain = Agent(FunctionModel(respond))
    await plain.run('next', message_history=HISTORY)
    unedited = _texts(sent.pop())

    result = await Agent(FunctionModel(respond), capabilities=[_clamp()]).run('next', message_history=HISTORY)

    [request] = sent
    seen = _texts(request)
    assert seen != unedited, 'the clamp should have changed the request'
    # The stored history is the edited request plus the response, so replaying it sends the same bytes.
    assert request == result.all_messages()[: len(request)]
    assert _texts(result.all_messages()) == [*seen, 'ok']
