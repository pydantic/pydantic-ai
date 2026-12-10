"""`ClampOversizedMessages` rewrites the stored history in `process_history`, so what's sent is what's kept."""

from __future__ import annotations

from collections.abc import Callable

import pytest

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

CASES = [
    pytest.param(
        lambda: ClampOversizedMessages(max_part_chars=100, keep_head_chars=10, keep_tail_chars=10),
        [ModelRequest(parts=[UserPromptPart('go')]), ModelResponse(parts=[TextPart('x' * 5_000)])],
        id='clamp',
    ),
]


def _texts(messages: list[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for message in messages
        for part in message.parts
        if isinstance(part, (UserPromptPart, TextPart, ToolReturnPart))
    ]


@pytest.mark.parametrize(('build', 'history'), CASES)
def test_the_editor_is_a_history_hook_not_a_request_hook(
    build: Callable[[], AbstractCapability[object]], history: list[ModelMessage]
):
    """A unit test of which hook the editor overrides: nothing reaches a provider, so there is nothing to record."""
    capability = build()
    assert type(capability).process_history is not AbstractCapability.process_history
    assert type(capability).before_model_request is AbstractCapability.before_model_request


@pytest.mark.parametrize(('build', 'history'), CASES)
async def test_what_the_model_sees_is_what_is_stored(
    build: Callable[[], AbstractCapability[object]], history: list[ModelMessage]
):
    sent: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(list(messages))
        return ModelResponse(parts=[TextPart('ok')])

    plain = Agent(FunctionModel(respond))
    await plain.run('next', message_history=history)
    unedited = _texts(sent.pop())

    result = await Agent(FunctionModel(respond), capabilities=[build()]).run('next', message_history=history)

    [request] = sent
    seen = _texts(request)
    assert seen != unedited, 'the editor should have changed the request'
    # The stored history is the edited request plus the response, so replaying it sends the same bytes.
    assert request == result.all_messages()[: len(request)]
    assert _texts(result.all_messages()) == [*seen, 'ok']
