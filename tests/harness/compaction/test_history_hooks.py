"""The editors that rewrite the stored history do it in `process_history`, so what's sent is what's kept."""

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
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.compaction import (
    ClampOversizedMessages,
    ClearToolResults,
    DeduplicateFileReads,
    SlidingWindowCompaction,
)


def _read_call(call_id: str, path: str) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart('read_file', {'path': path}, tool_call_id=call_id)])


def _read_return(call_id: str, content: str) -> ModelRequest:
    return ModelRequest(parts=[ToolReturnPart('read_file', content, tool_call_id=call_id)])


def _file_key(call: ToolCallPart) -> str | None:
    return str(call.args_as_dict()['path'])


def _reads() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart('read it twice')]),
        _read_call('c1', 'a.py'),
        _read_return('c1', 'first read'),
        _read_call('c2', 'a.py'),
        _read_return('c2', 'second read'),
        ModelResponse(parts=[TextPart('done reading')]),
    ]


def _chat() -> list[ModelMessage]:
    history: list[ModelMessage] = []
    for i in range(4):
        history += [ModelRequest(parts=[UserPromptPart(f'q{i}')]), ModelResponse(parts=[TextPart(f'a{i}')])]
    return history


CASES = [
    pytest.param(
        lambda: ClampOversizedMessages(max_part_chars=100, keep_head_chars=10, keep_tail_chars=10),
        [ModelRequest(parts=[UserPromptPart('go')]), ModelResponse(parts=[TextPart('x' * 5_000)])],
        id='clamp',
    ),
    pytest.param(lambda: ClearToolResults(max_messages=1, keep_pairs=1), _reads(), id='clear'),
    pytest.param(lambda: DeduplicateFileReads(file_key=_file_key), _reads(), id='dedupe'),
    pytest.param(lambda: SlidingWindowCompaction(max_messages=4, keep_messages=2), _chat(), id='window'),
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
