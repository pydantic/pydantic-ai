import re
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import UTC
from typing import cast
from unittest.mock import AsyncMock

import pytest

from pydantic_ai import Agent
from pydantic_ai.direct import (
    _PARTS_ONLY_PREPARATION_RENDERS,  # pyright: ignore[reportPrivateUsage]
    StreamedResponseSync,
    _prepare_model,  # pyright: ignore[reportPrivateUsage]
    model_request,
    model_request_stream,
    model_request_stream_sync,
    model_request_sync,
)
from pydantic_ai.exceptions import PydanticAIDeprecationWarning, UserError
from pydantic_ai.messages import (
    AgentInstructionSource,
    CapabilityLoadDeltaPart,
    CapabilityPart,
    FinalResultEvent,
    InstructionBaselinePart,
    InstructionCapabilityPart,
    InstructionDeltaPart,
    InstructionId,
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponseStreamEvent,
    NativeToolCallPart,
    NativeToolReturnPart,
    OperatorSource,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    RetryFeedbackPart,
    RetryInfo,
    RetryPromptPart,  # pyright: ignore[reportDeprecated]
    SpeechPart,
    SystemPromptPart,
    TextPart,
    TextPartDelta,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters, StreamedResponse
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentedModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RequestUsage

from ._inline_snapshot import snapshot
from .conftest import IsDatetime, IsNow, IsStr


async def test_model_request():
    model_response = await model_request('test', [ModelRequest.user_text_prompt('x')])
    assert model_response == snapshot(
        ModelResponse(
            parts=[TextPart(content='success (no tool calls)')],
            model_name='test',
            timestamp=IsNow(tz=UTC),
            usage=RequestUsage(input_tokens=51, output_tokens=4),
            provider_name='test',
        )
    )


async def test_model_request_tool_call():
    model_response = await model_request(
        'test',
        [ModelRequest.user_text_prompt('x')],
        model_request_parameters=ModelRequestParameters(
            function_tools=[ToolDefinition(name='tool_name', parameters_json_schema={'type': 'object'})],
            allow_text_output=False,
        ),
    )
    assert model_response == snapshot(
        ModelResponse(
            parts=[ToolCallPart(tool_name='tool_name', args={}, tool_call_id=IsStr(regex='pyd_ai_.*'))],
            model_name='test',
            timestamp=IsNow(tz=UTC),
            usage=RequestUsage(input_tokens=51, output_tokens=2),
            provider_name='test',
        )
    )


def test_model_request_sync():
    model_response = model_request_sync('test', [ModelRequest.user_text_prompt('x')])
    assert model_response == snapshot(
        ModelResponse(
            parts=[TextPart(content='success (no tool calls)')],
            model_name='test',
            timestamp=IsNow(tz=UTC),
            usage=RequestUsage(input_tokens=51, output_tokens=4),
            provider_name='test',
        )
    )


def test_model_request_stream_sync():
    with model_request_stream_sync('test', [ModelRequest.user_text_prompt('x')]) as stream:
        chunks = list(stream)
        assert chunks == snapshot(
            [
                PartStartEvent(index=0, part=TextPart(content='')),
                FinalResultEvent(tool_name=None, tool_call_id=None),
                PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='success ')),
                PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='(no ')),
                PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='tool ')),
                PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='calls)')),
                PartEndEvent(index=0, part=TextPart(content='success (no tool calls)')),
            ]
        )
        assert stream.response == snapshot(
            ModelResponse(
                parts=[TextPart(content='success (no tool calls)')],
                usage=RequestUsage(input_tokens=51, output_tokens=4),
                model_name='test',
                timestamp=IsDatetime(),
                provider_name='test',
            )
        )

        repr_str = repr(stream)
        assert 'TestStreamedResponse' in repr_str
        assert 'test' in repr_str


async def test_model_request_stream():
    async with model_request_stream('test', [ModelRequest.user_text_prompt('x')]) as stream:
        chunks = [chunk async for chunk in stream]
    assert chunks == snapshot(
        [
            PartStartEvent(index=0, part=TextPart(content='')),
            FinalResultEvent(tool_name=None, tool_call_id=None),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='success ')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='(no ')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='tool ')),
            PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='calls)')),
            PartEndEvent(index=0, part=TextPart(content='success (no tool calls)')),
        ]
    )


def test_model_request_stream_sync_without_context_manager():
    """Test that accessing properties or iterating without context manager raises RuntimeError."""
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('x')]

    expected_error_msg = re.escape(
        'StreamedResponseSync must be used as a context manager. Use: `with model_request_stream_sync(...) as stream:`'
    )

    stream_cm = model_request_stream_sync('test', messages)

    stream_repr = repr(stream_cm)
    assert 'StreamedResponseSync' in stream_repr
    assert 'context_entered=False' in stream_repr

    with pytest.raises(RuntimeError, match=expected_error_msg):
        _ = stream_cm.model_name

    with pytest.raises(RuntimeError, match=expected_error_msg):
        _ = stream_cm.timestamp

    with pytest.raises(RuntimeError, match=expected_error_msg):
        _ = stream_cm.response

    with pytest.raises(RuntimeError, match=expected_error_msg):
        _ = stream_cm.usage

    with pytest.raises(RuntimeError, match=expected_error_msg):
        list(stream_cm)

    with pytest.raises(RuntimeError, match=expected_error_msg):
        for _ in stream_cm:
            break  # pragma: no cover


def test_model_request_stream_sync_exception_on_enter():
    """A failure entering the async stream surfaces when the context manager is entered."""
    async_stream_mock = AsyncMock()
    async_stream_mock.__aenter__ = AsyncMock(side_effect=ValueError('Stream error'))

    stream_sync = StreamedResponseSync(_async_stream_cm=async_stream_mock)

    with pytest.raises(ValueError, match='Stream error'):
        with stream_sync:
            pass  # pragma: no cover


def test_model_request_stream_sync_exception_during_iteration():
    """An error raised while streaming (after a successful enter) surfaces to the consumer."""

    class FailingStream:
        def __aiter__(self) -> 'FailingStream':
            return self

        async def __anext__(self) -> ModelResponseStreamEvent:
            raise ValueError('Stream error')

    @asynccontextmanager
    async def failing_stream_cm() -> AsyncGenerator[StreamedResponse]:
        yield cast(StreamedResponse, FailingStream())

    with StreamedResponseSync(_async_stream_cm=failing_stream_cm()) as stream_sync:
        with pytest.raises(ValueError, match='Stream error'):
            list(stream_sync)


def test_model_request_stream_sync_intermediate_get():
    """Test getting properties of StreamedResponse before consuming all events."""
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('x')]

    with model_request_stream_sync('test', messages) as stream:
        response = stream.response
        assert response is not None

        usage = stream.usage
        assert usage is not None

        assert stream.model_name == 'test'
        assert stream.timestamp is not None


@contextmanager
def set_instrument_default(value: bool):
    """Context manager to temporarily set the default instrumentation value."""
    initial_value = Agent._instrument_default  # pyright: ignore[reportPrivateUsage]
    try:
        Agent._instrument_default = value  # pyright: ignore[reportPrivateUsage]
        yield
    finally:
        Agent._instrument_default = initial_value  # pyright: ignore[reportPrivateUsage]


async def test_model_request_with_instructions_on_message():
    """Instructions set on ModelRequest are picked up even without instruction_parts on ModelRequestParameters."""
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    def check_instructions(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.instructions == 'Be concise.'
        return ModelResponse(parts=[TextPart(content='ok')])

    response = await model_request(
        FunctionModel(check_instructions),
        [ModelRequest.user_text_prompt('Hello', instructions='Be concise.')],
    )
    assert response.parts[0].content == 'ok'  # type: ignore[union-attr]


async def test_model_request_with_instruction_parts_on_parameters():
    """When instruction_parts is explicitly set on ModelRequestParameters, it is preserved as-is."""
    from pydantic_ai.messages import InstructionPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    def check_instructions(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.instructions == 'From params.'
        return ModelResponse(parts=[TextPart(content='ok')])

    response = await model_request(
        FunctionModel(check_instructions),
        [ModelRequest.user_text_prompt('Hello')],
        model_request_parameters=ModelRequestParameters(
            instruction_parts=[InstructionPart(content='From params.')],
        ),
    )
    assert response.parts[0].content == 'ok'  # type: ignore[union-attr]


async def test_model_request_instructions_fallback_with_tool_return():
    """Instructions from the second-to-last request are used when the last has only tool-return parts."""
    from pydantic_ai.messages import ToolCallPart, ToolReturnPart, UserPromptPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    def check_instructions(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.instructions == 'Be helpful.'
        return ModelResponse(parts=[TextPart(content='ok')])

    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Hello')], instructions='Be helpful.'),
        ModelResponse(parts=[ToolCallPart(tool_name='my_tool', args='{}', tool_call_id='call_1')]),
        ModelRequest(parts=[ToolReturnPart(tool_name='my_tool', content='result', tool_call_id='call_1')]),
    ]

    response = await model_request(FunctionModel(check_instructions), messages)
    assert response.parts[0].content == 'ok'  # type: ignore[union-attr]


async def test_model_request_stream_with_instructions_on_message():
    """Instructions set on ModelRequest are picked up in streaming mode too."""
    response_parts: list[str] = []
    async with model_request_stream(
        'test',
        [ModelRequest.user_text_prompt('Hello', instructions='Be concise.')],
    ) as stream:
        async for event in stream:
            if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                response_parts.append(event.part.content)
    assert len(response_parts) > 0


def test_prepare_model():
    with set_instrument_default(False):
        model = _prepare_model('test', None)
        assert isinstance(model, TestModel)

        model = _prepare_model('test', True)
        assert isinstance(model, InstrumentedModel)

    with set_instrument_default(True):
        model = _prepare_model('test', None)
        assert isinstance(model, InstrumentedModel)

        model = _prepare_model('test', False)
        assert isinstance(model, TestModel)


def _stored_history_with_instruction_change() -> list[ModelMessage]:
    """A history as an agent run stores it after its instructions changed mid-conversation."""
    return [
        ModelRequest(parts=[UserPromptPart('Hello')], instructions='Be concise.'),
        ModelResponse(parts=[TextPart('Hi')]),
        ModelRequest(
            parts=[
                InstructionDeltaPart(id=InstructionId(AgentInstructionSource()), content='Be verbose.'),
                UserPromptPart('Again'),
            ],
            instructions='Be concise.',
        ),
    ]


def _request_parts(messages: list[ModelMessage]) -> list[tuple[str, object]]:
    return [
        (part.part_kind, part.content if isinstance(part, UserPromptPart | SystemPromptPart) else None)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    ]


@pytest.mark.parametrize('stream', [False, True])
async def test_model_request_prepares_stored_history_with_instruction_change(stream: bool):
    """A stored history holding an `InstructionDeltaPart` is prepared, rather than raising in the adapter.

    `FunctionModel` rejects an unprojected instruction change the way every provider adapter does. Not a VCR
    test: the claim is about the prepared messages the model receives, which a provider cassette doesn't assert.
    """
    received: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.append(messages)
        return ModelResponse(parts=[TextPart('ok')])

    async def stream_respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        received.append(messages)
        yield 'ok'

    model = FunctionModel(respond, stream_function=stream_respond)
    history = _stored_history_with_instruction_change()
    with pytest.raises(UserError, match=r'Run the request through an `Agent`, or call `model.prepare_messages'):
        await model.request(history, None, ModelRequestParameters())

    if stream:
        async with model_request_stream(model, history) as response:
            async for _ in response:
                pass
    else:
        await model_request(model, history)

    assert _request_parts(received[-1]) == snapshot(
        [
            ('user-prompt', 'Hello'),
            (
                'user-prompt',
                """\
<system><pyai:context id="agent">
Be verbose.
</pyai:context></system>\
""",
            ),
            ('user-prompt', 'Again'),
        ]
    )


@pytest.mark.parametrize('stream', [False, True])
async def test_model_request_replays_append_instruction_window_like_agent(stream: bool):
    """A stored request in an `on_change='append'` window is sent the instruction parts an agent run sent it.

    The deltas `prepare_messages` renders name the ids the instructions tag their append-mode blocks with, so the
    replay has to send those tags and the supersession sentence too, not the recorded text as one part. Not a VCR
    test: the claim is about the instructions and messages the model receives, which a provider cassette doesn't
    assert.
    """
    received: list[tuple[str | None, list[InstructionPart] | None, list[ModelMessage]]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.append((info.instructions, info.model_request_parameters.instruction_parts, messages))
        return ModelResponse(parts=[TextPart('ok')])

    async def stream_respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        received.append((info.instructions, info.model_request_parameters.instruction_parts, messages))
        yield 'ok'

    model = FunctionModel(respond, stream_function=stream_respond)
    agent = Agent(model, instructions='Be helpful.')
    todo = 'Write tests.'

    @agent.instructions(name='todo', on_change='append')
    def todo_instructions() -> str:
        return f'Todo: {todo}'

    first = await agent.run('Hello')
    todo = 'Ship it.'
    second = await agent.run('Again', message_history=first.all_messages())
    agent_instructions, agent_parts, agent_messages = received[-1]
    history = second.all_messages()[:-1]

    if stream:
        async with model_request_stream(model, history) as response:
            async for _ in response:
                pass
    else:
        await model_request(model, history)

    instructions, parts, sent = received[-1]
    assert instructions == agent_instructions
    assert instructions == snapshot("""\
Be helpful.

<pyai:context id="agent:todo">
Todo: Write tests.
</pyai:context>
A later <pyai:context> element with the same id replaces the earlier one and stays in effect until replaced again.\
""")
    assert parts == agent_parts
    assert sent == agent_messages


@pytest.mark.parametrize(
    'native, fallback',
    [
        pytest.param(False, False, id='rendered-by-preparation'),
        pytest.param(True, False, id='native-tool-addition'),
        pytest.param(False, True, id='fallback-prepares-per-model'),
    ],
)
async def test_model_request_with_stored_tool_availability_delta(native: bool, fallback: bool):
    """A tool-availability change is prepared away only for a model that can't send it as it is.

    A model with a native tool-addition channel gets the history untouched, as before. Not a VCR test: the claim
    is about the messages the model receives, which a provider cassette doesn't assert.
    """
    received: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.append(messages)
        return ModelResponse(parts=[TextPart('ok')])

    function_model = FunctionModel(
        respond, profile=ModelProfile(tool_addition_mode='with_definitions') if native else None
    )
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Hello')]),
        ModelResponse(parts=[TextPart('Hi')]),
        ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['search']), UserPromptPart('Again')]),
    ]
    await model_request(FallbackModel(function_model) if fallback else function_model, history)

    [sent] = received
    assert (sent == history) is native
    assert any(isinstance(part, ToolAvailabilityDeltaPart) for m in sent for part in m.parts) is native


async def test_model_request_sends_plain_history_unprepared():
    """A history with nothing only preparation can render goes out as it was handed over.

    A mid-conversation `SystemPromptPart` would be wrapped in `<system>` tags by `prepare_messages`;
    without a part that needs preparation it reaches the model untouched. Not a VCR test: the claim is about the
    messages the model receives, which a provider cassette doesn't assert.
    """
    received: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.append(messages)
        return ModelResponse(parts=[TextPart('ok')])

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Hello')]),
        ModelResponse(parts=[TextPart('Hi')]),
        ModelRequest(parts=[SystemPromptPart('Be verbose.'), UserPromptPart('Again')]),
    ]
    await model_request(FunctionModel(respond), history)

    assert received == [history]


@pytest.mark.parametrize(
    'provider_name', [pytest.param('anthropic', id='another-provider'), pytest.param(None, id='no-provider')]
)
async def test_model_request_sends_another_providers_native_tool_parts_as_tool_calls(provider_name: str | None):
    """Another provider's native tool parts reach the model as function tool calls and returns, as in an agent run.

    The adapter leaves out a native tool part it neither sends back nor owns, so without preparation the model would
    see the answer but not the tool call that produced it. A part without a `provider_name` stays as it is. Not a VCR
    test: the claim is about the messages the model receives, which a provider cassette doesn't assert.
    """
    received: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.append(messages)
        return ModelResponse(parts=[TextPart('ok')])

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('What is 1+1?')]),
        ModelResponse(
            parts=[
                NativeToolCallPart('code_execution', {'code': '1+1'}, 'call', provider_name=provider_name),
                NativeToolReturnPart('code_execution', '2', 'call', provider_name=provider_name),
                TextPart('2'),
            ],
            provider_name=provider_name,
        ),
        ModelRequest(parts=[UserPromptPart('And times 3?')]),
    ]
    await model_request(FunctionModel(respond), history)

    [sent] = received
    assert (sent == history) is (provider_name is None)
    tool_calls = [
        (part.tool_name, part.tool_call_id, part.args)
        for message in sent
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]
    tool_returns = [
        (part.tool_name, part.tool_call_id, part.content)
        for message in sent
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    if provider_name is None:
        assert (tool_calls, tool_returns) == ([], [])
    else:
        assert tool_calls == [('code_execution', 'call', {'code': '1+1'})]
        assert tool_returns == [('code_execution', 'call', '"2"')]


@dataclass(kw_only=True)
class NotePart(InstructionCapabilityPart, namespace='test_direct'):
    pass


def _legacy_retry_prompt() -> RetryPromptPart:  # pyright: ignore[reportDeprecated]
    with pytest.warns(PydanticAIDeprecationWarning):
        return RetryPromptPart(content='Try again.')  # pyright: ignore[reportDeprecated]


_STORED_PARTS: dict[type, Callable[[], ModelRequestPart]] = {
    RetryFeedbackPart: lambda: RetryFeedbackPart(content='Try again.', retry=RetryInfo(cause='model_retry')),
    RetryPromptPart: _legacy_retry_prompt,  # pyright: ignore[reportDeprecated]
    InstructionDeltaPart: lambda: InstructionDeltaPart(
        id=InstructionId(AgentInstructionSource()), content='Be verbose.'
    ),
    InstructionBaselinePart: lambda: InstructionBaselinePart(instructions=[InstructionPart('Be concise.')]),
    CapabilityLoadDeltaPart: lambda: CapabilityLoadDeltaPart(loaded=['search']),
    CapabilityPart: lambda: NotePart(content='Be brief.', source=OperatorSource()),
    SpeechPart: lambda: SpeechPart(speaker='user', transcript='Hello again'),
}


def test_stored_part_cases_cover_every_part_preparation_renders():
    """Every part `pydantic_ai.direct` prepares a history for has a case below.

    Not a VCR test: it checks the test's own cases against a constant, and no model is called.
    """
    assert set(_STORED_PARTS) == set(_PARTS_ONLY_PREPARATION_RENDERS)


@pytest.mark.parametrize('part_type', list(_STORED_PARTS), ids=lambda part_type: part_type.__name__)
async def test_model_request_prepares_stored_part(part_type: type):
    """A stored history holding a part only preparation renders reaches the model with that part rendered away.

    Not a VCR test: the claim is about the prepared messages the model receives, which a provider cassette
    doesn't assert.
    """
    received: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        received.append(messages)
        return ModelResponse(parts=[TextPart('ok')])

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Hello')]),
        ModelResponse(parts=[TextPart('Hi')]),
        ModelRequest(parts=[_STORED_PARTS[part_type](), UserPromptPart('Again')]),
    ]
    await model_request(FunctionModel(respond), history)

    [sent] = received
    assert not any(isinstance(part, part_type) for message in sent for part in message.parts)
