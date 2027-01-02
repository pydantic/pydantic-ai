"""Unknown capability parts and events keep their flat form across Temporal payloads."""

from __future__ import annotations

from collections.abc import AsyncIterable, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace

import pytest
from pydantic import ConfigDict, TypeAdapter, with_config

from pydantic_ai import Agent, BinaryContent, ModelRetry, RunContext, RunUsage, ToolDefinition
from pydantic_ai._enqueue import PendingMessage
from pydantic_ai.capabilities import AbstractCapability, durable_operation
from pydantic_ai.messages import (
    CAPABILITY_EVENT_TYPES,
    CAPABILITY_PART_TYPES,
    CUSTOM_EVENT_TYPES,
    AgentStreamEvent,
    CapabilityEvent,
    CapabilityPart,
    CustomEvent,
    DataCapabilityPart,
    EnqueuedMessagesEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    OperatorSource,
    TextPart,
    ToolReturnPart,
    UnknownCapabilityEvent,
    UnknownCapabilityPart,
    UnknownCustomEvent,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.test import TestModel

from ..conftest import try_import

with try_import() as imports_successful:
    from temporalio.activity import _Definition as ActivityDefinition  # pyright: ignore[reportPrivateUsage]
    from temporalio.testing import ActivityEnvironment

    from pydantic_ai.durable_exec._capability_operation import (
        CapabilityOperationParams,
        CapabilityOperationResult,
        ModelRequestContextProjection,
        capability_operation_result_type,
        collect_capability_operations,
    )
    from pydantic_ai.durable_exec._operation import (
        ModelCompactMessagesParams,
        ModelRequestParams,
        event_stream_handler_params,
    )
    from pydantic_ai.durable_exec._toolset import CallToolResult
    from pydantic_ai.durable_exec.temporal import (
        TemporalAgent,  # pyright: ignore[reportDeprecated]
        TemporalDurability,
    )
    from pydantic_ai.durable_exec.temporal._payload_converter import PydanticAIPayloadConverter
    from pydantic_ai.durable_exec.temporal._toolset import CallToolParams
    from pydantic_ai.durable_exec.temporal._transports import (
        _CapabilityOperationParams,
        _CapabilityOperationTransport,
        _CompactMessagesParams,  # pyright: ignore[reportPrivateUsage]
        _CompactMessagesTransport,
        _EventStreamHandlerParams,
        _EventStreamHandlerTransport,
        _ModelRequestTransport,
        _RequestParams,
    )

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='temporal not installed'),
    pytest.mark.filterwarnings('ignore:Unknown .* validating as:UserWarning'),
    pytest.mark.filterwarnings(
        'ignore:`TemporalAgent` is deprecated:pydantic_ai._warnings.PydanticAIDeprecationWarning'
    ),
]

PART_KIND = 'tests.unknown_payload_part'
CUSTOM_NAME = 'tests.unknown_payload_custom'
EVENT_KIND = 'unknown_payload_tests.event'

message_adapter = TypeAdapter(ModelMessage)
event_adapter = TypeAdapter[AgentStreamEvent](AgentStreamEvent)


@contextmanager
def receiver_classes() -> Generator[None]:
    """Register the classes a receiver has and a sender doesn't."""

    @with_config(ConfigDict(extra='forbid'))
    @dataclass(kw_only=True)
    class Part(DataCapabilityPart, namespace='tests', name='unknown_payload_part', tag='unknown_payload_part'):
        attempt: int = 0
        blob: bytes = b''

    @with_config(ConfigDict(extra='forbid'))
    @dataclass(kw_only=True)
    class Custom(CustomEvent, name=CUSTOM_NAME):
        x: int = 0
        blob: bytes = b''

    @with_config(ConfigDict(extra='forbid'))
    @dataclass(kw_only=True)
    class Event(CapabilityEvent, namespace='unknown_payload_tests', name='event'):
        x: int = 0
        blob: bytes = b''

    try:
        yield
    finally:
        CAPABILITY_PART_TYPES.pop(PART_KIND, None)
        CUSTOM_EVENT_TYPES.pop(CUSTOM_NAME, None)
        CAPABILITY_EVENT_TYPES.pop(EVENT_KIND, None)


def unknown_part(data: dict[str, object] | None) -> UnknownCapabilityPart:
    return UnknownCapabilityPart(content='hi', source=OperatorSource(), kind=PART_KIND, data=data)


def unknown_events(data: dict[str, object] | None) -> list[AgentStreamEvent]:
    return [UnknownCustomEvent(name=CUSTOM_NAME, data=data), UnknownCapabilityEvent(kind=EVENT_KIND, data=data)]


def run_context() -> RunContext[None]:
    return RunContext(deps=None, model=TestModel(), usage=RunUsage())


def carry(value: object, wire_type: type) -> object:
    converter = PydanticAIPayloadConverter()
    [loaded] = converter.from_payloads(converter.to_payloads([value]), [wire_type])
    return loaded


def carry_request(messages: list[ModelMessage]) -> list[ModelMessage]:
    transport = _ModelRequestTransport(TemporalDurability[None](), result_type=ModelResponse)
    wire, _ = transport.dump(
        ModelRequestParams(
            None,
            messages=messages,
            model_settings=None,
            model_request_parameters=ModelRequestParameters(),
            run_context=run_context(),
        )
    )
    loaded = carry(wire, _RequestParams)
    assert isinstance(loaded, _RequestParams)
    return loaded.messages


def carry_compaction(messages: list[ModelMessage]) -> list[ModelMessage]:
    transport = _CompactMessagesTransport(TemporalDurability[None]())
    wire, _ = transport.dump(
        ModelCompactMessagesParams(
            None,
            request_context=ModelRequestContext(
                model=TestModel(),
                messages=messages,
                model_settings=None,
                model_request_parameters=ModelRequestParameters(),
            ),
            instructions=None,
            run_context=run_context(),
        )
    )
    loaded = carry(wire, _CompactMessagesParams)
    assert isinstance(loaded, _CompactMessagesParams)
    return loaded.messages


def carry_events(events: list[AgentStreamEvent]) -> list[AgentStreamEvent]:
    transport = _EventStreamHandlerTransport(TemporalDurability[None]())
    wire, _ = transport.dump(event_stream_handler_params(events, run_context()))
    loaded = carry(wire, _EventStreamHandlerParams)
    assert isinstance(loaded, _EventStreamHandlerParams)
    return loaded.event if isinstance(loaded.event, list) else [loaded.event]


def operation_transport(durability: TemporalDurability[None]) -> _CapabilityOperationTransport:
    [declaration] = collect_capability_operations(Echo()).values()
    return _CapabilityOperationTransport(durability, declaration)


@dataclass
class Echo(AbstractCapability[None]):
    id: str | None = 'echo'

    @durable_operation('echo')
    async def echo(self, ctx: RunContext[None], messages: list[ModelMessage]) -> list[ModelMessage]:
        ctx.enqueue(*messages)
        return messages


async def carry_operation(messages: list[ModelMessage]) -> CapabilityOperationResult[list[ModelMessage]]:
    """Carry an operation's arguments to its activity, run it, and carry its result back."""
    agent = Agent(
        TestModel(), name='unknown_payloads', deps_type=type(None), capabilities=[Echo(), TemporalDurability[None]()]
    )
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    [activity] = [
        a
        for a in durability.temporal_activities
        if 'echo' in (ActivityDefinition.must_from_callable(a).name or '')  # pyright: ignore[reportUnknownMemberType]
    ]
    transport = operation_transport(durability)
    wire, deps = transport.dump(
        CapabilityOperationParams(run_context(), arguments={'messages': messages}, model_id=None)
    )
    received = carry(wire, _CapabilityOperationParams)
    result = await ActivityEnvironment().run(activity, received, deps)
    loaded = carry(result, capability_operation_result_type(list[ModelMessage]))
    return TypeAdapter(CapabilityOperationResult[list[ModelMessage]]).validate_python(loaded)


@pytest.mark.parametrize('data', [{'attempt': 2}, None], ids=['payload', 'no-payload'])
@pytest.mark.parametrize('carrier', [carry_request, carry_compaction], ids=['request', 'compaction'])
def test_unknown_part_in_messages(
    carrier: Callable[[list[ModelMessage]], list[ModelMessage]], data: dict[str, object] | None
) -> None:
    """Not a VCR test: it exercises Temporal's payload converter, which talks to no provider."""
    part = unknown_part(data)
    messages: list[ModelMessage] = [ModelRequest(parts=[part])]

    once = carrier(messages)
    twice = carrier(once)

    for loaded in (once, twice):
        [received] = loaded[0].parts
        assert isinstance(received, UnknownCapabilityPart)
        assert received.data == data
    assert messages[0].parts[0] is part
    assert part.data == data
    with receiver_classes():
        [typed] = carrier(twice)[0].parts
        assert isinstance(typed, CAPABILITY_PART_TYPES[PART_KIND])
        assert getattr(typed, 'attempt') == (2 if data else 0)


@pytest.mark.parametrize('data', [{'x': 1}, None], ids=['payload', 'no-payload'])
@pytest.mark.parametrize('batched', [False, True], ids=['one', 'list'])
def test_unknown_events(data: dict[str, object] | None, batched: bool) -> None:
    """Not a VCR test: it exercises Temporal's payload converter, which talks to no provider."""
    for event in unknown_events(data):
        events = [event, event] if batched else [event]
        once = carry_events(events)
        twice = carry_events(once)

        for loaded in (*once, *twice):
            assert isinstance(loaded, UnknownCustomEvent | UnknownCapabilityEvent)
            assert loaded.data == data
        assert events[0] is event
        with receiver_classes():
            received = carry_events(twice)[0]
            assert not isinstance(received, UnknownCustomEvent | UnknownCapabilityEvent)
            assert getattr(received, 'x') == (1 if data else 0)


def test_unknown_parts_in_enqueued_messages_event() -> None:
    """Not a VCR test: it exercises Temporal's payload converter, which talks to no provider."""
    part = unknown_part({'attempt': 2})
    request = ModelRequest(parts=[part])
    event = EnqueuedMessagesEvent(enqueue_id='e', messages=(request,), parts=(part,))

    [once] = carry_events([event])
    [twice] = carry_events([once])

    assert isinstance(twice, EnqueuedMessagesEvent)
    for received in (*twice.messages[0].parts, *twice.parts):
        assert isinstance(received, UnknownCapabilityPart)
        assert received.data == {'attempt': 2}
    assert event.messages == (request,) and event.messages[0] is request
    assert event.parts[0] is part and request.parts[0] is part


@pytest.mark.parametrize('data', [{'attempt': 2}, None], ids=['payload', 'no-payload'])
def test_unknown_part_in_model_request_context_projection(data: dict[str, object] | None) -> None:
    """Not a VCR test: it exercises Temporal's payload converter, which talks to no provider."""
    part = unknown_part(data)
    projection = ModelRequestContextProjection(
        messages=[ModelRequest(parts=[part])],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
        model_id=None,
        streaming=False,
    )
    adapter = TypeAdapter(ModelRequestContextProjection)
    agent = Agent(
        TestModel(), name='unknown_projection', deps_type=type(None), capabilities=[Echo(), TemporalDurability[None]()]
    )
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    transport = operation_transport(durability)
    current = projection
    for _ in range(2):
        wire, _deps = transport.dump(
            CapabilityOperationParams(run_context(), arguments={'request_context': current}, model_id=None)
        )
        loaded = carry(wire, _CapabilityOperationParams)
        assert isinstance(loaded, _CapabilityOperationParams)
        current = adapter.validate_python(loaded.arguments['request_context'])
        [received] = current.messages[0].parts
        assert isinstance(received, UnknownCapabilityPart)
        assert received.data == data
    assert projection.messages[0].parts[0] is part


@pytest.mark.parametrize('data', [{'attempt': 2}, None], ids=['payload', 'no-payload'])
async def test_unknown_part_in_operation_arguments_and_result(data: dict[str, object] | None) -> None:
    """Not a VCR test: it runs an activity in-process on a `TestModel`, which talks to no provider."""
    part = unknown_part(data)
    messages: list[ModelMessage] = [ModelRequest(parts=[part])]

    once = await carry_operation(messages)
    twice = await carry_operation(once.value)

    for loaded in (once, twice):
        assert loaded.side_effects is not None
        [pending] = loaded.side_effects.enqueued
        assert isinstance(pending, PendingMessage)
        for message in (loaded.value[0], pending.messages[0]):
            [received] = message.parts
            assert isinstance(received, UnknownCapabilityPart)
            assert received.data == data
    assert messages[0].parts[0] is part


def test_payload_without_unknown_objects_is_unchanged() -> None:
    """Not a VCR test: it compares Temporal payload bytes, which involves no provider."""
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(content=['look', BinaryContent(data=b'\x00\xff', media_type='image/png')]),
                ToolReturnPart(tool_name='t', content=b'raw', tool_call_id='c', metadata={'m': 1}),
            ]
        ),
        ModelResponse(parts=[TextPart('done')]),
    ]
    transport = _ModelRequestTransport(TemporalDurability[None](), result_type=ModelResponse)
    params = ModelRequestParams(
        None,
        messages=messages,
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
        run_context=run_context(),
    )
    wire, _ = transport.dump(params)
    direct = replace(wire, messages=messages)
    converter = PydanticAIPayloadConverter()
    assert converter.to_payloads([wire])[0].data == converter.to_payloads([direct])[0].data


async def test_temporal_agent_event_params(monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: it captures the activity arguments `TemporalAgent` builds, and talks to no provider."""
    sent: list[object] = []

    async def capture(*, args: list[object], **kwargs: object) -> None:
        sent.append(args[0])

    monkeypatch.setattr('pydantic_ai.durable_exec.temporal._agent.execute_activity', capture)
    agent = TemporalAgent(Agent(TestModel(), name='unknown_temporal_agent'))  # pyright: ignore[reportDeprecated]

    async def stream() -> AsyncIterable[AgentStreamEvent]:
        for event in unknown_events({'x': 1}):
            yield event

    await agent._call_event_stream_handler_activity(run_context(), stream())  # pyright: ignore[reportPrivateUsage]

    for params in sent:
        loaded = carry(params, type(params))
        event = getattr(loaded, 'event')
        assert isinstance(event, UnknownCustomEvent | UnknownCapabilityEvent)
        assert event.data == {'x': 1}
    assert len(sent) == 2


@pytest.mark.parametrize('kind', ['part', 'custom', 'capability'])
def test_unknown_bytes_reach_the_class_as_a_live_instance_would(kind: str) -> None:
    """Not a VCR test: it exercises Temporal's payload converter, which talks to no provider."""
    with receiver_classes():
        if kind == 'part':
            # A part with no payload loads as the registered class, which makes the live instance to compare with.
            [typed] = carry_request([ModelRequest(parts=[unknown_part(None)])])[0].parts
            assert isinstance(typed, CapabilityPart)
            [expected] = carry_request([ModelRequest(parts=[replace(typed, blob=b'abc')])])[0].parts
            [received] = carry_request([ModelRequest(parts=[unknown_part({'blob': b'abc'})])])[0].parts
        else:
            index = 0 if kind == 'custom' else 1
            [typed_event] = carry_events([unknown_events(None)[index]])
            [expected] = carry_events([replace(typed_event, blob=b'abc')])
            [received] = carry_events([unknown_events({'blob': b'abc'})[index]])
        assert type(received) is type(expected)
        assert getattr(expected, 'blob') == b'abc'
        assert getattr(received, 'blob') == b'abc'


def test_unknown_part_keeps_binary_content() -> None:
    """Not a VCR test: it exercises Temporal's payload converter, which talks to no provider."""
    content = [BinaryContent(data=b'\x00\xff', media_type='image/png')]
    part = UnknownCapabilityPart(content=content, source=OperatorSource(), kind=PART_KIND)

    [received] = carry_request([ModelRequest(parts=[part])])[0].parts

    assert isinstance(received, UnknownCapabilityPart)
    # A stored image reloads as the narrower `BinaryImage`.
    assert isinstance(received.content, list)
    [item] = received.content
    assert isinstance(item, BinaryContent)
    assert (item.data, item.media_type) == (b'\x00\xff', 'image/png')


@pytest.mark.parametrize('retry', [False, True], ids=['return', 'retry'])
async def test_unknown_objects_in_a_tool_activity_result(retry: bool) -> None:
    """Not a VCR test: it runs a tool activity in-process on a `TestModel`, which talks to no provider."""
    messages: list[ModelMessage] = [ModelRequest(parts=[unknown_part({'attempt': 2})])]
    events = unknown_events({'x': 1})
    returned = {'kept': ['as is']}

    async def record(ctx: RunContext[None]) -> dict[str, list[str]]:
        ctx.enqueue(*messages)
        for event in events:
            assert isinstance(event, CustomEvent | CapabilityEvent)
            await ctx.emit(event)
        if retry:
            raise ModelRetry('again')
        return returned

    agent = Agent(
        TestModel(),
        name='unknown_tool',
        deps_type=type(None),
        tools=[record],
        capabilities=[TemporalDurability[None]()],
    )
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    [activity] = [
        a
        for a in durability.temporal_activities
        if 'call_tool' in (ActivityDefinition.must_from_callable(a).name or '')  # pyright: ignore[reportUnknownMemberType]
    ]
    params = CallToolParams(
        name='record',
        tool_args={},
        serialized_run_context=durability.run_context_type.serialize_run_context(run_context()),
        tool_def=ToolDefinition(name='record'),
    )

    for _ in range(2):
        result = await ActivityEnvironment().run(activity, params, None)
        assert retry or getattr(result, 'result') is returned
        [payload] = PydanticAIPayloadConverter().to_payloads([result])
        loaded = TypeAdapter(CallToolResult).validate_json(payload.data)
        assert loaded.side_effects is not None
        [pending] = loaded.side_effects.enqueued
        [received] = pending.messages[0].parts
        assert isinstance(received, UnknownCapabilityPart)
        assert received.data == {'attempt': 2}
        for event in loaded.side_effects.emitted:
            assert isinstance(event, UnknownCustomEvent | UnknownCapabilityEvent)
            assert event.data == {'x': 1}
        assert len(loaded.side_effects.emitted) == 2
        messages = pending.messages
        events = list(loaded.side_effects.emitted)
