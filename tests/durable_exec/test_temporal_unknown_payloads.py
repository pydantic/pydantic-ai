"""Unknown capability parts and events keep their flat form across Temporal payloads."""

from __future__ import annotations

import json
from collections.abc import AsyncIterable, Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import NamedTuple, TypeGuard

import pytest
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, with_config

from pydantic_ai import Agent, BinaryContent, FunctionToolset, ModelRetry, RunContext, RunUsage, ToolDefinition
from pydantic_ai._enqueue import PendingMessage
from pydantic_ai._run_context import set_current_run_context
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
        _HistoryObjects,  # pyright: ignore[reportPrivateUsage]
        _ModelRequestContextResult,  # pyright: ignore[reportPrivateUsage]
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
    from pydantic_ai.durable_exec.temporal._durability import worker_registrations
    from pydantic_ai.durable_exec.temporal._model import TemporalModel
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


@dataclass
class Echo(AbstractCapability[None]):
    id: str | None = 'echo'

    @durable_operation('echo')
    async def echo(self, ctx: RunContext[None], messages: list[ModelMessage]) -> list[ModelMessage]:
        ctx.enqueue(*messages)
        return messages


class EventTuple(NamedTuple):
    event: UnknownCustomEvent
    attempt: int


@dataclass
class EventBox:
    event: UnknownCustomEvent


@dataclass
class Shapes(AbstractCapability[None]):
    """Operations that hand their argument back, so each annotation is read on the way in and on the way out."""

    id: str | None = 'shapes'
    received: list[object] = field(default_factory=list[object])

    @durable_operation('in_list')
    async def in_list(self, ctx: RunContext[None], value: list[UnknownCustomEvent]) -> list[UnknownCustomEvent]:
        self.received.append(value)
        return value

    @durable_operation('in_dict')
    async def in_dict(
        self, ctx: RunContext[None], value: dict[str, UnknownCustomEvent]
    ) -> dict[str, UnknownCustomEvent]:
        self.received.append(value)
        return value

    @durable_operation('in_tuple')
    async def in_tuple(
        self, ctx: RunContext[None], value: tuple[UnknownCustomEvent, int]
    ) -> tuple[UnknownCustomEvent, int]:
        self.received.append(value)
        return value

    @durable_operation('in_named_tuple')
    async def in_named_tuple(self, ctx: RunContext[None], value: EventTuple) -> EventTuple:
        self.received.append(value)
        return value

    @durable_operation('in_dataclass')
    async def in_dataclass(self, ctx: RunContext[None], value: EventBox) -> EventBox:
        self.received.append(value)
        return value

    @durable_operation('custom_event')
    async def custom_event(self, ctx: RunContext[None], value: UnknownCustomEvent) -> UnknownCustomEvent:
        self.received.append(value)
        return value

    @durable_operation('capability_event')
    async def capability_event(self, ctx: RunContext[None], value: UnknownCapabilityEvent) -> UnknownCapabilityEvent:
        self.received.append(value)
        return value

    @durable_operation('capability_part')
    async def capability_part(self, ctx: RunContext[None], value: UnknownCapabilityPart) -> UnknownCapabilityPart:
        self.received.append(value)
        return value

    @durable_operation('message_sequence')
    async def message_sequence(self, ctx: RunContext[None], value: Sequence[ModelMessage]) -> Sequence[ModelMessage]:
        self.received.append(value)
        return value

    @durable_operation('message_dict')
    async def message_dict(
        self, ctx: RunContext[None], value: dict[str, list[ModelMessage]]
    ) -> dict[str, list[ModelMessage]]:
        self.received.append(value)
        return value

    @durable_operation('any_object')
    async def any_object(self, ctx: RunContext[None], value: object) -> object:
        self.received.append(value)
        return value

    @durable_operation('projection')
    async def projection(
        self, ctx: RunContext[None], value: ModelRequestContextProjection
    ) -> ModelRequestContextProjection:
        self.received.append(value)
        return value

    @durable_operation('message_list')
    async def message_list(self, ctx: RunContext[None], value: list[ModelMessage]) -> list[ModelMessage]:
        self.received.append(value)
        return value

    @durable_operation('optional_message_list')
    async def optional_message_list(
        self, ctx: RunContext[None], value: list[ModelMessage] | None = None
    ) -> list[ModelMessage] | None:
        self.received.append(value)
        return value


def is_operation_result(value: object) -> TypeGuard[CapabilityOperationResult[object]]:
    return isinstance(value, CapabilityOperationResult)


def is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def temporal_durability(capability: AbstractCapability[None]) -> TemporalDurability[None]:
    agent = Agent(
        TestModel(),
        name='unknown_payloads',
        deps_type=type(None),
        capabilities=[capability, TemporalDurability[None]()],
    )
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    return durability


def dump_operation(
    durability: TemporalDurability[None],
    capability: AbstractCapability[None],
    name: str,
    arguments: dict[str, object],
) -> tuple[_CapabilityOperationParams, object]:
    """The arguments of the operation `name`, as the workflow sends them to its activity."""
    declarations = {declaration.name: declaration for declaration in collect_capability_operations(capability).values()}
    transport = _CapabilityOperationTransport(durability, declarations[name])
    return transport.dump(CapabilityOperationParams(run_context(), arguments=arguments, model_id=None))


async def run_operation(
    durability: TemporalDurability[None], name: str, wire: _CapabilityOperationParams, deps: object
) -> object:
    """Run the operation's activity on the arguments as it receives them."""
    [activity] = [
        a
        for a in durability.temporal_activities
        if (ActivityDefinition.must_from_callable(a).name or '').endswith(f'__{name}')  # pyright: ignore[reportUnknownMemberType]
    ]
    return await ActivityEnvironment().run(activity, carry(wire, _CapabilityOperationParams), deps)


async def carry_operation(messages: list[ModelMessage]) -> CapabilityOperationResult[list[ModelMessage]]:
    """Carry an operation's arguments to its activity, run it, and carry its result back."""
    capability = Echo()
    durability = temporal_durability(capability)
    wire, deps = dump_operation(durability, capability, 'echo', {'messages': messages})
    result = await run_operation(durability, 'echo', wire, deps)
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
    # `parts` is a `Sequence`, so a caller may pass a tuple.
    request = ModelRequest(parts=(part,))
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
async def test_unknown_part_in_operation_arguments_and_result(data: dict[str, object] | None) -> None:
    """Not a VCR test: it runs an activity in-process on a `TestModel`, which talks to no provider."""
    part = unknown_part(data)
    messages: list[ModelMessage] = [ModelRequest(parts=[part])]

    loaded = await carry_operation(messages)

    assert loaded.side_effects is not None
    [pending] = loaded.side_effects.enqueued
    assert isinstance(pending, PendingMessage)
    for message, expected in ((pending.messages[0], data), (loaded.value[0], {'data': data})):
        [received] = message.parts
        assert isinstance(received, UnknownCapabilityPart)
        # The operation's own result is written by runtime type, which nests the payload.
        assert received.data == expected
    assert messages[0].parts[0] is part


@dataclass
class Hooked(AbstractCapability[None]):
    """A durable hook that increments the `attempt` of the first part, only when it's positive."""

    id: str | None = 'hooked'
    received: list[object] = field(default_factory=list[object])

    @durable_operation('before_request')
    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        part = request_context.messages[0].parts[0]
        self.received.append(part)
        attempt: int = getattr(part, 'attempt', 0)
        setattr(part, 'attempt', attempt + (attempt > 0))
        return request_context


@contextmanager
def lenient_receiver_class() -> Generator[None]:
    """Register a part class that ignores keys it doesn't know."""

    @dataclass(kw_only=True)
    class Part(DataCapabilityPart, namespace='tests', name='unknown_payload_part', tag='unknown_payload_part'):
        attempt: int = 0

    try:
        yield
    finally:
        CAPABILITY_PART_TYPES.pop(PART_KIND, None)


def hook_projection(messages: list[ModelMessage]) -> ModelRequestContextProjection:
    return ModelRequestContextProjection(
        messages=messages,
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
        model_id=None,
        streaming=False,
    )


async def test_a_model_request_hook_changes_a_part_only_its_worker_knows() -> None:
    """Not a VCR test: it runs a hook's activity in-process on a `TestModel`, which talks to no provider."""
    part = unknown_part({'attempt': 2})
    messages: list[ModelMessage] = [ModelRequest(parts=[part])]
    live = ModelRequestContext(
        model=TestModel(),
        messages=messages,
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )
    given = _HistoryObjects.of(messages)
    capability = Hooked()
    durability = temporal_durability(capability)
    projection = ModelRequestContextProjection.from_context(live)
    wire, deps = dump_operation(durability, capability, 'before_request', {'request_context': projection})
    result_type = capability_operation_result_type(_ModelRequestContextResult)

    with lenient_receiver_class():
        result = await run_operation(durability, 'before_request', wire, deps)
        payloads = PydanticAIPayloadConverter().to_payloads([result])
    [loaded] = PydanticAIPayloadConverter().from_payloads(payloads, [result_type])
    value = TypeAdapter(CapabilityOperationResult[_ModelRequestContextResult]).validate_python(loaded).value
    value.apply_to_history(live, given)

    assert live.messages[0].parts[0] is part
    assert part.data == {'attempt': 2}


async def test_a_model_request_hook_is_sent_and_returns_as_it_is() -> None:
    """Not a VCR test: it runs a hook's activity in-process on a `TestModel`, which talks to no provider."""
    projection = hook_projection([ModelRequest(parts=[unknown_part({'attempt': 2})])])
    capability = Hooked()
    durability = temporal_durability(capability)
    wire, deps = dump_operation(durability, capability, 'before_request', {'request_context': projection})
    assert wire.arguments['request_context'] is projection

    with lenient_receiver_class():
        result = await run_operation(durability, 'before_request', wire, deps)

    assert is_operation_result(result)
    value = result.value
    assert isinstance(value, _ModelRequestContextResult)
    assert value.messages[0].parts[0] is capability.received[0]


def test_a_class_that_rejects_the_payload_fails_to_load() -> None:
    """Not a VCR test: it exercises Temporal's payload converter, which talks to no provider."""
    messages: list[ModelMessage] = [ModelRequest(parts=[unknown_part({'attempt': 'many'})])]

    with receiver_classes(), pytest.raises(ValidationError, match='attempt'):
        carry_request(messages)


@pytest.mark.parametrize(
    ('name', 'value', 'annotation'),
    [
        ('in_list', [UnknownCustomEvent(name=CUSTOM_NAME, data={'x': 1})], list[UnknownCustomEvent]),
        ('in_dict', {'a': UnknownCustomEvent(name=CUSTOM_NAME, data={'x': 1})}, dict[str, UnknownCustomEvent]),
        ('in_tuple', (UnknownCustomEvent(name=CUSTOM_NAME, data={'x': 1}), 1), tuple[UnknownCustomEvent, int]),
        ('in_named_tuple', EventTuple(UnknownCustomEvent(name=CUSTOM_NAME, data={'x': 1}), 1), EventTuple),
        ('in_dataclass', EventBox(UnknownCustomEvent(name=CUSTOM_NAME, data={'x': 1})), EventBox),
        ('custom_event', UnknownCustomEvent(name=CUSTOM_NAME, data={'x': 1}), UnknownCustomEvent),
        ('capability_event', UnknownCapabilityEvent(kind=EVENT_KIND, data={'x': 1}), UnknownCapabilityEvent),
        ('capability_part', unknown_part({'attempt': 2}), UnknownCapabilityPart),
    ],
)
async def test_operation_values_are_sent_as_they_are(name: str, value: object, annotation: type) -> None:
    """Not a VCR test: it runs an activity in-process on a `TestModel`, which talks to no provider."""
    capability = Shapes()
    durability = temporal_durability(capability)
    wire, deps = dump_operation(durability, capability, name, {'value': value})
    assert wire.arguments['value'] is value

    result = await run_operation(durability, name, wire, deps)

    assert is_operation_result(result)
    assert result.value is capability.received[0]
    loaded = carry(result, capability_operation_result_type(annotation))
    adapter = TypeAdapter(capability_operation_result_type(annotation))
    assert adapter.validate_python(loaded).value == value


@pytest.mark.parametrize('name', ['message_sequence', 'message_dict', 'any_object', 'projection'])
async def test_other_annotations_are_sent_as_they_are(name: str) -> None:
    """Not a VCR test: it runs an activity in-process on a `TestModel`, which talks to no provider."""
    messages: list[ModelMessage] = [ModelRequest(parts=[unknown_part({'attempt': 2})])]
    projection = hook_projection(messages)
    values: dict[str, object] = {'message_sequence': messages, 'message_dict': {'a': messages}}
    value = values.get(name, projection)
    capability = Shapes()
    durability = temporal_durability(capability)
    wire, deps = dump_operation(durability, capability, name, {'value': value})
    assert wire.arguments['value'] is value

    result = await run_operation(durability, name, wire, deps)

    assert is_operation_result(result)
    assert result.value is capability.received[0]


@pytest.mark.parametrize('name', ['message_list', 'optional_message_list'])
async def test_a_message_list_argument_reaches_the_class_that_reads_it(name: str) -> None:
    """Not a VCR test: it runs an activity in-process on a `TestModel`, which talks to no provider."""
    messages: list[ModelMessage] = [ModelRequest(parts=[unknown_part({'attempt': 2})])]
    capability = Shapes()
    durability = temporal_durability(capability)
    wire, deps = dump_operation(durability, capability, name, {'value': messages})

    with receiver_classes():
        result = await run_operation(durability, name, wire, deps)
        [received] = capability.received
        assert is_list(received)
        [message] = received
        assert isinstance(message, ModelRequest)
        [part] = message.parts
        assert isinstance(part, CAPABILITY_PART_TYPES[PART_KIND])
        assert getattr(part, 'attempt') == 2

    # The result is written as the operation returned it.
    assert is_operation_result(result)
    assert result.value is received


async def test_an_absent_message_list_argument_stays_absent() -> None:
    """Not a VCR test: it runs an activity in-process on a `TestModel`, which talks to no provider."""
    capability = Shapes()
    durability = temporal_durability(capability)
    wire, deps = dump_operation(durability, capability, 'optional_message_list', {'value': None})

    await run_operation(durability, 'optional_message_list', wire, deps)

    assert capability.received == [None]


@pytest.mark.parametrize('streamed', [False, True], ids=['request', 'request-stream'])
async def test_temporal_model_request_params(streamed: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: it captures the activity arguments `TemporalModel` builds, and talks to no provider."""
    sent: list[object] = []

    async def capture(*, args: list[object], **kwargs: object) -> ModelResponse:
        sent.append(args[0])
        return ModelResponse(parts=[TextPart('done')])

    async def handler(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
        pass  # pragma: no cover

    monkeypatch.setattr('pydantic_ai.durable_exec.temporal._model.execute_activity', capture)
    monkeypatch.setattr('pydantic_ai.durable_exec.temporal._model.workflow.in_workflow', lambda: True)
    model = TemporalModel(
        TestModel(),
        activity_name_prefix='unknown_temporal_model',
        activity_config={},
        deps_type=type(None),
        event_stream_handler=handler,
    )
    messages: list[ModelMessage] = [ModelRequest(parts=[unknown_part({'attempt': 2})])]

    if streamed:
        async with model.request_stream(messages, None, ModelRequestParameters(), run_context()):
            pass
    else:
        with set_current_run_context(run_context()):
            await model.request(messages, None, ModelRequestParameters())

    [params] = sent
    loaded = carry(params, _RequestParams)
    assert isinstance(loaded, _RequestParams)
    [part] = loaded.messages[0].parts
    assert isinstance(part, UnknownCapabilityPart)
    assert part.data == {'attempt': 2}


async def test_unknown_objects_in_a_child_workflow_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: it calls a child workflow's `run` in-process on a `TestModel`, which talks to no provider."""
    toolset = FunctionToolset[None](id='unknown_child_tools')

    @toolset.tool(metadata={'temporal': {'child_workflow': {}}})
    async def record(ctx: RunContext[None]) -> None:
        ctx.enqueue(ModelRequest(parts=[unknown_part({'attempt': 2})]))
        for event in unknown_events({'x': 1}):
            assert isinstance(event, CustomEvent | CapabilityEvent)
            await ctx.emit(event)

    agent = Agent(
        TestModel(),
        name='unknown_child',
        deps_type=type(None),
        toolsets=[toolset],
        capabilities=[TemporalDurability[None]()],
    )
    durability = TemporalDurability.from_agent(agent)
    assert durability is not None
    _, [child_workflow] = worker_registrations(durability)
    params = CallToolParams(
        name='record',
        tool_args={},
        serialized_run_context=durability.run_context_type.serialize_run_context(run_context()),
        tool_def=ToolDefinition(name='record'),
    )
    # `run` refuses to start outside a child workflow.
    monkeypatch.setattr(
        'pydantic_ai.durable_exec.temporal._operation_backend.workflow.info', lambda: SimpleNamespace(parent=object())
    )

    result = await getattr(child_workflow(), 'run')(params, None)

    [payload] = PydanticAIPayloadConverter().to_payloads([result])
    loaded = TypeAdapter(CallToolResult).validate_json(payload.data)
    assert loaded.side_effects is not None
    [pending] = loaded.side_effects.enqueued
    [received] = pending.messages[0].parts
    assert isinstance(received, UnknownCapabilityPart)
    assert received.data == {'attempt': 2}
    assert len(loaded.side_effects.emitted) == 2
    for event in loaded.side_effects.emitted:
        assert isinstance(event, UnknownCustomEvent | UnknownCapabilityEvent)
        assert event.data == {'x': 1}


class Aliased(BaseModel):
    value: int = Field(serialization_alias='theValue')


@dataclass
class Plain:
    at: datetime
    ratio: float


def payload_json(value: object) -> bytes:
    [payload] = PydanticAIPayloadConverter().to_payloads([value])
    return payload.data


@pytest.mark.parametrize(
    'value',
    [
        float('nan'),
        float('inf'),
        b'abc',
        datetime(2027, 1, 2, 3, 4, 5, 6, tzinfo=UTC),
        timedelta(days=1, seconds=2, microseconds=3),
        Decimal('1.50'),
        {1, 2},
        {1: 'one'},
        Aliased(value=1),
        Plain(at=datetime(2027, 1, 2, tzinfo=UTC), ratio=float('nan')),
    ],
    ids=['nan', 'inf', 'bytes', 'datetime', 'timedelta', 'decimal', 'set', 'int-key', 'model', 'dataclass'],
)
def test_unknown_values_are_written_as_they_are_under_data(value: object) -> None:
    """Not a VCR test: it compares Temporal payload bytes, which involves no provider."""
    part = replace(unknown_part({'field': value}), metadata={'field': value})
    events = unknown_events({'field': value})
    request_transport = _ModelRequestTransport(TemporalDurability[None](), result_type=ModelResponse)
    request, _ = request_transport.dump(
        ModelRequestParams(
            None,
            messages=[ModelRequest(parts=[part])],
            model_settings=None,
            model_request_parameters=ModelRequestParameters(),
            run_context=run_context(),
        )
    )
    event_transport = _EventStreamHandlerTransport(TemporalDurability[None]())
    event_wire, _ = event_transport.dump(event_stream_handler_params(events, run_context()))
    assert isinstance(event_wire.event, list)

    written = [json.loads(payload_json(request))['messages'][0]['parts'][0]]
    written += json.loads(payload_json(event_wire))['event']
    # Without the flat form, the live objects are written, with the payload nested under `data`.
    nested = [json.loads(payload_json(item)) for item in (part, *events)]

    for flat, item in zip(written, nested, strict=True):
        data = item.pop('data')
        # Compared as JSON text, as `nan` doesn't equal itself.
        assert json.dumps(flat, sort_keys=True) == json.dumps({**item, **data}, sort_keys=True)


@pytest.mark.parametrize('value', [object(), b'\xff'], ids=['object', 'non-utf8-bytes'])
def test_unknown_values_that_cannot_be_written_are_refused(value: object) -> None:
    """Not a VCR test: it exercises Temporal's payload converter, which talks to no provider."""
    part = unknown_part({'field': value})
    with pytest.raises(Exception) as nested:
        payload_json(part)
    with pytest.raises(type(nested.value)):
        carry_request([ModelRequest(parts=[part])])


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
