"""Tests for custom events emitted into the run event stream via `emit`."""

from __future__ import annotations

import asyncio
import sys
import textwrap
import warnings
from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, new_class
from typing import Any, ClassVar

import anyio
import pydantic
import pytest

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai._event_registry import set_replay_isolation_guard
from pydantic_ai.capabilities import AbstractCapability, Hooks
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    CUSTOM_EVENT_TYPES,
    AgentStreamEvent,
    CustomEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UnknownCustomEvent,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.run import AgentRunResultEvent

from ._inline_snapshot import snapshot
from ._timeouts import READINESS_WAIT_TIMEOUT
from .conftest import iter_message_parts


def _tool_has_answered(messages: list[ModelMessage]) -> bool:
    """Whether the tool call has already come back with something other than a retry.

    A retry is that call's own `ToolReturnPart` carrying `outcome='retried'`, so a plain
    `isinstance` check reads one as an answer and stops the model calling the tool again.
    """
    return any(part.outcome != 'retried' for part in iter_message_parts(messages, ModelRequest, ToolReturnPart))


async def _tool_then_text(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
    """Stream a `progress` tool call while the call is unanswered, then final text."""
    if not _tool_has_answered(messages):
        yield {0: DeltaToolCall(name='progress', json_args='{}', tool_call_id='call_1')}
    else:
        yield 'done'


@dataclass(kw_only=True)
class ProgressEvent(CustomEvent):
    """Reusable payload-bearing event for tool-emission tests."""

    payload: Any = None


@dataclass(kw_only=True)
class ExternalEvent(CustomEvent):
    """Reusable event for driver-code (`AgentRun.emit`) tests."""

    payload: Any = None


@dataclass(kw_only=True)
class StartingEvent(CustomEvent):
    payload: Any = None


@dataclass(kw_only=True)
class ValidatedEvent(CustomEvent):
    pass


async def _collect_events(agent: Agent[Any, str], prompt: str = 'go') -> list[AgentStreamEvent]:
    events: list[AgentStreamEvent] = []

    async def event_stream_handler(ctx: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    await agent.run(prompt, event_stream_handler=event_stream_handler)
    return events


async def test_emit_from_tool_auto_stamps_tool_call_id():
    """A `CustomEvent` emitted from a tool reaches the stream with `tool_call_id` auto-stamped."""
    agent = Agent(FunctionModel(stream_function=_tool_then_text))

    @agent.tool
    async def progress(ctx: RunContext[Any]) -> str:
        await ctx.emit(ProgressEvent(payload={'pct': 50}))
        return 'ok'

    events = await _collect_events(agent)
    custom = [event for event in events if isinstance(event, CustomEvent)]
    assert custom == snapshot([ProgressEvent(payload={'pct': 50}, tool_call_id='call_1', tool_name='progress')])


async def test_explicit_tool_call_id_preserved():
    """An explicit `tool_call_id` on the event is not overwritten by the current tool call."""
    agent = Agent(FunctionModel(stream_function=_tool_then_text))

    @agent.tool
    async def progress(ctx: RunContext[Any]) -> str:
        await ctx.emit(ProgressEvent(tool_call_id='explicit'))
        return 'ok'

    events = await _collect_events(agent)
    custom = [event for event in events if isinstance(event, CustomEvent)]
    assert custom == snapshot([ProgressEvent(tool_call_id='explicit')])


async def test_emit_from_capability_hook():
    """A `CustomEvent` emitted from a capability hook (workflow-side) reaches the stream, un-stamped."""

    async def only_text(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'done'

    @dataclass
    class EmitCapability(AbstractCapability[Any]):
        @property
        def _emits_app_events(self) -> bool:
            return True

        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            await ctx.emit(StartingEvent(payload='before request'))
            return request_context

    agent = Agent(FunctionModel(stream_function=only_text), capabilities=[EmitCapability()])

    events = await _collect_events(agent)
    custom = [event for event in events if isinstance(event, CustomEvent)]
    assert custom == snapshot([StartingEvent(payload='before request')])


async def test_agent_run_emit_event():
    """Code driving `agent.iter()` can inject events via `AgentRun.emit`."""

    async def only_text(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'done'

    agent = Agent(FunctionModel(stream_function=only_text))

    collected: list[AgentStreamEvent] = []
    async with agent.iter('go') as run:
        await run.emit(ExternalEvent(payload={'source': 'bus'}))
        async for node in run:
            if Agent.is_model_request_node(node):
                async with node.stream(run.ctx) as stream:
                    async for event in stream:
                        collected.append(event)

    custom = [event for event in collected if isinstance(event, CustomEvent)]
    assert custom == snapshot([ExternalEvent(payload={'source': 'bus'})])


async def test_agent_run_emit_event_after_end_rejected():
    """Emitting after the run has ended fails loudly instead of silently never delivering."""

    def only_text(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='done')])

    agent = Agent(FunctionModel(only_text))
    async with agent.iter('go') as run:
        async for _ in run:
            pass
        with pytest.raises(UserError, match='cannot be called after the run has ended'):
            await run.emit(ExternalEvent())


async def test_agent_run_emit_event_before_call_tools_stream():
    """Events emitted between nodes drain at the start of the next response-handling stream."""
    agent = Agent(FunctionModel(stream_function=_tool_then_text))

    @agent.tool
    def progress(ctx: RunContext[Any]) -> str:
        return 'ok'

    collected: list[AgentStreamEvent] = []
    async with agent.iter('go') as run:
        async for node in run:
            if Agent.is_model_request_node(node):
                async with node.stream(run.ctx) as request_stream:
                    async for _ in request_stream:
                        pass
            elif Agent.is_call_tools_node(node):
                await run.emit(ExternalEvent())
                async with node.stream(run.ctx) as stream:
                    async for event in stream:
                        collected.append(event)

    # The custom event drains before the node's own events.
    assert [event.event_kind for event in collected[:2]] == snapshot(['custom', 'function_tool_call'])


async def test_emit_from_output_validator():
    """An event emitted after the last framework event (from an output validator) still surfaces."""

    async def only_text(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'done'

    agent = Agent(FunctionModel(stream_function=only_text))

    @agent.output_validator
    async def validate(ctx: RunContext[Any], output: str) -> str:
        await ctx.emit(ValidatedEvent())
        return output

    events = await _collect_events(agent)
    custom = [event for event in events if isinstance(event, CustomEvent)]
    assert custom == snapshot([ValidatedEvent()])


async def test_custom_events_excluded_from_stream_output():
    """Pending custom events don't disturb `stream_output`, which only reflects model response events."""
    agent = Agent(FunctionModel(stream_function=_tool_then_text))

    @agent.tool
    async def progress(ctx: RunContext[Any]) -> str:
        await ctx.emit(ProgressEvent())
        return 'ok'

    outputs: list[str] = []
    async with agent.iter('go') as run:
        await run.emit(ExternalEvent())
        async for node in run:
            if Agent.is_model_request_node(node):
                async with node.stream(run.ctx) as stream:
                    async for output in stream.stream_output(debounce_by=None):
                        outputs.append(output)

    assert outputs[-1] == 'done'


async def test_surfaced_via_run_stream_events():
    """Custom events surface through `run_stream_events`."""
    agent = Agent(FunctionModel(stream_function=_tool_then_text))

    @agent.tool
    async def progress(ctx: RunContext[Any]) -> str:
        await ctx.emit(ProgressEvent(payload={'pct': 50}))
        return 'ok'

    events: list[AgentStreamEvent | AgentRunResultEvent[str]] = []
    async with agent.run_stream_events('go') as stream:
        async for event in stream:
            events.append(event)

    custom = [event for event in events if isinstance(event, CustomEvent)]
    assert custom == snapshot([ProgressEvent(payload={'pct': 50}, tool_call_id='call_1', tool_name='progress')])


async def test_surfaced_via_run_stream():
    """Custom events surface through the `run_stream` event stream handler."""
    events: list[AgentStreamEvent] = []

    async def event_stream_handler(ctx: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    agent = Agent(FunctionModel(stream_function=_tool_then_text))

    @agent.tool
    async def progress(ctx: RunContext[Any]) -> str:
        await ctx.emit(ProgressEvent(payload={'pct': 50}))
        return 'ok'

    async with agent.run_stream('go', event_stream_handler=event_stream_handler) as result:
        assert await result.get_output() == 'done'

    custom = [event for event in events if isinstance(event, CustomEvent)]
    assert custom == snapshot([ProgressEvent(payload={'pct': 50}, tool_call_id='call_1', tool_name='progress')])


async def test_emit_without_buffer_raises():
    """A `RunContext` not backed by a running agent has nowhere to emit to."""
    ctx = RunContext[Any](deps=None, model=FunctionModel(stream_function=_tool_then_text), usage=None)  # type: ignore[arg-type]
    with pytest.raises(UserError, match='`emit` is only available during an agent run'):
        await ctx.emit(ProgressEvent())


def test_serialization_round_trip():
    """A `CustomEvent` round-trips through the `AgentStreamEvent` discriminated union."""
    adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    event = ProgressEvent(payload={'pct': 50, 'label': 'halfway'}, tool_call_id='call_1')
    dumped = adapter.dump_python(event)
    assert dumped == snapshot(
        {
            'name': 'progress',
            'payload': {'pct': 50, 'label': 'halfway'},
            'tool_call_id': 'call_1',
            'tool_name': None,
            'event_kind': 'custom',
        }
    )
    assert adapter.validate_python(dumped) == event


def test_custom_event_requires_name():
    """`name` has a static-only default (so typed subclasses don't require it); it can't end up empty."""
    with pytest.raises(UserError, match='A custom event requires a `name`'):
        UnknownCustomEvent(name='', data={'x': 1})


def test_custom_event_base_not_instantiable():
    """`CustomEvent` is the family base; payloads are carried by typed subclasses."""
    with pytest.raises(UserError, match='`CustomEvent` is a base class'):
        CustomEvent(name='x')


@dataclass(kw_only=True)
class UploadProgressEvent(CustomEvent):
    done: int
    total: int


@dataclass(kw_only=True)
class RenamedEvent(CustomEvent, name='sync_renamed'):
    label: str


def test_typed_subclass_round_trip():
    """A typed subclass round-trips through the union back to its own class, payload as its own fields."""
    adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    event = UploadProgressEvent(done=3, total=9)
    assert event.name == 'upload_progress'
    dumped = adapter.dump_python(event)
    assert dumped == snapshot(
        {
            'name': 'upload_progress',
            'tool_call_id': None,
            'tool_name': None,
            'event_kind': 'custom',
            'done': 3,
            'total': 9,
        }
    )
    revalidated = adapter.validate_python(dumped)
    assert isinstance(revalidated, UploadProgressEvent)
    assert revalidated == event


def test_typed_subclass_explicit_name():
    """A `name` class argument overrides the class-name-derived event name."""
    event = RenamedEvent(label='x')
    assert event.name == 'sync_renamed'


def test_typed_subclass_to_payload():
    """`to_payload` returns the subclass's own fields, excluding the envelope."""
    assert UploadProgressEvent(done=3, total=9).to_payload() == {'done': 3, 'total': 9}
    assert ProgressEvent(payload={'pct': 50}, tool_call_id='call_1').to_payload() == {'payload': {'pct': 50}}


def test_duplicate_event_name_rejected():
    """Registering a second event class under an existing name fails at class definition."""
    with pytest.raises(UserError, match="Duplicate custom event name 'upload_progress'"):

        @dataclass(kw_only=True)
        class _ConflictingEvent(CustomEvent, name='upload_progress'):
            pass


def test_instance_name_override_rejected():
    """A per-instance `name` override on a typed subclass would misroute (de)serialization."""
    with pytest.raises(UserError, match="serializes under its registered name 'upload_progress'"):
        UploadProgressEvent(done=1, total=2, name='other')


def test_reserved_name_rejected():
    """The family schema's synthetic tags can't be claimed by an event class."""
    with pytest.raises(UserError, match="Custom event name '__unknown__' is reserved"):

        @dataclass(kw_only=True)
        class ReservedEvent(CustomEvent, name='__unknown__'):
            pass


def test_envelope_field_shadowing_rejected():
    """Payload fields can't shadow envelope fields like `data`, the untyped payload carrier."""
    with pytest.raises(UserError, match='reserved for the event envelope: data'):

        @dataclass(kw_only=True)
        class ShadowingEvent(CustomEvent):
            data: Any = None


def test_ui_flag_defaults_to_forwarding_and_is_inherited():
    """`ui` defaults to `True`, `ui=False` opts out, and subclasses inherit the setting."""

    @dataclass(kw_only=True)
    class ForwardedEvent(CustomEvent):
        pass

    @dataclass(kw_only=True)
    class InternalEvent(CustomEvent, ui=False):
        pass

    @dataclass(kw_only=True)
    class InternalChildEvent(InternalEvent, name='internal_child'):
        pass

    assert ForwardedEvent.ui is True
    assert InternalEvent(name='internal').ui is False
    assert InternalChildEvent.ui is False
    # Opting one class out must not move the default for every other event.
    assert CustomEvent.ui is True
    assert ForwardedEvent.ui is True


def test_ui_flag_is_not_serialized():
    """`ui` is a class-level setting, so it never appears on the wire, and survives a round trip."""

    @dataclass(kw_only=True)
    class RoundTrippedInternalEvent(CustomEvent, name='round_tripped_internal', ui=False):
        done: int

    adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    dumped = adapter.dump_python(RoundTrippedInternalEvent(done=1), mode='json')
    assert 'ui' not in dumped
    restored = adapter.validate_python(dumped)
    assert isinstance(restored, RoundTrippedInternalEvent)
    assert restored.ui is False


def test_ui_attribute_shadowing_rejected():
    """A `ui` attribute would decide its own event's forwarding, so declaring one is rejected.

    Pyright independently rejects the payload-field spelling as an incompatible override, hence the
    ignore below. It accepts the `ClassVar` one, which is exactly why the runtime check has to cover
    both: static typing catches only half of this.
    """
    with pytest.raises(UserError, match='declares a `ui` attribute'):

        @dataclass(kw_only=True)
        class UiShadowingEvent(CustomEvent):
            ui: str = ''  # pyright: ignore[reportIncompatibleVariableOverride]

    with pytest.raises(UserError, match='declares a `ui` attribute'):

        @dataclass(kw_only=True)
        class UiClassVarShadowingEvent(CustomEvent):
            ui: ClassVar[bool] = False


def test_shared_base_contributes_its_fields():
    """A dataclass base holding fields common to a family reaches the payload and the wire."""

    @dataclass(kw_only=True)
    class AppEventBase(CustomEvent, abstract=True):
        request_id: str

    @dataclass(kw_only=True)
    class ShardSyncedEvent(AppEventBase):
        done: int

    event = ShardSyncedEvent(request_id='r1', done=3)
    assert event.to_payload() == snapshot({'request_id': 'r1', 'done': 3})

    adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    restored = adapter.validate_python(adapter.dump_python(event, mode='json'))
    assert restored == snapshot(ShardSyncedEvent(request_id='r1', done=3))


def test_abstract_base_is_not_registered_and_cannot_be_emitted():
    """`abstract=True` keeps a fields-only base out of the registry and out of the stream."""

    @dataclass(kw_only=True)
    class SharedBase(CustomEvent, abstract=True):
        request_id: str = 'r'

    @dataclass(kw_only=True)
    class ConcreteChildEvent(SharedBase):
        pass

    assert 'shared_base' not in CUSTOM_EVENT_TYPES
    assert CUSTOM_EVENT_TYPES['concrete_child'] is ConcreteChildEvent
    # `abstract` describes the class it's declared on, never the subclasses it exists to serve.
    assert ConcreteChildEvent.__dict__.get('_abstract') is None
    ConcreteChildEvent()

    with pytest.raises(UserError, match='is declared `abstract=True`'):
        SharedBase()


def test_undecorated_base_with_fields_rejected():
    """A base whose fields `@dataclass` would ignore is rejected, rather than silently dropped."""

    class UndecoratedBase(CustomEvent, abstract=True):
        shared: str = 'x'

    with pytest.raises(UserError, match='declares fields but is not a dataclass'):

        @dataclass(kw_only=True)
        class LeafEvent(UndecoratedBase):
            done: int = 0


def test_undecorated_base_with_only_class_vars_allowed():
    """A `ClassVar` isn't payload, so a settings-only mixin doesn't need to be a dataclass."""

    class MarkerMixin(CustomEvent, abstract=True):
        marker: ClassVar[str] = 'm'

    @dataclass(kw_only=True)
    class MarkedEvent(MarkerMixin):
        done: int = 0

    assert MarkedEvent(done=1).to_payload() == snapshot({'done': 1})
    assert MarkedEvent.marker == 'm'


def test_undecorated_base_with_evaluated_class_vars_allowed():
    """The `ClassVar` check reads an evaluated annotation too, not just the source-text form.

    This module uses `from __future__ import annotations`, so every annotation in it arrives as a
    string. A module without it hands over the real `ClassVar` object instead, which is the other
    branch of the check. `dont_inherit=True` is what makes that happen here: `exec` otherwise
    compiles with the calling module's future statements, string annotations included.
    """
    namespace: dict[str, Any] = {'CustomEvent': CustomEvent, 'dataclass': dataclass, 'ClassVar': ClassVar}
    source = textwrap.dedent(
        """
        class EvaluatedMarkerMixin(CustomEvent, abstract=True):
            marker: ClassVar[str] = 'm'

        @dataclass(kw_only=True)
        class EvaluatedMarkedEvent(EvaluatedMarkerMixin):
            done: int = 0
        """
    )
    try:
        exec(compile(source, '<evaluated_class_vars>', 'exec', dont_inherit=True), namespace)
        event_cls: type[CustomEvent] = namespace['EvaluatedMarkedEvent']
        event = event_cls(done=1)  # pyright: ignore[reportCallIssue]
        assert event.to_payload() == snapshot({'done': 1})
        assert getattr(event_cls, 'marker') == 'm'
    finally:
        CUSTOM_EVENT_TYPES.pop('evaluated_marked', None)


def test_slotted_event_class():
    """`@dataclass(slots=True)` recreates the class; the recreated class keeps its registered name."""

    @dataclass(kw_only=True, slots=True)
    class SlottedCustomEvent(CustomEvent):
        value: int

    assert SlottedCustomEvent(value=1).name == 'slotted_custom'


def test_redefined_event_class_replaces_registration():
    """Re-executing the same class definition (notebook cell re-run, reload) replaces, not errors."""

    def define() -> CustomEvent:
        @dataclass(kw_only=True)
        class RedefinedEvent(CustomEvent):
            value: int

        return RedefinedEvent(value=1)

    first, second = define(), define()
    assert type(first) is not type(second)
    assert second.name == 'redefined'
    adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    assert type(adapter.validate_python({'event_kind': 'custom', 'name': 'redefined', 'value': 1})) is type(second)


def _define_report_event(fields: dict[str, type], defaults: dict[str, object]) -> type[CustomEvent]:
    """Define `ReportEvent` in this module with `fields`, as an edited class defined again would be."""

    def body(namespace: dict[str, Any]) -> None:
        namespace.update({'__module__': __name__, '__annotations__': dict(fields), **defaults})

    cls = new_class('ReportEvent', (CustomEvent,), {}, body)
    assert issubclass(cls, CustomEvent)
    return dataclass(kw_only=True)(cls)


def test_an_event_made_before_its_class_was_redefined_with_other_fields_is_saved_as_it_is():
    """An event whose class was defined again with an added field is saved with its own fields, as parts are (#19736).

    Custom events go through a family schema with no late-registration config, so this covers that path too.
    Not a VCR test: it's about class registration and schema building, and makes no model request.
    """
    old = _define_report_event({'note': str}, {})(note='kept')  # pyright: ignore[reportCallIssue]
    new_cls = _define_report_event({'note': str, 'count': int}, {'count': 0})
    try:
        adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
        dumped = adapter.dump_python(old, mode='json')
        assert dumped['name'] == 'report'
        assert dumped['note'] == 'kept'
        assert 'count' not in dumped
        reloaded = adapter.validate_python(dumped)
        assert type(reloaded) is new_cls
        assert (getattr(reloaded, 'note'), getattr(reloaded, 'count')) == ('kept', 0)
    finally:
        CUSTOM_EVENT_TYPES.pop('report', None)


def test_replay_isolation_keeps_the_canonical_event_class():
    """A durable runtime re-executing app modules doesn't hand the host a class it can't recognize.

    Temporal's workflow sandbox re-runs the module that defines an event class while sharing
    `pydantic_ai` with the host process, so without this the sandbox's copy would take over the
    registry and the host would decode payloads into a class its own `isinstance` checks miss.
    Instances of the copy still serialize exactly, because the family schema canonicalizes them.
    """

    def define() -> Any:
        @dataclass(kw_only=True)
        class IsolatedEvent(CustomEvent):
            value: int

        return IsolatedEvent

    host_cls = define()
    isolated = True
    set_replay_isolation_guard(lambda: isolated)
    try:
        copy_cls = define()
        assert copy_cls is not host_cls
        adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)

        # The copy serializes as the registered class, without a `PydanticSerializationUnexpectedValue`.
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            wire = adapter.dump_python(copy_cls(value=1), mode='json')
        assert wire == {
            'name': 'isolated',
            'tool_call_id': None,
            'tool_name': None,
            'event_kind': 'custom',
            'value': 1,
        }
        # And validates back into the class the host imported, so `isinstance` holds on both sides.
        assert isinstance(adapter.validate_python(wire), host_cls)

        # Outside the isolated re-execution, a redefinition still replaces the registration.
        isolated = False
        assert isinstance(adapter.validate_python(wire), host_cls)
        replacement = define()
        assert type(pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent).validate_python(wire)) is replacement
    finally:
        set_replay_isolation_guard(lambda: False)
        CUSTOM_EVENT_TYPES.pop('isolated', None)


def test_replay_isolation_canonicalizes_an_init_false_field():
    """A field the constructor won't accept is assigned onto the canonical copy, not dropped.

    Passing every field as a keyword argument raises `TypeError` for an `init=False` field, which
    Pydantic downgrades to a serializer warning and falls back from — restoring the exact
    `PydanticSerializationUnexpectedValue` noise canonicalization exists to avoid, under
    `filterwarnings = ["error"]` a hard failure. Dropping the field instead would only be lossless
    for a value `__post_init__` can recompute, so the value is carried over.
    """

    def define() -> Any:
        @dataclass(kw_only=True)
        class InitFalseEvent(CustomEvent):
            done: int = 0
            recorded: str = field(init=False, default='')

        return InitFalseEvent

    host_cls = define()
    isolated = True
    set_replay_isolation_guard(lambda: isolated)
    try:
        copy_cls = define()
        assert copy_cls is not host_cls
        instance = copy_cls(done=3)
        # Not derivable from `done`, so a dropped field would come back as its default.
        instance.recorded = 'carried'
        adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            wire = adapter.dump_python(instance, mode='json')
        assert wire == snapshot(
            {
                'name': 'init_false',
                'tool_call_id': None,
                'tool_name': None,
                'event_kind': 'custom',
                'done': 3,
                'recorded': 'carried',
            }
        )
        assert isinstance(adapter.validate_python(wire), host_cls)
    finally:
        set_replay_isolation_guard(lambda: False)
        CUSTOM_EVENT_TYPES.pop('init_false', None)


def test_class_first_registered_in_a_sandbox_keeps_no_module(monkeypatch: pytest.MonkeyPatch):
    """A class first registered under a replay isolation guard doesn't leave its module to resolve annotations with.

    Not a VCR test: it's about class registration and schema building, and makes no model request.
    """
    module = ModuleType('sandbox_only_module')
    monkeypatch.setitem(sys.modules, module.__name__, module)
    source = textwrap.dedent("""
        from __future__ import annotations
        from dataclasses import dataclass
        from typing import Any
        from pydantic_ai.messages import CustomEvent

        @dataclass(kw_only=True)
        class SandboxOnlyEvent(CustomEvent, name='sandbox_only'):
            payload: Any = None
    """)
    set_replay_isolation_guard(lambda: True)
    try:
        exec(source, module.__dict__)
        monkeypatch.delitem(sys.modules, module.__name__)
        with pytest.warns(UserWarning, match="SandboxOnlyEvent .* can't be built"):
            pydantic.TypeAdapter(CustomEvent)
    finally:
        set_replay_isolation_guard(lambda: False)
        CUSTOM_EVENT_TYPES.pop('sandbox_only', None)


def test_host_build_does_not_borrow_a_recorded_module(monkeypatch: pytest.MonkeyPatch):
    """Without a replay isolation guard, a class whose module left `sys.modules` degrades instead of borrowing it.

    Not a VCR test: it's about class registration and schema building, and makes no model request.
    """
    module = ModuleType('host_recorded_module')
    monkeypatch.setitem(sys.modules, module.__name__, module)
    source = textwrap.dedent("""
        from __future__ import annotations
        from dataclasses import dataclass
        from typing import Any
        from pydantic_ai.messages import CustomEvent

        @dataclass(kw_only=True)
        class HostRecordedEvent(CustomEvent, name='host_recorded'):
            payload: Any = None
    """)
    try:
        exec(source, module.__dict__)
        monkeypatch.delitem(sys.modules, module.__name__)
        with pytest.warns(UserWarning, match="HostRecordedEvent .* can't be built"):
            pydantic.TypeAdapter(CustomEvent)
    finally:
        CUSTOM_EVENT_TYPES.pop('host_recorded', None)


def test_base_from_a_module_stand_in_that_takes_no_weak_reference(monkeypatch: pytest.MonkeyPatch):
    """A class registers when a base's `__module__` names a `sys.modules` entry that isn't a module.

    Not a VCR test: it's about class registration, and makes no model request.
    """

    class StandIn:
        # Leaves out `__weakref__`.
        __slots__ = ('__dict__',)

    monkeypatch.setitem(sys.modules, 'stand_in_module', StandIn())

    class Mixin:
        pass

    Mixin.__module__ = 'stand_in_module'
    try:

        @dataclass(kw_only=True)
        class MixedInEvent(CustomEvent, Mixin, name='mixed_in'):
            done: int = 0

        assert CUSTOM_EVENT_TYPES['mixed_in'] is MixedInEvent
    finally:
        CUSTOM_EVENT_TYPES.pop('mixed_in', None)


async def test_event_delivered_while_tool_still_running():
    """An emitted event reaches stream consumers while the emitting tool is still executing.

    The tool blocks until the handler has seen the event, so delivery that only happened at the
    tool's completion would deadlock (and trip the timeout) instead of passing.
    """
    received = asyncio.Event()
    agent = Agent(FunctionModel(stream_function=_tool_then_text))

    @agent.tool
    async def progress(ctx: RunContext[Any]) -> str:
        await ctx.emit(ProgressEvent(payload={'done': 1}))
        await asyncio.wait_for(received.wait(), timeout=5)
        return 'ok'

    async def handler(ctx: RunContext[Any], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            if isinstance(event, CustomEvent) and event.name == 'progress':
                received.set()

    await agent.run('go', event_stream_handler=handler)
    assert received.is_set()


async def test_event_delivered_while_tool_still_running_with_ordered_events():
    """`parallel_ordered_events` defers tool *result* events, not emitted run events.

    DBOS defaults to this mode, so a tool that emits and then waits on delivery — the pattern the
    test above pins for the default mode — has to work here too. Deferring the whole drain until the
    segment completes would deadlock this tool against its own event.
    """
    received = asyncio.Event()
    agent = Agent(FunctionModel(stream_function=_tool_then_text))

    @agent.tool
    async def progress(ctx: RunContext[Any]) -> str:
        await ctx.emit(ProgressEvent(payload={'done': 1}))
        await asyncio.wait_for(received.wait(), timeout=5)
        return 'ok'

    async def handler(ctx: RunContext[Any], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            if isinstance(event, CustomEvent) and event.name == 'progress':
                received.set()

    with Agent.parallel_tool_call_execution_mode('parallel_ordered_events'):
        await agent.run('go', event_stream_handler=handler)
    assert received.is_set()


async def test_events_emitted_while_consumer_handles_a_sibling_result_are_delivered_in_order():
    """Events a tool emits while the consumer handles a sibling's result reach it in order, while the tool still runs.

    `fast` returns at once. `slow` emits its two events only while the handler is suspended on `fast`'s result, then
    blocks until the handler has seen both, so holding them back until `slow` completes would hang instead of passing.
    """

    async def two_tools_then_text(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if not _tool_has_answered(messages):
            yield {
                0: DeltaToolCall(name='fast', json_args='{}', tool_call_id='call_fast'),
                1: DeltaToolCall(name='slow', json_args='{}', tool_call_id='call_slow'),
            }
        else:
            yield 'done'

    fast_result_seen = anyio.Event()
    slow_emitted = anyio.Event()
    all_progress_seen = anyio.Event()
    progress: list[str] = []
    agent = Agent(FunctionModel(stream_function=two_tools_then_text), deps_type=type(None))

    @agent.tool_plain
    async def fast() -> str:
        return 'fast'

    @agent.tool
    async def slow(ctx: RunContext[None]) -> str:
        await fast_result_seen.wait()
        await ctx.emit(ProgressEvent(payload='first'))
        await ctx.emit(ProgressEvent(payload='second'))
        slow_emitted.set()
        await all_progress_seen.wait()
        return 'slow'

    async def handler(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            if isinstance(event, FunctionToolResultEvent) and event.tool_call_id == 'call_fast':
                fast_result_seen.set()
                await slow_emitted.wait()
            elif isinstance(event, ProgressEvent):
                progress.append(event.payload)
                if len(progress) == 2:
                    all_progress_seen.set()

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await agent.run('go', event_stream_handler=handler)
    assert progress == ['first', 'second']


async def test_typed_subclass_emitted_from_tool():
    """A typed subclass emitted from a tool is stamped like any custom event and keeps its type."""
    agent = Agent(FunctionModel(stream_function=_tool_then_text))

    @agent.tool
    async def progress(ctx: RunContext[Any]) -> str:
        await ctx.emit(UploadProgressEvent(done=1, total=2))
        return 'ok'

    events = await _collect_events(agent)
    custom = [event for event in events if isinstance(event, UploadProgressEvent)]
    assert custom == snapshot([UploadProgressEvent(done=1, total=2, tool_call_id='call_1', tool_name='progress')])


async def test_emit_returns_same_typed_instance():
    """`emit` returns the passed instance under its own type, so payload fields typecheck without casts."""
    agent = Agent(FunctionModel(stream_function=_tool_then_text))
    payloads: list[Any] = []

    @agent.tool
    async def progress(ctx: RunContext[Any]) -> str:
        original = ProgressEvent(payload={'pct': 50})
        event = await ctx.emit(original)
        # `event` is typed `ProgressEvent`, not bare `CustomEvent`: accessing the payload field
        # is the pyright-checked claim here.
        payloads.append(event.payload)
        assert event is original
        return 'ok'

    await _collect_events(agent)
    assert payloads == [{'pct': 50}]


def test_undecorated_subclass_rejected():
    """Forgetting `@dataclass` fails loudly at construction and validation instead of dropping payload."""

    class ForgotDecoratorEvent(CustomEvent):
        done: int

    try:
        with pytest.raises(UserError, match='must be decorated with `@dataclass`'):
            ForgotDecoratorEvent()

        # The guard surfaces as itself rather than being folded into a `ValidationError`: pydantic
        # converts `ValueError`, not the `RuntimeError` a `UserError` is. A missing decorator is a
        # mistake in the event class, not in the data being validated, so naming it directly is right.
        adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
        with pytest.raises(UserError, match='must be decorated with `@dataclass`'):
            adapter.validate_python({'event_kind': 'custom', 'name': 'forgot_decorator', 'done': 3})
    finally:
        # The broken class must not stay registered: adapters built by later tests would embed it.
        del CUSTOM_EVENT_TYPES['forgot_decorator']


def test_empty_derived_name_rejected():
    """A class name that derives an empty event name is rejected at definition, not at first use."""
    with pytest.raises(UserError, match='derives an empty name'):

        class Event(CustomEvent):  # pyright: ignore[reportUnusedClass]
            pass


def test_post_init_cannot_corrupt_name():
    """A subclass `__post_init__` reassigning the registered `name` is caught by the re-run guard."""

    @dataclass(kw_only=True)
    class CorruptingEvent(CustomEvent):
        def __post_init__(self) -> None:
            self.name = 'corrupted'

    with pytest.raises(UserError, match="registered name 'corrupting'"):
        CorruptingEvent()


def test_forward_referenced_payload_annotation():
    """An event payload field may reference a class defined later in the module (PEP 649 lazy annotations).

    Below Python 3.14, annotations in a no-`__future__` module evaluate eagerly at class creation, so
    the deferred reference only exists on 3.14+; the classes are built from source to keep this module
    importable everywhere.
    """
    if sys.version_info < (3, 14):
        pytest.skip('deferred (PEP 649) annotations require Python 3.14+')
    namespace: dict[str, Any] = {'CustomEvent': CustomEvent, 'dataclass': dataclass}
    try:
        exec(
            textwrap.dedent(
                """
                @dataclass(kw_only=True)
                class DeferredRefEvent(CustomEvent):
                    ref: DefinedLater

                @dataclass
                class DefinedLater:
                    value: int
                """
            ),
            namespace,
        )
        event = namespace['DeferredRefEvent'](ref=namespace['DefinedLater'](value=1))
        assert event.name == 'deferred_ref'
        assert event.ref.value == 1
    finally:
        # The class's annotation only resolves inside the exec namespace; unregister it so adapters
        # built by later tests don't try (and fail) to build a schema for it.
        CUSTOM_EVENT_TYPES.pop('deferred_ref', None)


async def test_event_stream_position_relative_to_framework_events():
    """A tool-emitted event lands between that call's tool-call and tool-result framework events."""
    agent = Agent(FunctionModel(stream_function=_tool_then_text))

    @agent.tool
    async def progress(ctx: RunContext[Any]) -> str:
        await ctx.emit(ProgressEvent())
        return 'ok'

    events = await _collect_events(agent)
    assert [event.event_kind for event in events] == snapshot(
        [
            'part_start',
            'part_end',
            'function_tool_call',
            'custom',
            'function_tool_result',
            'part_start',
            'final_result',
            'part_end',
        ]
    )


async def test_emission_before_model_retry_is_delivered():
    """An event emitted before the tool raises `ModelRetry` still reaches the stream, once per attempt."""
    attempts = 0
    agent = Agent(FunctionModel(stream_function=_tool_then_text))

    @agent.tool
    async def progress(ctx: RunContext[Any]) -> str:
        nonlocal attempts
        attempts += 1
        await ctx.emit(ProgressEvent(payload=attempts))
        if attempts == 1:
            raise ModelRetry('try again')
        return 'ok'

    events = await _collect_events(agent)
    assert [event.payload for event in events if isinstance(event, ProgressEvent)] == [1, 2]


async def test_emission_before_fatal_tool_error_is_delivered():
    """An event emitted before the tool raises a fatal error reaches consumers before the run fails."""
    agent = Agent(FunctionModel(stream_function=_tool_then_text))

    @agent.tool
    async def progress(ctx: RunContext[Any]) -> str:
        await ctx.emit(ProgressEvent(payload='before-crash'))
        raise RuntimeError('tool crashed')

    events: list[AgentStreamEvent] = []

    async def handler(ctx: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    with pytest.raises(RuntimeError, match='tool crashed'):
        await agent.run('go', event_stream_handler=handler)
    assert [event.payload for event in events if isinstance(event, ProgressEvent)] == ['before-crash']


@pytest.mark.parametrize('error_hook', [False, True], ids=['opened-lazily', 'opened-before-handover'])
async def test_emission_before_a_model_stream_fails_to_open_is_delivered(error_hook: bool):
    """An event emitted in `before_model_request` reaches the consumer before the stream's failure to open.

    Without an `on_model_request_error` hook the stream opens on the consumer's first pull. With one, it's opened
    before it's handed over; when the hook re-raises, the consumer still gets the stream, which raises the failure
    once iterated, after the buffered event.
    """

    async def fails_to_open(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise RuntimeError('cannot open')
        yield ''  # pragma: no cover

    async def announce(ctx: RunContext[None], request_context: ModelRequestContext) -> ModelRequestContext:
        await ctx.emit(StartingEvent(payload='before request'))
        return request_context

    async def reraise(
        ctx: RunContext[None], *, request_context: ModelRequestContext, error: Exception
    ) -> ModelResponse:
        raise error

    hooks = Hooks[None](before_model_request=announce, model_request_error=reraise if error_hook else None)
    agent = Agent(FunctionModel(stream_function=fails_to_open), deps_type=type(None), capabilities=[hooks])
    events: list[AgentStreamEvent] = []

    async def handler(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    with pytest.raises(RuntimeError, match='cannot open'):
        await agent.run('go', event_stream_handler=handler)
    assert events == snapshot([StartingEvent(payload='before request')])


def test_unknown_event_name_with_payload_degrades():
    """An event dict with an unregistered name and payload fields validates as `UnknownCustomEvent`.

    Nothing is dropped: the payload rides in `data`, and re-serialization re-flattens it so a
    downstream consumer that has the defining module imported recovers the typed event.
    """
    adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    wire = {
        'event_kind': 'custom',
        'name': 'their_typed_event',
        'progress': 0.5,
        'stage': 'fetching',
    }
    with pytest.warns(UserWarning, match="Unknown event name 'their_typed_event'"):
        event = adapter.validate_python(wire)
    assert event == snapshot(UnknownCustomEvent(name='their_typed_event', data={'progress': 0.5, 'stage': 'fetching'}))
    assert isinstance(event, UnknownCustomEvent)
    assert event.to_payload() == {'progress': 0.5, 'stage': 'fetching'}

    redumped = adapter.dump_python(event)
    assert redumped == snapshot(
        {
            'progress': 0.5,
            'stage': 'fetching',
            'name': 'their_typed_event',
            'tool_call_id': None,
            'tool_name': None,
            'event_kind': 'custom',
        }
    )


def test_unknown_event_name_with_nested_data_preserved():
    """A wire event whose only payload field is named `data` round-trips with that nesting intact.

    The envelope's `data` slot holds the gathered payload, so the event's own `data` field nests
    inside it rather than becoming the envelope's — otherwise re-serialization would promote the
    nested mapping's entries to top-level fields.
    """
    adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    wire = {'event_kind': 'custom', 'name': 'quick_status', 'data': {'stage': 'fetching'}}
    with pytest.warns(UserWarning, match="Unknown event name 'quick_status'"):
        event = adapter.validate_python(wire)
    assert event == snapshot(UnknownCustomEvent(name='quick_status', data={'data': {'stage': 'fetching'}}))
    redumped = adapter.dump_python(event)
    assert {k: v for k, v in redumped.items() if k in wire} == wire


def test_unknown_event_without_payload_fields():
    """An unregistered event that carries no payload fields leaves the envelope's `data` empty."""
    adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    wire = {'event_kind': 'custom', 'name': 'unseen_bare'}
    with pytest.warns(UserWarning, match="Unknown event name 'unseen_bare'"):
        event = adapter.validate_python(wire)
    assert event == snapshot(UnknownCustomEvent(name='unseen_bare', data=None))
    assert adapter.dump_python(event) == snapshot(
        {'name': 'unseen_bare', 'tool_call_id': None, 'tool_name': None, 'event_kind': 'custom', 'data': None}
    )


def test_unknown_event_data_key_collision_round_trips():
    """An unknown wire dict carrying both payload fields and its own `data` key keeps both.

    The envelope nests the original `data` value inside the gathered payload, and re-serialization
    restores the exact original wire dict.
    """
    adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    wire = {'event_kind': 'custom', 'name': 'unseen_collision', 'data': 1, 'extra': 2}
    with pytest.warns(UserWarning, match="Unknown event name 'unseen_collision'"):
        event = adapter.validate_python(wire)
    assert event == snapshot(UnknownCustomEvent(name='unseen_collision', data={'extra': 2, 'data': 1}))
    redumped = adapter.dump_python(event)
    assert {k: v for k, v in redumped.items() if k in wire} == wire


def test_unknown_event_instance_revalidates():
    """An already-constructed unknown instance passes through validation unchanged, without warning."""
    adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    event = UnknownCustomEvent(name='unseen_instance', data={'x': 1})
    assert adapter.validate_python(event) == event


def test_registration_after_adapter_not_seen():
    """The union is built per `TypeAdapter`: an adapter built before a class was registered degrades
    its events to `UnknownCustomEvent` (the import-order caveat), while a fresh adapter recovers them."""
    old_adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)

    @dataclass(kw_only=True)
    class LateEvent(CustomEvent, name='late_event'):
        value: int

    fresh_adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    wire = fresh_adapter.dump_python(LateEvent(value=1))
    with pytest.warns(UserWarning, match="Unknown event name 'late_event'"):
        degraded = old_adapter.validate_python(wire)
    assert isinstance(degraded, UnknownCustomEvent)
    assert degraded.data == {'value': 1}

    recovered = fresh_adapter.validate_python(old_adapter.dump_python(degraded))
    assert recovered == LateEvent(value=1)


def test_subclass_post_init_override_keeps_guards():
    """A subclass `__post_init__` that doesn't call `super()` cannot bypass the construction guards."""

    @dataclass(kw_only=True)
    class GuardedCustomEvent(CustomEvent, name='guarded_custom'):
        value: int = 0

        def __post_init__(self) -> None:
            self.value += 1

    with pytest.raises(UserError, match='serializes under its registered name'):
        GuardedCustomEvent(name='other')
    assert GuardedCustomEvent().value == 1


async def test_iter_completed_or_buffered_plain_list_buffer():
    """A run revived from persisted graph state holds a plain `list` buffer, which can't signal
    appends, so task completion is awaited in plain completion order.

    Unit test: the revived-state path isn't reachable through the public API without a
    persistence backend.
    """
    from pydantic_ai._tool_execution import _iter_completed_or_buffered  # pyright: ignore[reportPrivateUsage]

    async def result() -> int:
        return 1

    items = [item async for item in _iter_completed_or_buffered([asyncio.create_task(result())], [])]
    assert [item.result() for item in items if isinstance(item, asyncio.Task)] == [1]


async def test_iter_completed_or_buffered_drains_pre_buffered_events():
    """Events already buffered before iteration starts are yielded ahead of any task completion.

    Unit test: through the public API the buffer is drained at stream edges before tool execution
    starts, so the pre-drain branch only sees content when an event lands in the same loop tick.
    """
    from pydantic_ai._run_context import EventStreamBuffer
    from pydantic_ai._tool_execution import _iter_completed_or_buffered  # pyright: ignore[reportPrivateUsage]

    async def result() -> int:
        return 1

    buffer = EventStreamBuffer([ProgressEvent(payload='pre-buffered')])
    items = [item async for item in _iter_completed_or_buffered([asyncio.create_task(result())], buffer)]
    assert isinstance(items[0], ProgressEvent)
    assert [item.result() for item in items if isinstance(item, asyncio.Task)] == [1]


@pytest.mark.parametrize('signalling', [False, True], ids=['plain-list-buffer', 'event-stream-buffer'])
async def test_iter_completed_or_buffered_yields_same_wakeup_completions_in_call_order(
    signalling: bool, monkeypatch: pytest.MonkeyPatch
):
    """Tasks that finish in one wakeup come out in call order, whatever order `asyncio.wait`'s `done` set iterates in.

    A set of tasks iterates in an order that follows task identity, so a durable runtime replaying a run can see a
    different order than the run that recorded it. The patched `asyncio.wait` hands `done` back in reverse call order,
    one of the orders a plain set can produce. A task that finishes in a later wakeup still comes out after them,
    even though it was called first.

    Unit test: the plain-list branch isn't reachable through the public API, and a public run can't choose the
    iteration order of the `done` set.
    """
    from pydantic_ai._run_context import EventStreamBuffer
    from pydantic_ai._tool_execution import _iter_completed_or_buffered  # pyright: ignore[reportPrivateUsage]

    real_wait = asyncio.wait

    class ReversedDone(set[asyncio.Task[object]]):
        def __iter__(self) -> Iterator[asyncio.Task[object]]:
            return iter(sorted(super().__iter__(), key=lambda task: task.get_name(), reverse=True))

    async def reversed_wait(
        fs: Iterable[asyncio.Task[object]], *, timeout: float | None = None, return_when: str = asyncio.ALL_COMPLETED
    ) -> tuple[set[asyncio.Task[object]], set[asyncio.Task[object]]]:
        done, pending = await real_wait(fs, timeout=timeout, return_when=return_when)
        return ReversedDone(done), pending

    monkeypatch.setattr(asyncio, 'wait', reversed_wait)

    release = asyncio.Event()

    async def finishes_late() -> None:
        await release.wait()

    async def finishes_now() -> None:
        pass

    tasks = [
        asyncio.create_task(finishes_late(), name='a'),
        asyncio.create_task(finishes_now(), name='b'),
        asyncio.create_task(finishes_now(), name='c'),
    ]
    buffer: list[AgentStreamEvent] = EventStreamBuffer() if signalling else []
    yielded: list[str] = []
    async for item in _iter_completed_or_buffered(tasks, buffer):
        assert isinstance(item, asyncio.Task)
        yielded.append(item.get_name())
        release.set()
    assert yielded == ['b', 'c', 'a']


async def test_output_function_emission_is_delivered():
    """An event emitted from an output function surfaces while output tool calls are processed.

    `end_strategy='exhaustive'` routes output calls through the completion-or-buffer race, the
    same live-delivery path tool calls use.
    """
    from pydantic_ai.output import ToolOutput

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        yield {0: DeltaToolCall(name='final_result', json_args='{"value": "ok"}', tool_call_id='call_out')}

    async def produce(ctx: RunContext[Any], value: str) -> str:
        await ctx.emit(ProgressEvent(payload='from output'))
        return value

    agent: Agent[Any, str] = Agent(
        FunctionModel(stream_function=stream), output_type=ToolOutput(produce), end_strategy='exhaustive'
    )
    events = await _collect_events(agent)
    assert any(isinstance(event, ProgressEvent) and event.payload == 'from output' for event in events)


def test_redefined_custom_event_from_same_source_under_other_module_name(tmp_path: Path) -> None:
    """Re-executing a file defining a `CustomEvent` under another module name replaces its registration."""
    source_path = tmp_path / 'custom_event.py'
    other_path = tmp_path / 'other_custom_event.py'
    code = (
        'from dataclasses import dataclass\n'
        'from pydantic_ai.messages import CustomEvent\n\n'
        '@dataclass(kw_only=True)\n'
        "class SourceCustomEvent(CustomEvent, name='test_custom_source.ping'):\n"
        '    seq: int\n'
    )
    source_path.write_text(code)
    other_path.write_text(code)

    def load(mod_name: str, path: Path) -> ModuleType:
        module = ModuleType(mod_name)
        module.__file__ = str(path)
        sys.modules[mod_name] = module
        exec(compile(path.read_text(encoding='utf-8'), str(path), 'exec'), module.__dict__)
        return module

    first = load('_test_custom_ev_0', source_path)
    first_cls = first.SourceCustomEvent
    sys.modules.pop(first.__name__, None)
    second = load('_test_custom_ev_1', source_path)
    try:
        assert second.SourceCustomEvent is not first_cls
        assert CUSTOM_EVENT_TYPES['test_custom_source.ping'] is second.SourceCustomEvent
        with pytest.raises(UserError, match=r"^Duplicate custom event name 'test_custom_source\.ping'"):
            load('_test_custom_ev_other', other_path)
    finally:
        sys.modules.pop('_test_custom_ev_0', None)
        sys.modules.pop('_test_custom_ev_1', None)
        sys.modules.pop('_test_custom_ev_other', None)
        CUSTOM_EVENT_TYPES.pop('test_custom_source.ping', None)
