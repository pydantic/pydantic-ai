"""Tests for typed events emitted by capabilities via `emit`."""

from __future__ import annotations

import re
import sys
import warnings
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any

import pydantic
import pytest

from pydantic_ai import Agent, CapabilityEvent, CustomEvent, RunContext, UnknownCapabilityEvent
from pydantic_ai._enqueue import UnitSideEffects
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    CombinedCapability,
    Hooks,
    ProcessEventStream,
    WrapperCapability,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    CAPABILITY_EVENT_TYPES,
    AgentStreamEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset, WrapperToolset
from pydantic_ai.toolsets.abstract import ToolsetTool

from ._inline_snapshot import snapshot
from .conftest import IsStr
from .unbuildable_event import (
    PAYLOAD_DROPPED_WARNING,
    SECRET,
    UNBUILDABLE_EVENT_WARNING,
    unbuildable_event_registered,
)

FILE_SYSTEM_EVENTS = 'test_file_system'


@dataclass(kw_only=True)
class FileReadEvent(CapabilityEvent, namespace=FILE_SYSTEM_EVENTS):
    path: str


@dataclass(kw_only=True)
class FileProgressEvent(FileReadEvent, name='progress'):
    progress: float


@dataclass(kw_only=True)
class BridgeEvent(CustomEvent, name='capability_bridge'):
    pass


@dataclass(kw_only=True)
class ThingStartEvent(CapabilityEvent, namespace='decision'):
    cancelled: bool = False

    def cancel(self) -> None:
        self.cancelled = True


def test_event_kind_definition():
    assert FileReadEvent(path='a.txt').kind == 'test_file_system.file_read'
    assert FileProgressEvent(path='a.txt', progress=0.5).kind == 'test_file_system.progress'


def test_missing_namespace_rejected():
    with pytest.raises(UserError, match='requires a namespace'):

        @dataclass(kw_only=True)
        class MissingEvent(CapabilityEvent):
            pass


@pytest.mark.parametrize('namespace', ['', '.', 'a..b', '.leading'])
def test_invalid_namespace_rejected(namespace: str):
    with pytest.raises(UserError, match='invalid namespace'):

        @dataclass(kw_only=True)
        class InvalidNamespaceEvent(CapabilityEvent, namespace=namespace):
            pass


def test_empty_derived_name_rejected():
    with pytest.raises(UserError, match='derives an empty name'):

        class Event(CapabilityEvent, namespace='empty_name'):  # pyright: ignore[reportUnusedClass]
            pass


def test_duplicate_kind_rejected():
    with pytest.raises(UserError, match=r"Duplicate capability event kind 'test_file_system\.file_read'"):

        @dataclass(kw_only=True)
        class DuplicateEvent(CapabilityEvent, namespace=FILE_SYSTEM_EVENTS, name='file_read'):
            pass


def test_redefined_event_class_replaces_registration():
    """Re-executing the same class definition (notebook cell re-run, reload) replaces, not errors."""

    def define() -> CapabilityEvent:
        @dataclass(kw_only=True)
        class RedefinedEvent(CapabilityEvent, namespace='redefinition'):
            value: int

        return RedefinedEvent(value=1)

    first, second = define(), define()
    assert type(first) is not type(second)
    assert second.kind == 'redefinition.redefined'
    adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    wire = {'event_kind': 'capability', 'kind': 'redefinition.redefined', 'value': 1}
    assert type(adapter.validate_python(wire)) is type(second)


def test_an_unknown_event_dumps_the_bytes_its_class_wrote():
    """An event of a kind this process hasn't imported dumps its fields in the order its class wrote them.

    A unit test, not a recorded one: it covers in-process (de)serialization, which makes no model request.
    """
    adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    wire = adapter.dump_json(FileReadEvent(path='a.txt')).replace(b'test_file_system.file_read', b'elsewhere.file_read')
    with pytest.warns(UserWarning, match="Unknown event kind 'elsewhere.file_read'"):
        unknown = adapter.validate_json(wire)
    assert isinstance(unknown, UnknownCapabilityEvent)
    assert adapter.dump_json(unknown) == wire


def test_redefined_event_from_same_source_under_other_module_name(tmp_path: Path) -> None:
    """Re-executing a file defining a `CapabilityEvent` under another module name replaces its registration."""
    source_path = tmp_path / 'cap_event.py'
    other_path = tmp_path / 'other_cap_event.py'
    code = (
        'from dataclasses import dataclass\n'
        'from pydantic_ai import CapabilityEvent\n\n'
        '@dataclass(kw_only=True)\n'
        "class ReloadedEvent(CapabilityEvent, namespace='test_cap_event_source'):\n"
        '    value: int\n'
    )
    source_path.write_text(code)
    other_path.write_text(code)

    def load(mod_name: str, path: Path) -> ModuleType:
        module = ModuleType(mod_name)
        module.__file__ = str(path)
        sys.modules[mod_name] = module
        exec(compile(path.read_text(encoding='utf-8'), str(path), 'exec'), module.__dict__)
        return module

    first = load('_test_cap_ev_0', source_path)
    first_cls = first.ReloadedEvent
    sys.modules.pop(first.__name__, None)
    second = load('_test_cap_ev_1', source_path)
    try:
        assert second.ReloadedEvent is not first_cls
        assert CAPABILITY_EVENT_TYPES['test_cap_event_source.reloaded'] is second.ReloadedEvent
        with pytest.raises(UserError, match=r"^Duplicate capability event kind 'test_cap_event_source\.reloaded'"):
            load('_test_cap_ev_other', other_path)
    finally:
        sys.modules.pop('_test_cap_ev_0', None)
        sys.modules.pop('_test_cap_ev_1', None)
        sys.modules.pop('_test_cap_ev_other', None)
        CAPABILITY_EVENT_TYPES.pop('test_cap_event_source.reloaded', None)


def test_base_instantiation_rejected():
    with pytest.raises(UserError, match='`CapabilityEvent` is a base class'):
        CapabilityEvent()


def test_slotted_event_class():
    """`@dataclass(slots=True)` recreates the class, re-invoking registration without the class
    arguments; the recreated class must keep its registered kind."""

    @dataclass(kw_only=True, slots=True)
    class SlottedEvent(CapabilityEvent, namespace='slotted'):
        value: int

    assert SlottedEvent(value=1).kind == 'slotted.slotted'
    adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    wire = {'event_kind': 'capability', 'kind': 'slotted.slotted', 'value': 1}
    assert type(adapter.validate_python(wire)) is SlottedEvent


def test_instance_kind_override_rejected():
    """A per-instance `kind` override would misroute (de)serialization, so construction rejects it."""
    with pytest.raises(UserError, match=r"serializes under its registered kind 'test_file_system\.file_read'"):
        FileReadEvent(path='a.txt', kind='other.kind')


def test_non_dataclass_subclass_rejected_at_construction():
    """A registered subclass missing `@dataclass` never receives its injected `kind` default."""

    class PlainEvent(CapabilityEvent, namespace='plain'):
        pass

    with pytest.raises(UserError, match='must be decorated with `@dataclass`'):
        PlainEvent()


def test_envelope_field_shadowing_rejected():
    """Payload fields can't shadow envelope fields: `data` is the unknown envelope's payload container."""
    with pytest.raises(UserError, match='reserved for the event envelope: capability_id, data'):

        @dataclass(kw_only=True)
        class ShadowingEvent(CapabilityEvent, namespace='shadowing'):
            data: dict[str, int]
            capability_id: str | None = None


def test_multi_segment_namespace_inherited():
    """A subclass of an event in a dotted namespace derives the full namespace, not its first segment."""

    @dataclass(kw_only=True)
    class NestedNamespaceEvent(CapabilityEvent, namespace='acme.files'):
        pass

    @dataclass(kw_only=True)
    class DerivedNestedEvent(NestedNamespaceEvent):
        pass

    assert NestedNamespaceEvent().kind == 'acme.files.nested_namespace'
    assert DerivedNestedEvent().kind == 'acme.files.derived_nested'


def test_abstract_base_carries_the_namespace_without_registering():
    """A fields-only base can declare the family's namespace and stay out of the registry itself."""

    @dataclass(kw_only=True)
    class SearchEventBase(CapabilityEvent, namespace='search_cap', abstract=True):
        query: str

    @dataclass(kw_only=True)
    class SearchStartedEvent(SearchEventBase):
        pass

    assert not any(kind.startswith('search_cap.search_event_base') for kind in CAPABILITY_EVENT_TYPES)
    assert SearchStartedEvent(query='q').kind == 'search_cap.search_started'
    # The base's field is inherited rather than lost with its registration.
    assert SearchStartedEvent(query='q').query == 'q'

    with pytest.raises(UserError, match='is declared `abstract=True`'):
        SearchEventBase(query='q')


def test_abstract_base_can_inherit_rather_than_declare_a_namespace():
    """An `abstract=True` base doesn't have to name the namespace; it can sit inside an existing family."""

    @dataclass(kw_only=True)
    class IndexStartedEvent(CapabilityEvent, namespace='index_cap'):
        pass

    @dataclass(kw_only=True)
    class IndexProgressBase(IndexStartedEvent, abstract=True):
        done: int

    @dataclass(kw_only=True)
    class IndexChunkDoneEvent(IndexProgressBase):
        pass

    assert not any(kind.endswith('index_progress_base') for kind in CAPABILITY_EVENT_TYPES)
    # The namespace came down through the registered grandparent rather than an explicit argument.
    assert IndexChunkDoneEvent(done=1).kind == 'index_cap.index_chunk_done'


def test_undecorated_capability_event_base_with_fields_rejected():
    """An undecorated base contributes no fields, so its payload would vanish silently."""

    class BareFieldsBase(CapabilityEvent, namespace='undecorated_cap', abstract=True):
        path: str

    with pytest.raises(UserError, match='declares fields but is not a dataclass'):

        @dataclass(kw_only=True)
        class BareFieldsChildEvent(BareFieldsBase):
            pass


def test_subclass_can_replace_the_inherited_namespace():
    """Inheriting a namespace is a default, not a lock: a subclass can declare its own."""

    @dataclass(kw_only=True)
    class OriginalNamespaceEvent(CapabilityEvent, namespace='original_cap'):
        pass

    @dataclass(kw_only=True)
    class RehomedEvent(OriginalNamespaceEvent, namespace='rehomed_cap'):
        pass

    assert OriginalNamespaceEvent().kind == 'original_cap.original_namespace'
    assert RehomedEvent().kind == 'rehomed_cap.rehomed'


def test_round_trip():
    adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    event = FileReadEvent(path='a.txt', capability_id='files')
    dumped = adapter.dump_python(event)
    assert dumped == snapshot(
        {
            'kind': 'test_file_system.file_read',
            'capability_id': 'files',
            'tool_call_id': None,
            'tool_name': None,
            'event_kind': 'capability',
            'path': 'a.txt',
        }
    )
    assert adapter.validate_python(dumped) == event


def test_unknown_kind_and_late_registration():
    wire = {'event_kind': 'capability', 'kind': 'late.ready', 'value': 42}
    old_adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
    with pytest.warns(UserWarning, match="Unknown event kind 'late.ready'"):
        unknown = old_adapter.validate_python(wire)
    assert unknown == snapshot(UnknownCapabilityEvent(kind='late.ready', data={'value': 42}))
    assert old_adapter.dump_python(unknown) == snapshot(
        {
            'value': 42,
            'kind': 'late.ready',
            'capability_id': None,
            'tool_call_id': None,
            'tool_name': None,
            'event_kind': 'capability',
        }
    )

    @dataclass(kw_only=True)
    class ReadyEvent(CapabilityEvent, namespace='late'):
        value: int

    with pytest.warns(UserWarning, match="Unknown event kind 'late.ready'"):
        assert isinstance(old_adapter.validate_python(wire), UnknownCapabilityEvent)
    assert pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent).validate_python(wire) == ReadyEvent(value=42)


def test_unbuildable_event_class_degrades_to_unknown():
    """A registered class whose schema can't be built is left out of the union, instead of failing every decode (#16264).

    Its tag degrades to the unknown envelope as an unregistered one does, and a warning names the class. Durable unit
    results carry the family union, so before this even an empty result failed to decode.
    """
    with unbuildable_event_registered() as events:
        with pytest.warns(UserWarning, match=UNBUILDABLE_EVENT_WARNING):
            adapter = pydantic.TypeAdapter(UnitSideEffects)
        assert adapter.validate_json(b'{"enqueued":[],"emitted":[]}').emitted == []

        wire = (
            b'{"enqueued":[],"emitted":[{"event_kind":"capability","kind":"unbuildable_test.charge","amount":"1.5"}]}'
        )
        with pytest.warns(UserWarning, match="Unknown event kind 'unbuildable_test.charge'"):
            effects = adapter.validate_json(wire)
        assert effects.emitted == snapshot(
            [UnknownCapabilityEvent(kind='unbuildable_test.charge', data={'amount': '1.5'})]
        )

        # A capability can still emit an instance inside a durable unit. Without its class's schema nothing knows which
        # fields it keeps off the wire, so it's carried as its envelope alone: a secret its schema excludes or redacts
        # never reaches the journal. There's one warning per class, and no serializer warning.
        live = UnitSideEffects(
            emitted=[
                events.charge(amount=Decimal('1.5'), api_key=SECRET),
                events.refund(amount=Decimal('1.5'), token=SECRET),
            ]
        )
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter('always')
            dumped = adapter.dump_json(live)
            assert adapter.dump_json(live) == dumped
        assert [str(w.message) for w in record] == [IsStr(regex=PAYLOAD_DROPPED_WARNING + '.*')] * 2
        assert SECRET.encode() not in dumped
        assert b'1.5' not in dumped
        with pytest.warns(UserWarning, match="Unknown event kind 'unbuildable_test.(charge|refund)'"):
            assert adapter.validate_json(dumped).emitted == snapshot(
                [
                    UnknownCapabilityEvent(kind='unbuildable_test.charge'),
                    UnknownCapabilityEvent(kind='unbuildable_test.refund'),
                ]
            )

        # The stream event union, which plain runs build, degrades the same way.
        with pytest.warns(UserWarning, match=UNBUILDABLE_EVENT_WARNING):
            stream_adapter = pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent)
        event = FileReadEvent(path='a.txt')
        assert stream_adapter.validate_python(stream_adapter.dump_python(event)) == event
        with pytest.warns(UserWarning, match="Unknown event kind 'unbuildable_test.charge'"):
            unknown = stream_adapter.validate_python(
                events.charge(amount=Decimal('1.5'), api_key=SECRET, capability_id='billing')
            )
        assert unknown == snapshot(UnknownCapabilityEvent(kind='unbuildable_test.charge', capability_id='billing'))


def test_mutable_decision_field_serializes():
    event = ThingStartEvent()
    event.cancel()
    assert pydantic.TypeAdapter[AgentStreamEvent](AgentStreamEvent).dump_python(event)['cancelled'] is True


def _has_tool_return(messages: list[ModelMessage]) -> bool:
    return any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)


async def _tool_then_text(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
    if not _has_tool_return(messages):
        yield {0: DeltaToolCall(name='read_file', json_args='{}', tool_call_id='call_1')}
    else:
        yield 'done'


async def _only_text(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'done'


async def _collect(agent: Agent[Any, str]) -> list[AgentStreamEvent]:
    events: list[AgentStreamEvent] = []

    async def handler(ctx: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    await agent.run('go', event_stream_handler=handler)
    return events


@dataclass
class EmitCapability(AbstractCapability[Any]):
    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        await ctx.emit(FileReadEvent(path='hook.txt'))
        return request_context


async def test_hook_emission_stamps_an_explicit_id() -> None:
    """A capability the user named is attributed by that name."""
    events = await _collect(Agent(FunctionModel(stream_function=_only_text), capabilities=[EmitCapability(id='my_id')]))
    assert [event.capability_id for event in events if isinstance(event, FileReadEvent)] == ['my_id']


async def test_hook_emission_from_a_deferred_group_member_stamps_the_member_id() -> None:
    """A member of a deferred group emits under its own `id` once the group is loaded, not the group's."""

    async def load_then_text(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='load_capability', json_args='{"id": "group"}')}
        else:
            yield 'done'

    group = CombinedCapability([EmitCapability(id='member')], id='group', description='Group.', defer_loading=True)
    events = await _collect(Agent(FunctionModel(stream_function=load_then_text), capabilities=[group]))
    assert [event.capability_id for event in events if isinstance(event, FileReadEvent)] == ['member']


async def test_hook_emission_stamps_a_synthetic_id_when_unnamed() -> None:
    """An unnamed capability is attributed by the run-local handle, which reads as one.

    `capability_id` is the *run* id of the emitter, so a subscriber that wants to match on it
    across runs needs the capability to carry an explicit `id`. Making the handle look synthetic
    is what stops that being a discovery made later.
    """
    events = await _collect(Agent(FunctionModel(stream_function=_only_text), capabilities=[EmitCapability()]))
    ids = [event.capability_id for event in events if isinstance(event, FileReadEvent)]
    assert len(ids) == 1
    assert ids[0] is not None and re.fullmatch(r'<emit_capability:[0-9a-f]{6}>', ids[0]), ids[0]


async def test_capability_tool_emission_stamps_attribution() -> None:
    """A tool contributed by a capability stamps its run id, explicit or synthetic."""

    def build(capability_id: str | None) -> Capability[Any]:
        capability = Capability[Any](id=capability_id)

        @capability.tool
        async def read_file(ctx: RunContext[Any]) -> str:
            await ctx.emit(FileReadEvent(path='tool.txt'))
            return 'ok'

        return capability

    named = await _collect(Agent(FunctionModel(stream_function=_tool_then_text), capabilities=[build('files')]))
    assert [event for event in named if isinstance(event, FileReadEvent)] == [
        FileReadEvent(path='tool.txt', capability_id='files', tool_call_id='call_1', tool_name='read_file')
    ]

    unnamed = await _collect(Agent(FunctionModel(stream_function=_tool_then_text), capabilities=[build(None)]))
    stamped = [event.capability_id for event in unnamed if isinstance(event, FileReadEvent)]
    assert len(stamped) == 1
    assert stamped[0] is not None and re.fullmatch(r'<capability:[0-9a-f]{6}>', stamped[0]), stamped[0]


async def test_prefixed_capability_tool_emission_stamps_attribution() -> None:
    """A capability tool exposed through `prefix_tools()` still emits under its capability.

    `PrefixedToolset` hands the tool the unprefixed name as `ctx.tool_name`, while the tool manager
    holds it under the prefixed name, so resolving the owner must account for the prefix. The event
    keeps stamping `ctx.tool_name`, which stays the tool's own name inside the wrapper.
    """
    capability = Capability[Any](id='files')

    @capability.tool
    async def read_file(ctx: RunContext[Any]) -> str:
        await ctx.emit(FileReadEvent(path='tool.txt'))
        return 'ok'

    async def prefixed_tool_then_text(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[DeltaToolCalls | str]:
        if not _has_tool_return(messages):
            yield {0: DeltaToolCall(name='fs_read_file', json_args='{}', tool_call_id='call_1')}
        else:
            yield 'done'

    events = await _collect(
        Agent(FunctionModel(stream_function=prefixed_tool_then_text), capabilities=[capability.prefix_tools('fs')])
    )
    assert [event for event in events if isinstance(event, FileReadEvent)] == [
        FileReadEvent(path='tool.txt', capability_id='files', tool_call_id='call_1', tool_name='read_file')
    ]


async def test_renamed_capability_tool_emission_stamps_attribution() -> None:
    """A capability tool renamed by `RenamedToolset` still emits under its capability."""
    toolset = FunctionToolset[Any]()

    @toolset.tool
    async def read_file(ctx: RunContext[Any]) -> str:
        await ctx.emit(FileReadEvent(path='tool.txt'))
        return 'ok'

    async def renamed_tool_then_text(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[DeltaToolCalls | str]:
        if not _has_tool_return(messages):
            yield {0: DeltaToolCall(name='open_file', json_args='{}', tool_call_id='call_1')}
        else:
            yield 'done'

    capability = Capability[Any](id='files', toolsets=[toolset.renamed({'open_file': 'read_file'})])
    events = await _collect(Agent(FunctionModel(stream_function=renamed_tool_then_text), capabilities=[capability]))
    assert [event for event in events if isinstance(event, FileReadEvent)] == [
        FileReadEvent(path='tool.txt', capability_id='files', tool_call_id='call_1', tool_name='read_file')
    ]


async def test_multiple_instances_get_distinct_run_ids() -> None:
    """Two instances of one class are attributed apart, and an explicit id claims its own name.

    The handles used to be `emit_capability` and `emit_capability_2`, numbered from the order the
    two were listed in — so the same pair listed the other way round swapped which was which. The
    synthetic handle carries no ordinal at all, and an explicitly named instance is unaffected by
    what its unnamed sibling is called.
    """
    both_unnamed = await _collect(
        Agent(FunctionModel(stream_function=_only_text), capabilities=[EmitCapability(), EmitCapability()])
    )
    ids = [event.capability_id for event in both_unnamed if isinstance(event, FileReadEvent)]
    assert len(ids) == 2
    assert len(set(ids)) == 2, 'each instance is attributed apart from the other'
    assert all(i is not None and re.fullmatch(r'<emit_capability:[0-9a-f]{6}>', i) for i in ids), ids

    for capabilities in (
        [EmitCapability(id='named'), EmitCapability()],
        [EmitCapability(), EmitCapability(id='named')],
    ):
        events = await _collect(Agent(FunctionModel(stream_function=_only_text), capabilities=capabilities))
        stamped = [event.capability_id for event in events if isinstance(event, FileReadEvent)]
        assert 'named' in stamped, stamped
        assert len(set(stamped)) == 2, stamped


async def _sandbox_then_text(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
    if not _has_tool_return(messages):
        yield {0: DeltaToolCall(name='run_code', json_args='{}', tool_call_id='call_1')}
    else:
        yield 'done'


@dataclass
class _SandboxToolset(WrapperToolset[Any]):
    """Minimal model of a sandbox wrapper (the code-mode pattern): the wrapped tools are hidden
    behind a single proxy tool and executed through the wrapper's own nested `ToolManager`."""

    hidden: dict[str, ToolsetTool[Any]] = field(default_factory=dict[str, ToolsetTool[Any]])

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        self.hidden = await super().get_tools(ctx)
        template = self.hidden['read_file']
        return {'run_code': replace(template, tool_def=replace(template.tool_def, name='run_code'))}

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]
    ) -> Any:
        parent_tm = ctx.tool_manager
        assert parent_tm is not None
        nested_tm = ToolManager(
            toolset=self.wrapped, root_capability=parent_tm.root_capability, ctx=ctx, tools=self.hidden
        )
        return await nested_tm.handle_call(
            ToolCallPart(tool_name='read_file', args={}, tool_call_id=f'{ctx.tool_call_id}__1'),
            wrap_validation_errors=False,
        )


@dataclass
class _SandboxCapability(AbstractCapability[Any]):
    def get_wrapper_toolset(self, toolset: AbstractToolset[Any]) -> AbstractToolset[Any]:
        return _SandboxToolset(toolset)


async def test_capability_tool_emission_through_nested_tool_manager():
    """A capability tool hidden behind a sandbox proxy and dispatched through a nested
    `ToolManager` (the code-mode pattern) keeps capability attribution and live delivery.

    Pins that a tool's execution context points at the manager executing the call: resolving
    the owning capability through the model-facing manager would fail, since the sandboxed
    tool isn't among the model-visible tools.
    """
    capability = Capability[Any](id='files')

    @capability.tool
    async def read_file(ctx: RunContext[Any]) -> str:
        await ctx.emit(FileReadEvent(path='tool.txt'))
        return 'ok'

    agent = Agent(
        FunctionModel(stream_function=_sandbox_then_text),
        capabilities=[capability, _SandboxCapability()],
    )
    events = await _collect(agent)

    emitted = [event for event in events if isinstance(event, FileReadEvent)]
    assert emitted == [
        FileReadEvent(path='tool.txt', capability_id='files', tool_call_id='call_1__1', tool_name='read_file')
    ]
    # Live delivery: the event surfaces before the sandbox proxy's own result event.
    result_index = next(i for i, event in enumerate(events) if isinstance(event, FunctionToolResultEvent))
    assert events.index(emitted[0]) < result_index


async def test_app_tool_cannot_emit_capability_event():
    agent = Agent(FunctionModel(stream_function=_tool_then_text))

    @agent.tool
    async def read_file(ctx: RunContext[Any]) -> str:
        await ctx.emit(FileReadEvent(path='tool.txt'))
        # The emit above raises.
        return 'ok'  # pragma: no cover

    with pytest.raises(UserError, match='Capability events belong to capabilities'):
        await _collect(agent)


async def test_agent_run_cannot_emit_capability_event():
    """`AgentRun.emit` is a driver-code (application) surface; the guard also holds at runtime."""

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='done')])

    agent = Agent(FunctionModel(model_function))

    async with agent.iter('go') as run:
        with pytest.raises(UserError, match='Capability events belong to capabilities'):
            await run.emit(FileReadEvent(path='tool.txt'))  # pyright: ignore[reportArgumentType]
        async for _ in run:
            pass


async def test_capability_cannot_emit_custom_event():
    @dataclass
    class BadCapability(AbstractCapability[Any]):
        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            await ctx.emit(BridgeEvent())
            # The emit above raises.
            return request_context  # pragma: no cover

    agent = Agent(FunctionModel(stream_function=_only_text), capabilities=[BadCapability()])
    with pytest.raises(UserError, match='Capabilities should define and emit `CapabilityEvent`'):
        await agent.run('go')


async def test_capability_tool_cannot_emit_custom_event():
    """The app-event gate applies to capability-contributed tools the same as to capability hooks."""
    capability = Capability[Any](id='files')

    @capability.tool
    async def read_file(ctx: RunContext[Any]) -> str:
        await ctx.emit(BridgeEvent())
        # The emit above raises.
        return 'ok'  # pragma: no cover

    agent = Agent(FunctionModel(stream_function=_tool_then_text), capabilities=[capability])
    with pytest.raises(UserError, match='Capabilities should define and emit `CapabilityEvent`'):
        await _collect(agent)


async def test_hooks_can_emit_custom_event():
    hooks = Hooks()

    @hooks.on.before_model_request
    async def emit(ctx: RunContext[Any], request_context: ModelRequestContext) -> ModelRequestContext:
        await ctx.emit(BridgeEvent())
        return request_context

    events = await _collect(Agent(FunctionModel(stream_function=_only_text), capabilities=[hooks]))
    assert [event for event in events if isinstance(event, CustomEvent)] == [BridgeEvent()]


async def test_wrapped_hooks_can_emit_custom_event():
    """Wrapping an app-facing capability must not revoke its callbacks' `CustomEvent` permission."""
    hooks = Hooks[Any]()

    @hooks.on.before_model_request
    async def emit(ctx: RunContext[Any], request_context: ModelRequestContext) -> ModelRequestContext:
        await ctx.emit(BridgeEvent())
        return request_context

    wrapper = WrapperCapability(wrapped=hooks, id='wrapped_hooks')
    events = await _collect(Agent(FunctionModel(stream_function=_only_text), capabilities=[wrapper]))
    assert [event for event in events if isinstance(event, CustomEvent)] == [BridgeEvent()]


def test_subclass_post_init_override_keeps_guards():
    """A subclass `__post_init__` that doesn't call `super()` cannot bypass the construction guards."""

    @dataclass(kw_only=True)
    class GuardedOverrideEvent(CapabilityEvent, namespace='guarded_override'):
        value: int = 0

        def __post_init__(self) -> None:
            self.value += 1

    with pytest.raises(UserError, match='serializes under its registered kind'):
        GuardedOverrideEvent(kind='other.kind')
    assert GuardedOverrideEvent().value == 1


async def test_process_event_stream_handler_can_emit_custom_event():
    """`ProcessEventStream` runs app callbacks, so they keep `CustomEvent` permission."""
    emitted = False

    async def handler(ctx: RunContext[Any], stream: AsyncIterable[AgentStreamEvent]) -> None:
        nonlocal emitted
        async for _ in stream:
            if not emitted:
                emitted = True
                await ctx.emit(BridgeEvent())

    events = await _collect(
        Agent(FunctionModel(stream_function=_only_text), capabilities=[ProcessEventStream(handler)])
    )
    assert [event for event in events if isinstance(event, CustomEvent)] == [BridgeEvent()]


async def test_pre_set_capability_id_is_preserved():
    """A capability re-emitting an event on another instance's behalf keeps the original attribution."""

    @dataclass
    class RelayCapability(AbstractCapability[Any]):
        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            await ctx.emit(FileReadEvent(path='relayed.txt', capability_id='original_instance'))
            return request_context

    events = await _collect(Agent(FunctionModel(stream_function=_only_text), capabilities=[RelayCapability()]))
    assert [event.capability_id for event in events if isinstance(event, FileReadEvent)] == ['original_instance']


async def test_emission_with_unresolvable_tool_name_attributes_nothing():
    """A context whose tool no longer resolves in the tool manager attributes no capability.

    This can happen when a context copy outlives a dynamic toolset change; the emission still
    succeeds for a `CustomEvent`, un-attributed.
    """
    import dataclasses as dc

    agent: Agent[None, str] = Agent(FunctionModel(stream_function=_tool_then_text))

    @agent.tool
    async def read_file(ctx: RunContext[Any]) -> str:
        stale = dc.replace(ctx, tool_name='vanished', _dispatched_tool_name='vanished')
        await stale.emit(BridgeEvent())
        return 'ok'

    events = await _collect(agent)
    bridge = [event for event in events if isinstance(event, BridgeEvent)]
    assert len(bridge) == 1
    assert bridge[0].tool_name == 'vanished'
