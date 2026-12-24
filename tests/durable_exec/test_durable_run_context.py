"""`DurableRunContext` rebuilt from a JSON payload, as an engine with out-of-process units sees it."""

from __future__ import annotations

import asyncio
import base64
import contextvars
import copy
import json
import re
import warnings
from collections import OrderedDict
from collections.abc import AsyncIterable, Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Annotated, Any, ClassVar, Literal, NamedTuple, cast

import pytest
from inline_snapshot import snapshot
from pydantic import (
    AfterValidator,
    AliasChoices,
    AliasPath,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    Json,
    PlainValidator,
    RootModel,
    Secret,
    SecretBytes,
    SecretStr,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    StringConstraints,
    Tag,
    TypeAdapter,
    ValidationError,
    computed_field,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
    with_config,
)
from pydantic.dataclasses import dataclass as pydantic_dataclass
from pydantic_core import PydanticSerializationError, SchemaValidator, core_schema, to_json, to_jsonable_python
from typing_extensions import TypeAliasType, TypedDict

from pydantic_ai import Agent, ModelMessage, ModelResponse, RunContext, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai._capability_state import CapabilityStateWrite
from pydantic_ai._enqueue import recording_unit_side_effects
from pydantic_ai._function_schema import _secret_bytes_mode, function_schema  # pyright: ignore[reportPrivateUsage]
from pydantic_ai._instrumentation import record_denied_tool_call
from pydantic_ai._run_context import permission_layers, set_permission_layers
from pydantic_ai.capabilities import AbstractCapability, Capability, CapabilityState, ValidatedToolArgs
from pydantic_ai.durable_exec import (
    JSON_CODEC,
    BaseDurabilityCapability,
    BoundDurableOperation,
    DurabilityEngineSpec,
    DurableOperation,
    DurableRunContext,
    JournalOperationNamer,
    ParameterTransport,
    ParameterTransports,
    RegisteredOperationBackend,
    RoleBasedOperationConfig,
    ToolsetCallToolParams,
    durable_unit_scope,
    revalidate_function_call,
)
from pydantic_ai.durable_exec._engine_support import (
    dump_json_function_args,
    revalidate_function_args,
    without_rejected_computed_fields,
)
from pydantic_ai.durable_exec._operation import EventStreamHandlerParams
from pydantic_ai.durable_exec._toolset import guard_run_context
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import AgentStreamEvent, BinaryContent, CustomEvent, ImageUrl, UploadedFile
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import GenerateToolJsonSchema, ToolDefinition
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.usage import RunUsage


@dataclass
class Progress(CustomEvent, name='durable_run_context_progress'):
    done: int = 0


SPEC = DurabilityEngineSpec(engine_name='Example', durable_unit_noun='job', durable_container_noun='pipeline')


def _round_trip(ctx: RunContext[Any]) -> dict[str, Any]:
    """Encode the serialized context the way a JSON-journal engine would, then decode it."""
    serialized = DurableRunContext.serialize_run_context(ctx)
    return JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], serialized))


async def test_restore_rebuilds_carried_fields_and_guards_the_rest():
    payloads: list[dict[str, Any]] = []
    agent = Agent(TestModel(), name='example', deps_type=str)

    @agent.tool
    def capture(ctx: RunContext[str]) -> str:
        payloads.append(_round_trip(ctx))
        return 'ok'

    await agent.run('hello', deps='worker deps')
    [payload] = payloads

    ctx = DurableRunContext.restore(payload, deps='worker deps', agent=agent, engine_spec=SPEC)

    assert ctx.deps == 'worker deps'
    assert ctx.tool_name == 'capture'
    assert isinstance(ctx.usage, RunUsage)
    assert 'capture' in ctx.available_tool_names
    assert ctx.agent is agent
    assert ctx.root_capability is agent.root_capability
    assert ctx.tool_manager is None
    # Set only on the context `on_deactivate` gets when the run ends, so a durable unit reads `None`, not a refusal.
    assert ctx.run_error is None

    with pytest.raises(UserError, match="'messages' is not available on 'DurableRunContext' inside a durable unit"):
        ctx.messages
    with pytest.raises(UserError, match=r'`ctx.enqueue\(\)` is not supported inside a durable job'):
        ctx.enqueue('later')
    with pytest.raises(UserError, match='`request_compaction` is not supported inside a durable job'):
        ctx.request_compaction()
    with pytest.raises(UserError, match='Emitting events inside a durable unit that runs outside the run is only'):
        await ctx.emit(Progress())

    # Inside a unit whose result carries them, both are recorded instead.
    with recording_unit_side_effects() as effects:
        enqueue_id = ctx.enqueue('later')
        progress = await ctx.emit(Progress())
    assert [pending.enqueue_id for pending in effects.enqueued] == [enqueue_id]
    assert effects.emitted == [progress]
    assert progress.tool_name == 'capture'


@dataclass
class _Counted(AbstractCapability[None]):
    @dataclass
    class Counts:
        calls: int = 0

    counts: ClassVar[CapabilityState[Counts]] = CapabilityState(Counts)
    copy_counts: ClassVar[CapabilityState[Counts]] = CapabilityState(Counts, tool_access='copy')


_STATE_REFUSAL = (
    '`_Counted.counts` is not available inside a durable {unit}: capability state lives in the {container}, and a '
    'change made here would be lost when the {unit} is replayed. Declare it with `CapabilityState(..., '
    "tool_access='copy')` to give tools a copy whose changes are recorded with the {unit}, or read it in a "
    'capability hook, which runs in {container}-level code, and pass what the operation needs as an argument.'
)


async def test_restore_refuses_capability_state():
    """A unit outside the run's process can't reach the state the container holds, so reading it explains why.

    A unit test: the restored context and its capability state never reach a provider, so no recorded exchange shows
    them.
    """
    payloads: list[dict[str, Any]] = []
    counted = _Counted()
    agent = Agent(TestModel(), name='example', capabilities=[counted], deps_type=type(None))

    @agent.tool
    def capture(ctx: RunContext[None]) -> str:
        counted.counts(ctx).calls += 1
        payloads.append(_round_trip(ctx))
        return 'ok'

    await agent.run('hello')
    ctx = DurableRunContext.restore(payloads[0], deps=None, agent=agent, engine_spec=SPEC)

    with pytest.raises(UserError) as exc_info:
        counted.counts(ctx)
    assert str(exc_info.value) == _STATE_REFUSAL.format(unit='job', container='pipeline')
    # A copy made inside the unit, such as a tool's `prepare` context, keeps the guard.
    with pytest.raises(UserError, match='is not available inside a durable job'):
        counted.counts(replace(ctx, retry=1))


async def test_guarded_run_context_refuses_capability_state():
    """The units of an in-process engine get the run's own context, guarded, so the state is refused there too.

    A unit test: the guarded context and its capability state never reach a provider, so no recorded exchange shows
    them.
    """
    guarded: list[RunContext[None]] = []
    counted = _Counted()
    agent = Agent(TestModel(), name='example', capabilities=[counted], deps_type=type(None))

    @agent.tool
    def capture(ctx: RunContext[None]) -> str:
        counted.counts(ctx).calls += 1
        guarded.append(guard_run_context(ctx, unit_noun='step', container_noun='workflow'))
        return 'ok'

    await agent.run('hello')

    with pytest.raises(UserError) as exc_info:
        counted.counts(guarded[0])
    assert str(exc_info.value) == _STATE_REFUSAL.format(unit='step', container='workflow')


async def test_restore_carries_copy_state_into_the_unit_and_records_its_change():
    """A unit outside the run's process works on a copy of the `tool_access='copy'` state serialized at dispatch.

    A unit test: the serialized context and the recorded state change never reach a provider, so no recorded exchange
    shows them.
    """
    payloads: list[dict[str, Any]] = []
    counted = _Counted()
    agent = Agent(TestModel(), name='example', capabilities=[counted], deps_type=type(None))

    @agent.tool
    def capture(ctx: RunContext[None]) -> str:
        counted.copy_counts(ctx).calls += 1
        payloads.append(_round_trip(ctx))
        return 'ok'

    await agent.run('hello')
    # The tool's own call scope holds its change, which the payload carries.
    assert payloads[0]['_capability_state'] == {'_Counted.copy_counts': {'calls': 1}}

    ctx = DurableRunContext.restore(payloads[0], deps=None, agent=agent, engine_spec=SPEC)
    for _ in range(2):
        # Each execution of the unit's body, such as a retry, starts from the dispatched value.
        with recording_unit_side_effects() as effects:
            counted.copy_counts(ctx).calls += 1
            # A copy made inside the unit, such as a tool's `prepare` context, works on the same copy.
            assert counted.copy_counts(replace(ctx, retry=1)).calls == 2
        assert effects.capability_state == {
            '_Counted.copy_counts': CapabilityStateWrite(base={'calls': 1}, value={'calls': 2})
        }

    # Outside a unit whose result carries its side effects, the change would be lost.
    with pytest.raises(UserError) as exc_info:
        counted.copy_counts(ctx)
    assert str(exc_info.value) == snapshot(
        "`_Counted.copy_counts` is declared with `tool_access='copy'`, but it's not available inside this durable job, such as a model request's, where an `event_stream_handler` runs: only a tool call's or a capability durable operation's job carries changes to capability state back to the pipeline, in its result. Read it in a capability hook, which runs in pipeline-level code, instead."
    )


async def test_tool_call_payload_carries_the_tools_capability():
    """A tool call's payload says which capability the tool belongs to, `None` for the application's, so `attributed_to`
    answers inside the unit as it does in-process. A payload without a tool to name carries nothing, and fails closed.

    A unit test: what it pins is the payload an engine carries, which no provider response shows.
    """
    payloads: dict[str, dict[str, Any]] = {}

    def application(ctx: RunContext[None]) -> str:
        payloads['application'] = _round_trip(ctx)
        return 'ok'

    def owned(ctx: RunContext[None]) -> str:
        payloads['owned'] = _round_trip(ctx)
        return 'ok'

    owner = Capability[None](id='owner')
    owner.tool(owned)
    agent = Agent(TestModel(), name='example', deps_type=type(None), tools=[application], capabilities=[owner])
    await agent.run('hello')
    payloads['no-tool'] = _round_trip(RunContext[None](deps=None, model=TestModel(), usage=RunUsage()))

    assert {name: payload.get('_tool_capability_id', 'absent') for name, payload in payloads.items()} == snapshot(
        {'application': None, 'owned': 'owner', 'no-tool': 'absent'}
    )
    borrowed = Capability[None](id='borrowed')
    application_ctx = DurableRunContext.restore(payloads['application'], deps=None, agent=agent, engine_spec=SPEC)
    assert application_ctx.attributed_to(borrowed)._own_capability() is borrowed  # pyright: ignore[reportPrivateUsage]
    owned_ctx = DurableRunContext.restore(payloads['owned'], deps=None, agent=agent, engine_spec=SPEC)
    with pytest.raises(UserError, match="already belongs to capability 'owner'"):
        owned_ctx.attributed_to(borrowed)
    no_tool_ctx = DurableRunContext.restore(payloads['no-tool'], deps=None, agent=agent, engine_spec=SPEC)
    with pytest.raises(UserError, match="can't tell whether its tool belongs to a capability"):
        no_tool_ctx.attributed_to(borrowed)


async def test_restore_carries_user_id():
    payloads: list[dict[str, Any]] = []
    agent = Agent(TestModel(), name='example')

    @agent.tool
    def capture(ctx: RunContext[object]) -> str:
        payloads.append(_round_trip(ctx))
        return 'ok'

    await agent.run('hello', user_id='u-42')
    await agent.run('hello')
    with_user, without_user = payloads
    # Carried only when set, so the payload of a run without one is unchanged.
    assert 'user_id' not in without_user

    assert DurableRunContext.restore(with_user, deps=None, agent=agent, engine_spec=SPEC).user_id == 'u-42'
    assert DurableRunContext.restore(without_user, deps=None, agent=agent, engine_spec=SPEC).user_id is None


async def test_restore_carries_permission_layers_only_for_the_call_that_set_them():
    """A layer set for one call reaches that call's unit only; every other payload is unchanged.

    A unit test: the serialized context never reaches a provider, so no recorded exchange shows it.
    """
    payloads: list[dict[str, Any]] = []
    layer = [{'max_mode': 'auto', 'managed_rules': [], 'ask_commands': ['rm']}]

    class CarriesALayer(AbstractCapability[None]):
        async def before_tool_execute(
            self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
        ) -> ValidatedToolArgs:
            if call.tool_name == 'carrying':
                set_permission_layers(ctx, layer)
            return args

    agent = Agent(TestModel(), name='example', deps_type=type(None), capabilities=[CarriesALayer()])

    @agent.tool
    def carrying(ctx: RunContext[None]) -> str:
        payloads.append(_round_trip(ctx))
        return 'ok'

    @agent.tool
    def plain(ctx: RunContext[None]) -> str:
        payloads.append(_round_trip(ctx))
        return 'ok'

    await agent.run('hello')
    with_layer, without_layer = sorted(payloads, key=lambda payload: payload['tool_name'])
    assert '_permission_layers' not in without_layer
    assert with_layer['_permission_layers'] == layer
    restored = DurableRunContext.restore(with_layer, deps=None, agent=agent, engine_spec=SPEC)
    assert permission_layers(restored) == layer
    assert permission_layers(replace(restored, retry=1)) == layer
    assert permission_layers(DurableRunContext.restore(without_layer, deps=None, agent=agent, engine_spec=SPEC)) is None


async def test_tool_run_context_scope_provides_user_id_to_nested_runs():
    """A unit outside the run's own context (a recovered DBOS child workflow, a Hatchet child task) restores `user_id`.

    The scope runs in a fresh context with nothing bound, as such a unit does, so an agent a tool runs inside
    it can only inherit `user_id` from the serialized run context.
    """
    pytest.importorskip('dbos')
    from pydantic_ai.durable_exec.dbos import DBOSDurability

    seen: list[str | None] = []
    inner = Agent(TestModel(), name='inner')

    @inner.instructions
    def record(ctx: RunContext[object]) -> str:
        seen.append(ctx.user_id)
        return ''

    payloads: list[dict[str, Any]] = []
    outer = Agent(TestModel(), name='outer')

    @outer.instructions
    def capture(ctx: RunContext[object]) -> str:
        payloads.append(_round_trip(ctx))
        return ''

    await outer.run('hi', user_id='u-9')
    [payload] = payloads
    ctx = DurableRunContext.restore(payload, deps=None, agent=outer, engine_spec=SPEC)
    durability = DBOSDurability()

    async def nested() -> None:
        with durability._tool_run_context_scope(ctx):  # pyright: ignore[reportPrivateUsage]
            await inner.run('hi')

    await contextvars.Context().run(asyncio.ensure_future, nested())
    assert seen == ['u-9']


async def test_event_stream_handler_unit_provides_user_id_to_nested_runs():
    """A handler a durable unit runs outside the run's own context starts nested runs as the run's user.

    The unit runs in a fresh context with nothing bound, as a worker does, so an agent the handler runs can only
    inherit `user_id` from the serialized run context.
    """
    seen: list[str | None] = []
    inner = Agent(TestModel(), name='inner')

    @inner.instructions
    def record(ctx: RunContext[object]) -> str:
        seen.append(ctx.user_id)
        return ''

    async def handler(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in events:
            await inner.run('from the handler')

    payloads: list[dict[str, Any]] = []
    outer = Agent(TestModel(), name='outer')

    @outer.instructions
    def capture(ctx: RunContext[object]) -> str:
        payloads.append(_round_trip(ctx))
        return ''

    await outer.run('hi', user_id='u-7')
    [payload] = payloads
    ctx = DurableRunContext.restore(payload, deps=None, agent=outer, engine_spec=SPEC)
    durability = ThirdPartyJsonDurability()
    durability._event_stream_handler = handler  # pyright: ignore[reportPrivateUsage]

    async def unit() -> None:
        await durability._event_stream_handler_operation(  # pyright: ignore[reportPrivateUsage]
            EventStreamHandlerParams(Progress(), run_context=ctx)
        )

    await contextvars.Context().run(asyncio.ensure_future, unit())
    assert seen == ['u-7']


async def test_subclass_carries_extra_fields():
    class PromptRunContext(DurableRunContext[Any]):
        @classmethod
        def serialize_run_context(cls, ctx: RunContext[Any]) -> dict[str, Any]:
            return {**super().serialize_run_context(ctx), 'prompt': ctx.prompt}

    payloads: list[dict[str, Any]] = []
    agent = Agent(TestModel(), name='example', deps_type=type(None))

    @agent.tool
    def capture(ctx: RunContext[None]) -> str:
        payloads.append(PromptRunContext.serialize_run_context(ctx))
        return 'ok'

    await agent.run('hello')
    ctx = PromptRunContext.restore(payloads[0], deps=None, agent=None, engine_spec=SPEC)

    assert ctx.prompt == 'hello'
    assert ctx.agent is None


async def test_validation_context_is_rebuilt_from_the_agent_on_first_read():
    calls: list[str | None] = []

    def build_validation_context(ctx: RunContext[str]) -> dict[str, str]:
        calls.append(ctx.tool_name)
        return {'tenant': ctx.deps}

    payloads: list[dict[str, Any]] = []
    agent = Agent(TestModel(), name='example', deps_type=str, validation_context=build_validation_context)

    @agent.tool
    def capture(ctx: RunContext[str]) -> str:
        payloads.append(_round_trip(ctx))
        return 'ok'

    await agent.run('hello', deps='acme')
    calls.clear()

    ctx = DurableRunContext.restore(payloads[0], deps='acme', agent=agent, engine_spec=SPEC)
    assert calls == []
    assert ctx.validation_context == {'tenant': 'acme'}
    assert ctx.validation_context == {'tenant': 'acme'}
    assert calls == ['capture']

    without_agent = DurableRunContext.restore(payloads[0], deps='acme', agent=None, engine_spec=SPEC)
    with pytest.raises(UserError, match="'validation_context' is not available"):
        without_agent.validation_context


async def test_revalidate_function_call_rebuilds_the_tool_and_validated_arguments():
    payloads: list[dict[str, Any]] = []
    toolset = FunctionToolset[None]()

    @toolset.tool
    def add(ctx: RunContext[None], a: int, b: int) -> int:
        payloads.append(_round_trip(ctx))
        return a + b

    agent = Agent(TestModel(), name='example', deps_type=type(None), toolsets=[toolset])
    await agent.run('hello')
    ctx = DurableRunContext.restore(payloads[0], deps=None, agent=agent, engine_spec=SPEC)

    params = await revalidate_function_call(
        toolset, ToolsetCallToolParams('add', tool_args={'a': '1', 'b': 2}, ctx=ctx, tool=None), engine_spec=SPEC
    )
    assert params.tool is not None
    assert params.tool_args == {'a': 1, 'b': 2}

    with pytest.raises(UserError, match=r"Tool 'gone' not found in toolset .* not supported with Example"):
        await revalidate_function_call(
            toolset, ToolsetCallToolParams('gone', tool_args={}, ctx=ctx, tool=None), engine_spec=SPEC
        )


class Job(BaseModel):
    data: Any = None
    dry_run: bool = False


async def test_revalidate_function_call_reads_a_single_model_argument_as_it_was_validated():
    """Arguments for a model with a field named after the tool's parameter come back as they were validated.

    Validated, they're `{'data': Job(...)}`; transported, `{'data': {'data': ..., 'dry_run': True}}`, which also
    reads as a `Job` whose `data` field holds everything else. A tool whose validator isn't the
    toolset's own, which no engine produces, validates its arguments as given.
    """
    toolset = FunctionToolset[None]()

    @toolset.tool_plain
    def run_job(data: Job) -> str:  # pragma: no cover
        return 'done'

    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['run_job']
    validated = tool.args_validator.validate_python({'data': {'path': '/reports'}, 'dry_run': True})
    transported = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], validated))

    params = await revalidate_function_call(
        toolset, ToolsetCallToolParams('run_job', tool_args=transported, ctx=ctx, tool=tool), engine_spec=SPEC
    )
    assert params.tool_args == {'data': Job(data={'path': '/reports'}, dry_run=True)}

    foreign = replace(tool, args_validator=TypeAdapter(dict[str, Any]).validator)
    params = await revalidate_function_call(
        toolset, ToolsetCallToolParams('run_job', tool_args=transported, ctx=ctx, tool=foreign), engine_spec=SPEC
    )
    assert params.tool_args == transported


class Venue(TypedDict):
    room: Annotated[str, Field(alias='roomName')]


@dataclass
class Seat:
    row: Annotated[int, Field(alias='rowNumber')]


class Place(BaseModel):
    city: str = Field(alias='cityName')


class Revision(BaseModel):
    draft: int = Field(0, alias='draftNumber', exclude=True)
    number: int = Field(alias='draft')


class Card(BaseModel):
    id: str = Field(alias='cardId')


class Bank(BaseModel):
    id: str = Field(alias='bankId')


class Node(BaseModel):
    name: str
    children: list[Node] = []


class Lodging(BaseModel):
    city: str = Field(serialization_alias='cityOut')


class Room(BaseModel):
    room: str = Field(serialization_alias='roomOut', validation_alias=AliasChoices('room', 'roomOut'))
    floor: int = Field(validation_alias=AliasChoices('floorIn', 'floorOut'), serialization_alias='floorOut')


def alias(city: Annotated[str, Field(alias='cityName')]) -> None:
    pass


def alias_choices(city: Annotated[str, Field(validation_alias=AliasChoices('cityName', 'town'))]) -> None:
    pass


def alias_path(city: Annotated[str, Field(validation_alias=AliasPath('place', 'city'))]) -> None:
    pass


def alias_default(city: Annotated[str, Field(alias='cityName')] = 'Paris') -> None:
    pass


def alias_kwargs(city: Annotated[str, Field(alias='cityName')], **counts: int) -> None:
    pass


def typed_dict(venue: Venue, guests: int) -> None:
    pass


def single_typed_dict(venue: Venue) -> None:
    pass


def stdlib_dataclass(seat: Seat, guests: int) -> None:
    pass


def model(place: Place, guests: int) -> None:
    pass


def excluded_field(revision: Revision, guests: int) -> None:
    pass


def alias_excluded_field(revision: Revision, guests: Annotated[int, Field(alias='guestCount')]) -> None:
    pass


def alias_union(payment: Card | Bank, guests: Annotated[int, Field(alias='guestCount')]) -> None:
    pass


def recursive_model(tree: Node, depth: int) -> None:
    pass


def alias_recursive_model(tree: Node, depth: Annotated[int, Field(alias='maxDepth')]) -> None:
    pass


def serialization_alias(lodging: Lodging, guests: int) -> None:
    pass


def serialization_alias_choices(room: Room, guests: int) -> None:
    pass


@dataclass(frozen=True)
class RevalidationCase:
    id: str
    function: Callable[..., None]
    model_args: dict[str, Any]
    wire: Literal['by_name', 'by_alias']
    """How nested models are written: by Python name through `JSON_CODEC`, by alias in built-in engine tool calls."""
    shipped: dict[str, Any]
    rejected: str | None = None
    """Why revalidation rejects the shipped arguments: a nested value ships under a key its validation doesn't read."""


NESTED_BY_NAME = 'nested models shipped by Python name: https://github.com/pydantic/pydantic-ai/issues/13568'
NO_ALIASES = 'TypedDict and dataclass values ship by Python name: https://github.com/pydantic/pydantic-ai/issues/13440'
SERIALIZATION_ONLY = 'serialization alias not read by validation: https://github.com/pydantic/pydantic-ai/issues/13567'

REVALIDATION_CASES = [
    RevalidationCase('alias', alias, {'cityName': 'Paris'}, 'by_name', {'city': 'Paris'}),
    RevalidationCase('alias-choices', alias_choices, {'town': 'Paris'}, 'by_name', {'city': 'Paris'}),
    RevalidationCase('alias-path', alias_path, {'place': {'city': 'Paris'}}, 'by_name', {'city': 'Paris'}),
    RevalidationCase('alias-default', alias_default, {}, 'by_name', {'city': 'Paris'}),
    RevalidationCase(
        'alias-kwargs', alias_kwargs, {'cityName': 'Paris', 'nights': 2}, 'by_name', {'city': 'Paris', 'nights': 2}
    ),
    RevalidationCase(
        'typed-dict',
        typed_dict,
        {'venue': {'roomName': 'A1'}, 'guests': 2},
        'by_alias',
        {'venue': {'room': 'A1'}, 'guests': 2},
        rejected=NO_ALIASES,
    ),
    RevalidationCase(
        'single-typed-dict',
        single_typed_dict,
        {'roomName': 'A1'},
        'by_alias',
        {'venue': {'room': 'A1'}},
        rejected=NO_ALIASES,
    ),
    RevalidationCase(
        'stdlib-dataclass',
        stdlib_dataclass,
        {'seat': {'rowNumber': 3}, 'guests': 2},
        'by_alias',
        {'seat': {'row': 3}, 'guests': 2},
        rejected=NO_ALIASES,
    ),
    RevalidationCase(
        'model-by-name',
        model,
        {'place': {'cityName': 'Paris'}, 'guests': 2},
        'by_name',
        {'place': {'city': 'Paris'}, 'guests': 2},
        rejected=NESTED_BY_NAME,
    ),
    RevalidationCase(
        'model-by-alias',
        model,
        {'place': {'cityName': 'Paris'}, 'guests': 2},
        'by_alias',
        {'place': {'cityName': 'Paris'}, 'guests': 2},
    ),
    RevalidationCase(
        'excluded-field',
        excluded_field,
        {'revision': {'draft': 7}, 'guests': 2},
        'by_alias',
        {'revision': {'draft': 7}, 'guests': 2},
    ),
    RevalidationCase(
        'alias-excluded-field',
        alias_excluded_field,
        {'revision': {'draft': 7}, 'guestCount': 2},
        'by_alias',
        {'revision': {'draft': 7}, 'guests': 2},
    ),
    RevalidationCase(
        'alias-union-by-alias',
        alias_union,
        {'payment': {'bankId': 'B1'}, 'guestCount': 2},
        'by_alias',
        {'payment': {'bankId': 'B1'}, 'guests': 2},
    ),
    RevalidationCase(
        'alias-union-by-name',
        alias_union,
        {'payment': {'bankId': 'B1'}, 'guestCount': 2},
        'by_name',
        {'payment': {'id': 'B1'}, 'guests': 2},
        rejected=NESTED_BY_NAME,
    ),
    RevalidationCase(
        'recursive-model',
        recursive_model,
        {'tree': {'name': 'root', 'children': [{'name': 'leaf'}]}, 'depth': 2},
        'by_alias',
        {'tree': {'name': 'root', 'children': [{'name': 'leaf', 'children': []}]}, 'depth': 2},
    ),
    RevalidationCase(
        'alias-recursive-model',
        alias_recursive_model,
        {'tree': {'name': 'root', 'children': [{'name': 'leaf'}]}, 'maxDepth': 2},
        'by_alias',
        {'tree': {'name': 'root', 'children': [{'name': 'leaf', 'children': []}]}, 'depth': 2},
    ),
    RevalidationCase(
        'serialization-alias',
        serialization_alias,
        {'lodging': {'city': 'Paris'}, 'guests': 2},
        'by_alias',
        {'lodging': {'cityOut': 'Paris'}, 'guests': 2},
        rejected=SERIALIZATION_ONLY,
    ),
    RevalidationCase(
        'serialization-alias-choices',
        serialization_alias_choices,
        {'room': {'room': 'A1', 'floorIn': 3}, 'guests': 2},
        'by_alias',
        {'room': {'roomOut': 'A1', 'floorOut': 3}, 'guests': 2},
    ),
]


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in REVALIDATION_CASES])
async def test_revalidate_function_call_reads_aliased_arguments_as_they_were_validated(case: RevalidationCase):
    """Arguments keyed by Python name come back as they were validated, even where a parameter's schema reads an alias.

    Validated arguments are keyed by Python name. Each engine ships them as its serializer writes them, and
    the model-facing validator reads aliases only. When that reading fails, only the parameters are read by
    Python name: nested values keep reading aliases, so they come back as the tool's hooks saw them. Read by
    name, `Revision.draft` in `alias-excluded-field` would get the value of `number`, which ships under the key
    `draft`, and the payment in `alias-union-by-name` would become a `Card`. Not a VCR test: no model request
    is involved.
    """
    toolset = FunctionToolset[None]([case.function])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    name = case.function.__name__
    tool = (await toolset.get_tools(ctx))[name]
    validated = tool.args_validator.validate_python(case.model_args)
    if case.wire == 'by_name':
        assert JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], validated)) == case.shipped
    else:
        assert to_jsonable_python(validated, by_alias=True) == case.shipped

    params = ToolsetCallToolParams(name, tool_args=case.shipped, ctx=ctx, tool=tool)
    if case.rejected is None:
        assert (await revalidate_function_call(toolset, params, engine_spec=SPEC)).tool_args == validated
    else:
        with pytest.raises(ValidationError, match='Field required'):
            await revalidate_function_call(toolset, params, engine_spec=SPEC)


class Creds(BaseModel):
    token: SecretStr
    key: SecretBytes = Field(alias='apiKey')


class Grant(BaseModel):
    token: SecretStr
    scopes: Json[list[str]]

    @computed_field
    @property
    def scope_count(self) -> int:
        return len(self.scopes)


@dataclass
class Vault:
    pin: Secret[int]


class Note(TypedDict):
    text: SecretStr | None


def login(
    token: SecretStr,
    creds: Creds,
    pin: Secret[int],
    logins: list[Creds],
    keys: dict[str, SecretBytes],
    pins: dict[int, SecretStr],
    vault: Vault,
    note: Note,
    grant: Grant,
    label: str,
    **extra: SecretStr,
) -> str:
    return 'ok'  # pragma: no cover


def _revealed(value: Any) -> Any:
    """`value` with each secret replaced by its value, and each model, dataclass or `TypedDict` by its fields."""
    if isinstance(value, Secret | SecretStr | SecretBytes):
        # `isinstance` leaves `Secret`'s type parameter unknown.
        return cast(Secret[Any] | SecretStr | SecretBytes, value).get_secret_value()
    if isinstance(value, BaseModel):
        return _revealed(dict(value))
    if isinstance(value, Vault):
        return _revealed(vars(value))
    if isinstance(value, dict):
        return {key: _revealed(item) for key, item in value.items()}  # pyright: ignore[reportUnknownVariableType]
    if isinstance(value, list):
        return [_revealed(item) for item in value]  # pyright: ignore[reportUnknownVariableType]
    return value


@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_sends_secret_values(round_trip: bool):
    """Secrets in a function tool's arguments cross a durable boundary as their values, not as `'**********'`.

    Pydantic dumps `SecretStr`, `SecretBytes` and `Secret[T]` as the mask in JSON mode, and the worker would validate
    the mask as the secret. So each argument whose parameter takes a secret is dumped with each secret replaced by its
    value: at the top level, nested in a model with an aliased field, in a list, in dicts with string and integer
    keys, in a dataclass and a `TypedDict`, next to a `Json` field and a computed field, and taken by `**kwargs`.
    Engines dump with `by_alias=True`, and Temporal, Render and Azure Durable Task with `round_trip=True`, which leaves
    the computed field out. Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([login])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['login']
    creds = {'token': 'hunter2', 'apiKey': 'k3y'}
    validated = tool.args_validator.validate_python(
        {
            'token': 'hunter2',
            'creds': creds,
            'pin': 1234,
            'logins': [creds, {'token': 'swordfish', 'apiKey': 'k4y'}],
            'keys': {'primary': 'k5y'},
            'pins': {7: 'p1n'},
            'vault': {'pin': 5678},
            'note': {'text': 'memo'},
            'grant': {'token': 'g0', 'scopes': '["read"]'},
            'label': 'work',
            'otp': '000111',
        }
    )

    dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)
    shown = dumped
    if round_trip:
        # `round_trip=True` leaves the computed field out.
        assert 'scope_count' not in dumped['grant']
        shown = dumped | {'grant': dumped['grant'] | {'scope_count': 1}}

    assert shown == snapshot(
        {
            'token': 'hunter2',
            'creds': {'token': 'hunter2', 'apiKey': b'k3y'},
            'pin': 1234,
            'logins': [{'token': 'hunter2', 'apiKey': b'k3y'}, {'token': 'swordfish', 'apiKey': b'k4y'}],
            'keys': {'primary': b'k5y'},
            'pins': {'7': 'p1n'},
            'vault': {'pin': 5678},
            'note': {'text': 'memo'},
            'grant': {'token': 'g0', 'scopes': '["read"]', 'scope_count': 1},
            'label': 'work',
            'otp': '000111',
        }
    )
    assert dumped['label'] is validated['label']

    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    params = ToolsetCallToolParams('login', tool_args=shipped, ctx=ctx, tool=tool)
    revalidated = (await revalidate_function_call(toolset, params, engine_spec=SPEC)).tool_args
    assert _revealed(revalidated) == _revealed(validated)


class LabelledKeyA(TypedDict):
    kind: Literal['a']
    key: SecretBytes


class LabelledKeyB(TypedDict):
    kind: Literal['b']
    key: SecretBytes


def labelled_key(key: Annotated[LabelledKeyA, Tag('a')] | Annotated[LabelledKeyB, Tag('b')]) -> str:
    return 'ok'  # pragma: no cover


async def test_dump_json_function_args_reveals_a_labelled_union_secret_by_default():
    """The dump Temporal's `temporalize_function_toolset` makes reveals a labelled-union secret.

    That path calls `dump_json_function_args` with no gate answer, reaching `FunctionSchema.dump_json_parameters`
    at its default, while the shared dispatch's `dump_function_call_args` defaults the other way. Pinning the
    revealing default here keeps the two from being mixed up. Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([labelled_key])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['labelled_key']
    validated = tool.args_validator.validate_python({'key': {'kind': 'b', 'key': b'text'}})

    dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=True)

    assert dumped == {'key': {'kind': 'b', 'key': b'text'}}


class LabelledSecretA(BaseModel):
    kind: Literal['a'] = 'a'
    key: SecretStr


class LabelledSecretB(BaseModel):
    kind: Literal['b'] = 'b'
    note: str = 'n'


LabelledSecretChoice = Annotated[LabelledSecretA, Tag('a')] | Annotated[LabelledSecretB, Tag('b')]


def labelled_model_choice(choice: LabelledSecretChoice) -> str:
    return 'ok'  # pragma: no cover


@dataclass
class LabelledPin:
    pin: Secret[int]


def _revealed_labelled(value: Any) -> Any:
    """`_revealed` with a dataclass choice shown as its fields, which `_revealed` leaves as the instance."""
    revealed = _revealed(value)
    if isinstance(revealed, LabelledPin):
        return {'pin': revealed.pin.get_secret_value()}
    if isinstance(revealed, dict):
        return {key: _revealed_labelled(item) for key, item in revealed.items()}  # pyright: ignore[reportUnknownVariableType]
    if isinstance(revealed, list):
        return [_revealed_labelled(item) for item in revealed]  # pyright: ignore[reportUnknownVariableType]
    return revealed


def labelled_dataclass_choice(choice: Annotated[LabelledPin, Tag('pin')] | Annotated[LabelledSecretB, Tag('b')]) -> str:
    return 'ok'  # pragma: no cover


def labelled_in_containers(
    many: list[LabelledSecretChoice],
    by_name: dict[str, LabelledSecretChoice],
    maybe: LabelledSecretChoice | None = None,
) -> str:
    return 'ok'  # pragma: no cover


def labelled_with_default(choice: LabelledSecretChoice = LabelledSecretA(key=SecretStr('dummy-default'))) -> str:
    return 'ok'  # pragma: no cover


def labelled_in_kwargs(**choices: LabelledSecretChoice) -> str:
    return 'ok'  # pragma: no cover


class LabelledHolder(BaseModel):
    name: str
    choice: LabelledSecretChoice


def labelled_single_model(holder: LabelledHolder) -> str:
    return 'ok'  # pragma: no cover


class OuterWithLabelled(BaseModel):
    token: SecretStr
    choice: LabelledSecretChoice


def secret_outside_labelled_too(outer: OuterWithLabelled) -> str:
    return 'ok'  # pragma: no cover


class JsonBesideLabelled(BaseModel):
    payload: Json[dict[str, int]]
    choice: LabelledSecretChoice


def json_beside_labelled(holder: JsonBesideLabelled) -> str:
    return 'ok'  # pragma: no cover


def labelled_secret_and_plain(token: SecretStr, choice: LabelledSecretChoice) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize('round_trip', [False, True])
@pytest.mark.parametrize(
    'function,raw',
    [
        pytest.param(labelled_key, {'key': {'kind': 'b', 'key': b'text'}}, id='typeddict-secretbytes'),
        pytest.param(labelled_model_choice, {'choice': {'kind': 'a', 'key': 'dummy-key'}}, id='model-secretstr'),
        pytest.param(labelled_dataclass_choice, {'choice': {'pin': 1234}}, id='dataclass-secretint'),
        pytest.param(
            labelled_in_containers,
            {
                'many': [{'kind': 'a', 'key': 'dummy-1'}, {'kind': 'b'}],
                'by_name': {'x': {'kind': 'a', 'key': 'dummy-2'}},
                'maybe': {'kind': 'a', 'key': 'dummy-3'},
            },
            id='list-dict-optional',
        ),
        pytest.param(labelled_with_default, {}, id='default-the-model-never-sent'),
        pytest.param(labelled_in_kwargs, {'x': {'kind': 'a', 'key': 'dummy-kw'}, 'y': {'kind': 'b'}}, id='kwargs'),
        pytest.param(
            labelled_single_model,
            {'holder': {'name': 'n', 'choice': {'kind': 'a', 'key': 'dummy-single'}}},
            id='single-model',
        ),
    ],
)
async def test_dump_json_function_args_reveals_secrets_inside_labelled_union_choices(
    function: Callable[..., str], raw: dict[str, Any], round_trip: bool
):
    """A secret whose parameter takes one only inside labelled-union choices is sent as its value.

    Every shape the search must descend tuples for: a `TypedDict` and a model choice, a dataclass choice, in a
    list, a dict and an optional, a default the model never sent, in `**kwargs`, and in a single model argument.
    The dump revalidates to the validated arguments and warns about nothing. Not a VCR test: no model request
    is involved.
    """
    toolset = FunctionToolset[None]([function])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))[function.__name__]
    validated = tool.args_validator.validate_python(raw)

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)

    assert _revealed_labelled(dumped) == _revealed_labelled(validated)
    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    params = ToolsetCallToolParams(function.__name__, tool_args=shipped, ctx=ctx, tool=tool)
    revalidated = (await revalidate_function_call(toolset, params, engine_spec=SPEC)).tool_args
    assert _revealed_labelled(revalidated) == _revealed_labelled(validated)


@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_leaves_a_labelled_union_value_without_a_secret_as_it_is(round_trip: bool):
    """A labelled-union value holding no secret is returned as it is, the same object the validator produced.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([labelled_in_containers])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['labelled_in_containers']
    validated = tool.args_validator.validate_python({'many': [{'kind': 'b'}], 'by_name': {}, 'maybe': None})

    dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)

    assert dumped['many'] is validated['many']
    assert dumped['by_name'] is validated['by_name']
    assert dumped == validated


class PythonModeRaising(BaseModel):
    kind: Literal['pmr'] = 'pmr'
    key: SecretStr

    @model_serializer(mode='wrap')
    def dump_model(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> Any:
        if info.mode == 'python':
            raise RuntimeError('python mode')
        return handler(self)


def python_mode_choice(choice: Annotated[PythonModeRaising, Tag('pmr')] | Annotated[LabelledSecretB, Tag('b')]) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_gate_off_keeps_labelled_secret_masked_and_reveals_the_plain_one(
    round_trip: bool,
):
    """Where the replay gate is off, a labelled secret stays masked and a plain secret beside it is revealed.

    A `Json` field beside the labelled choice dumps as a JSON string as it does on main, its choice's secret
    masked in that dump. Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([labelled_secret_and_plain])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['labelled_secret_and_plain']
    validated = tool.args_validator.validate_python(
        {'token': 'dummy-token', 'choice': {'kind': 'a', 'key': 'dummy-key'}}
    )

    gated_off = toolset.tools['labelled_secret_and_plain'].function_schema.dump_json_parameters(
        validated, by_alias=True, round_trip=round_trip, reveals_labelled_secrets=False
    )

    assert gated_off['choice'] is validated['choice']
    assert gated_off['token'] == 'dummy-token'

    json_toolset = FunctionToolset[None]([json_beside_labelled])
    json_tool = (await json_toolset.get_tools(ctx))['json_beside_labelled']
    json_validated = json_tool.args_validator.validate_python(
        {'holder': {'payload': '{"a": 1}', 'choice': {'kind': 'a', 'key': 'dummy-key'}}}
    )
    gated_json = json_toolset.tools['json_beside_labelled'].function_schema.dump_json_parameters(
        json_validated, by_alias=True, round_trip=round_trip, reveals_labelled_secrets=False
    )
    assert gated_json['holder']['payload'] == '{"a":1}'
    assert gated_json['holder']['choice']['key'] == '**********'

    kwargs_toolset = FunctionToolset[None]([labelled_in_kwargs])
    kwargs_tool = (await kwargs_toolset.get_tools(ctx))['labelled_in_kwargs']
    kwargs_validated = kwargs_tool.args_validator.validate_python({'x': {'kind': 'a', 'key': 'dummy-kw'}})
    gated_kwargs = kwargs_toolset.tools['labelled_in_kwargs'].function_schema.dump_json_parameters(
        kwargs_validated, by_alias=True, round_trip=round_trip, reveals_labelled_secrets=False
    )
    assert gated_kwargs['x'] is kwargs_validated['x']

    # A choice whose model serializer raises in Python mode dumps gated off without running it, as main did.
    pmr_toolset = FunctionToolset[None]([python_mode_choice])
    pmr_tool = (await pmr_toolset.get_tools(ctx))['python_mode_choice']
    pmr_validated = pmr_tool.args_validator.validate_python({'choice': {'kind': 'pmr', 'key': 'dummy-pmr'}})
    gated_pmr = pmr_toolset.tools['python_mode_choice'].function_schema.dump_json_parameters(
        pmr_validated, by_alias=True, round_trip=round_trip, reveals_labelled_secrets=False
    )
    assert gated_pmr['choice'] is pmr_validated['choice']


class JsonModeOnlyChoice(BaseModel):
    kind: Literal['jmo'] = 'jmo'
    name: str
    key: SecretStr | None = None

    @field_serializer('name')
    def dump_name(self, value: str, info: SerializationInfo) -> str:
        if info.mode != 'json':
            raise PydanticSerializationError('`name` serializes only as JSON')
        return value


def json_mode_only_choice(
    choice: Annotated[JsonModeOnlyChoice, Tag('jmo')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_keeps_a_json_only_serializer_choice_without_a_secret_working(round_trip: bool):
    """A labelled choice whose serializer fails outside JSON mode dumps as it does on main, secret or not.

    With no secret in the value nothing beyond main's dump runs, so the argument goes out untouched, as main
    sent it. Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([json_mode_only_choice])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['json_mode_only_choice']
    validated = tool.args_validator.validate_python({'choice': {'kind': 'jmo', 'name': 'dummy-name'}})

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)

    assert dumped['choice'] is validated['choice']
    assert dumped == validated


@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_reveals_a_secret_in_a_json_only_serializer_choice(
    round_trip: bool,
):
    """A secret in such a choice is revealed from the one JSON-mode dump, with no warning.

    No Python-mode dump runs, so a serializer that fails outside JSON mode does not stop the reveal.
    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([json_mode_only_choice])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['json_mode_only_choice']
    validated = tool.args_validator.validate_python(
        {'choice': {'kind': 'jmo', 'name': 'dummy-name', 'key': 'dummy-key'}}
    )

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)

    assert dumped == {'choice': {'kind': 'jmo', 'name': 'dummy-name', 'key': 'dummy-key'}}
    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    assert shipped['choice']['key'] == 'dummy-key'


class Base64LabelledChoice(BaseModel):
    model_config = ConfigDict(val_json_bytes='base64')
    kind: Literal['b64'] = 'b64'
    key: SecretBytes
    label: SecretStr = SecretStr('dummy-label')


class HexLabelledChoice(BaseModel):
    model_config = ConfigDict(val_json_bytes='hex')
    kind: Literal['hex'] = 'hex'
    key: SecretBytes


class Utf8LabelledChoice(BaseModel):
    kind: Literal['utf8'] = 'utf8'
    key: SecretBytes


def base64_labelled_choice(
    choice: Annotated[Base64LabelledChoice, Tag('b64')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


def base64_labelled_kwargs(
    **choices: Annotated[Base64LabelledChoice, Tag('b64')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


def disagreeing_labelled_choices(
    choice: Annotated[Base64LabelledChoice, Tag('b64')]
    | Annotated[HexLabelledChoice, Tag('hex')]
    | Annotated[Utf8LabelledChoice, Tag('utf8')],
) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize(
    'function,raw,path,raises',
    [
        pytest.param(
            base64_labelled_choice, {'choice': {'kind': 'b64', 'key': 'ZHVtbXk='}}, '`choice.key`', True, id='base64'
        ),
        pytest.param(
            disagreeing_labelled_choices,
            {'choice': {'kind': 'hex', 'key': 'cafe'}},
            '`choice.key`',
            True,
            id='hex-disagreeing',
        ),
        pytest.param(
            disagreeing_labelled_choices,
            {'choice': {'kind': 'utf8', 'key': 'dummy-utf8'}},
            '`choice.key`',
            False,
            id='utf8-disagreeing',
        ),
        pytest.param(
            base64_labelled_kwargs,
            {'x': {'kind': 'b64', 'key': 'ZHVtbXk='}},
            '`x.key`',
            True,
            id='base64-kwargs',
        ),
    ],
)
async def test_dump_json_function_args_keeps_labelled_secret_bytes_masked_where_a_config_reads_them_encoded(
    function: Callable[..., str], raw: dict[str, Any], path: str, raises: bool
):
    """Secret bytes a config reads as `base64` or `hex` stay masked in a labelled choice, with the warning.

    A `SecretStr` beside the bytes in the same choice is still revealed. Shipping the dump and revalidating it
    fails where the config reads base64 or hex, and the error holds the mask, never the secret's bytes. Not a
    VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([function])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))[function.__name__]
    validated = tool.args_validator.validate_python(raw)

    with pytest.warns(UserWarning, match=re.escape(path)):
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True)

    choice_dumped = dumped['choice'] if 'choice' in dumped else dumped['x']
    assert choice_dumped['key'] == '**********'
    if 'label' in choice_dumped:
        assert choice_dumped['label'] == 'dummy-label'
    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    params = ToolsetCallToolParams(function.__name__, tool_args=shipped, ctx=ctx, tool=tool)
    if raises:
        # A worker revalidating the shipped dump fails on the mask, which is neither valid base64 nor hex text.
        with pytest.raises(ValidationError) as raised:
            await revalidate_function_call(toolset, params, engine_spec=SPEC)
        assert '**********' in str(raised.value)
        assert 'dummy' not in str(raised.value)
        assert 'ZHVtbXk' not in str(raised.value)
    else:
        # Read as UTF-8 the mask is valid bytes, so the worker takes it as the secret: the warning is the
        # only signal, which is why the masked bytes are never silently encodable from the dump.
        revalidated = (await revalidate_function_call(toolset, params, engine_spec=SPEC)).tool_args
        assert _revealed(revalidated)['choice']['key'] == b'**********'


class ReversingKeys(BaseModel):
    keys: list[SecretStr]

    @field_serializer('keys', when_used='json')
    def reverse(self, keys: list[SecretStr]) -> list[SecretStr]:
        return keys[::-1]


def reordering_labelled_choice(
    choice: Annotated[ReversingKeys, Tag('r')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


async def test_dump_json_function_args_keeps_a_secret_a_choice_serializer_reorders_masked_with_one_warning():
    """A choice model whose serializer reorders its secrets keeps the whole argument masked, warned once per tool.

    A serializer function of the argument's own over a secret may move it in JSON mode only, so no place in
    the dump can be trusted to pair with its value. Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([reordering_labelled_choice])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['reordering_labelled_choice']
    validated = tool.args_validator.validate_python({'choice': {'keys': ['dummy-1', 'dummy-2']}})

    with pytest.warns(UserWarning, match=r'`choice`'):
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True)
    assert dumped['choice'] is validated['choice']
    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    assert shipped == {'choice': {'keys': ['**********', '**********']}}

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert dump_json_function_args(toolset, tool, validated, by_alias=True) == dumped


class _DrainSecretChoice(BaseModel):
    kind: Literal['drain'] = 'drain'
    key: SecretStr
    items: Iterable[int]

    @field_serializer('items')
    def dump_items(self, items: Iterable[int]) -> list[int]:
        return list(items)


class _DrainNoteChoice(BaseModel):
    kind: Literal['drainnote'] = 'drainnote'
    items: Iterable[int]

    @field_serializer('items')
    def dump_items(self, items: Iterable[int]) -> list[int]:
        return list(items)


def drain_beside_secret(
    choice: Annotated[_DrainSecretChoice, Tag('drain')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


def drain_in_sibling(
    choices: list[Annotated[_DrainSecretChoice, Tag('drain')] | Annotated[_DrainNoteChoice, Tag('drainnote')]],
) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize(
    'function,raw,expected',
    [
        pytest.param(
            drain_beside_secret,
            {'choice': {'kind': 'drain', 'key': 'dummy', 'items': [1, 2, 3]}},
            {'choice': {'kind': 'drain', 'key': 'dummy', 'items': [1, 2, 3]}},
            id='beside-the-secret',
        ),
        pytest.param(
            drain_in_sibling,
            {
                'choices': [
                    {'kind': 'drain', 'key': 'dummy', 'items': [1]},
                    {'kind': 'drainnote', 'items': [1, 2, 3]},
                ]
            },
            {
                'choices': [
                    {'kind': 'drain', 'key': 'dummy', 'items': [1]},
                    {'kind': 'drainnote', 'items': [1, 2, 3]},
                ]
            },
            id='in-the-next-item',
        ),
    ],
)
@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_reveals_a_labelled_secret_beside_a_one_shot_iterator(
    function: Callable[..., str], raw: dict[str, Any], expected: dict[str, Any], round_trip: bool
):
    """A one-shot iterator beside the secret is serialized once, by the engine's dump, and arrives intact.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([function])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))[function.__name__]
    validated = tool.args_validator.validate_python(raw)

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)

    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    assert shipped == expected


class _FormattedDateChoice(BaseModel):
    kind: Literal['date'] = 'date'
    key: SecretStr
    when: datetime

    @field_serializer('when')
    def dump_when(self, when: datetime) -> str:
        return when.strftime('%d/%m/%Y')


def formatted_date_beside_secret(
    choice: Annotated[_FormattedDateChoice, Tag('date')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_reveals_a_labelled_secret_beside_a_formatted_date(round_trip: bool):
    """A date with a serializer of its own beside the secret keeps the serializer's form, as `main` sends it.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([formatted_date_beside_secret])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['formatted_date_beside_secret']
    validated = tool.args_validator.validate_python({'choice': {'kind': 'date', 'key': 'dummy', 'when': '2026-02-01'}})

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)

    assert dumped == {'choice': {'kind': 'date', 'key': 'dummy', 'when': '01/02/2026'}}


class _Base64BytesBesideSecret(BaseModel):
    model_config = ConfigDict(ser_json_bytes='base64', val_json_bytes='base64')
    kind: Literal['b64m'] = 'b64m'
    key: SecretStr
    blob: bytes


def base64_bytes_beside_secret(
    choice: Annotated[_Base64BytesBesideSecret, Tag('b64m')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_reveals_a_labelled_secret_beside_base64_bytes(round_trip: bool):
    """Base64 bytes beside the secret keep the model's encoding, as `main` sends them.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([base64_bytes_beside_secret])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['base64_bytes_beside_secret']
    validated = tool.args_validator.validate_python({'choice': {'kind': 'b64m', 'key': 'dummy', 'blob': b'\xff\x00'}})

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)

    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    assert shipped == {
        'choice': {'kind': 'b64m', 'key': 'dummy', 'blob': base64.urlsafe_b64encode(b'\xff\x00').decode()}
    }


@dataclass(slots=True)
class _SlotsSecretDataclass:
    key: SecretStr
    n: int = 1


@dataclass(slots=True)
class _SlotsNoteDataclass:
    note: str


def slots_secret_choice(
    choice: Annotated[_SlotsSecretDataclass, Tag('slots')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


def slots_note_choice(
    choice: Annotated[LabelledSecretA, Tag('a')] | Annotated[_SlotsNoteDataclass, Tag('slotsnote')],
) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_reveals_a_secret_in_a_slots_dataclass(round_trip: bool):
    """A `slots=True` dataclass choice reveals its secret, read from its declared fields.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([slots_secret_choice, slots_note_choice])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tools = await toolset.get_tools(ctx)

    validated = tools['slots_secret_choice'].args_validator.validate_python({'choice': {'key': 'dummy'}})
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dumped = dump_json_function_args(
            toolset, tools['slots_secret_choice'], validated, by_alias=True, round_trip=round_trip
        )
    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    assert shipped == {'choice': {'key': 'dummy', 'n': 1}}

    note_validated = tools['slots_note_choice'].args_validator.validate_python({'choice': {'note': 'q'}})
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        note_dumped = dump_json_function_args(
            toolset, tools['slots_note_choice'], note_validated, by_alias=True, round_trip=round_trip
        )
    assert note_dumped['choice'] is note_validated['choice']


class _InfBesideSecret(BaseModel):
    kind: Literal['infm'] = 'infm'
    key: SecretStr
    ratio: float


def inf_beside_secret(choice: Annotated[_InfBesideSecret, Tag('infm')] | Annotated[LabelledSecretB, Tag('b')]) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_keeps_a_labelled_argument_with_a_non_finite_float_masked(round_trip: bool):
    """A labelled argument holding a float that isn't finite stays as `main` sends it, masked, with the warning.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([inf_beside_secret])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['inf_beside_secret']
    validated = tool.args_validator.validate_python({'choice': {'kind': 'infm', 'key': 'dummy', 'ratio': float('inf')}})

    with pytest.warns(UserWarning, match=r'`choice`'):
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)

    assert dumped['choice'] is validated['choice']
    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    assert shipped['choice']['key'] == '**********'


class _JsonLabelledChoice(BaseModel):
    kind: Literal['jsonlab'] = 'jsonlab'
    data: Json[LabelledSecretA]


def json_labelled_choice(
    choice: Annotated[_JsonLabelledChoice, Tag('jsonlab')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_keeps_a_labelled_argument_with_a_json_value_masked(round_trip: bool):
    """A labelled choice holding a `Json` value keeps the whole argument masked, with the warning.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([json_labelled_choice])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['json_labelled_choice']
    validated = tool.args_validator.validate_python(
        {'choice': {'kind': 'jsonlab', 'data': '{"kind": "a", "key": "dummy-key"}'}}
    )

    with pytest.warns(UserWarning, match=r'`choice`'):
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)

    assert dumped['choice'] is validated['choice']
    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    assert shipped['choice']['data']['key'] == '**********'


class _SwappingSecretFields(BaseModel):
    kind: Literal['swapm'] = 'swapm'
    first: SecretStr
    second: SecretStr

    @model_serializer(mode='wrap', when_used='json')
    def dump_swapped(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        dumped = handler(self)
        assert isinstance(dumped, dict)
        return {**dumped, 'first': dumped['second'], 'second': dumped['first']}


def swapping_secret_fields(
    choice: Annotated[_SwappingSecretFields, Tag('swapm')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


async def test_dump_json_function_args_keeps_swapped_secret_fields_masked():
    """A serializer that swaps two secret fields keeps the whole argument masked, so no secret changes place.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([swapping_secret_fields])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['swapping_secret_fields']
    validated = tool.args_validator.validate_python(
        {'choice': {'kind': 'swapm', 'first': 'dummy-1', 'second': 'dummy-2'}}
    )

    with pytest.warns(UserWarning, match=r'`choice`'):
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True)

    assert dumped['choice'] is validated['choice']
    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    assert shipped == {'choice': {'kind': 'swapm', 'first': '**********', 'second': '**********'}}


class _NonUtf8SecretChoice(BaseModel):
    kind: Literal['nonutf8'] = 'nonutf8'
    key: SecretBytes


def non_utf8_secret_choice(
    choice: Annotated[_NonUtf8SecretChoice, Tag('nonutf8')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_keeps_non_utf8_labelled_secret_bytes_masked(round_trip: bool):
    """Secret bytes that aren't UTF-8 stay masked at their place, with the warning.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([non_utf8_secret_choice])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['non_utf8_secret_choice']
    validated = tool.args_validator.validate_python({'choice': {'kind': 'nonutf8', 'key': b'\xff\xfedummy'}})

    with pytest.warns(UserWarning, match=re.escape('`choice.key`')):
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)

    assert dumped['choice']['key'] == '**********'


class _DeepChoice(BaseModel):
    kind: Literal['deep'] = 'deep'
    size: int = 600
    head: Any = None

    @field_serializer('head', when_used='json')
    def dump_head(self, head: Any) -> None:
        return None

    @model_validator(mode='after')
    def link_head(self) -> _DeepChoice:
        linked: Any = None
        for _ in range(self.size):
            linked = {'next': linked}
        self.head = linked
        return self


def deep_value_choice(choice: Annotated[_DeepChoice, Tag('deep')] | Annotated[LabelledSecretB, Tag('b')]) -> str:
    return 'ok'  # pragma: no cover


async def test_dump_json_function_args_leaves_a_deep_labelled_value_without_a_secret_as_it_is():
    """A value 600 deep holding no secret is left as it is, with no dump of its own.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([deep_value_choice])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['deep_value_choice']
    validated = tool.args_validator.validate_python({'choice': {'kind': 'deep'}})

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=True)

    assert dumped['choice'] is validated['choice']


_COUNTING_SERIALIZER_RUNS: list[str] = []


class _CountingNoteChoice(BaseModel):
    kind: Literal['countnote'] = 'countnote'
    note: str

    @field_serializer('note')
    def dump_note(self, note: str) -> str:
        _COUNTING_SERIALIZER_RUNS.append(note)
        return note


def counting_note_choice(
    choice: Annotated[LabelledSecretA, Tag('a')] | Annotated[_CountingNoteChoice, Tag('countnote')],
) -> str:
    return 'ok'  # pragma: no cover


async def test_dump_json_function_args_leaves_a_labelled_value_without_a_secret_and_runs_no_serializer():
    """A labelled value holding no secret is the same object after the dump, and its serializer has not run.

    Not a VCR test: no model request is involved.
    """
    _COUNTING_SERIALIZER_RUNS.clear()
    toolset = FunctionToolset[None]([counting_note_choice])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['counting_note_choice']
    validated = tool.args_validator.validate_python({'choice': {'kind': 'countnote', 'note': 'quiet'}})

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=True)

    assert dumped['choice'] is validated['choice']
    assert _COUNTING_SERIALIZER_RUNS == []


class IssueKeyA(TypedDict):
    kind: Literal['a']
    key: SecretBytes


class IssueKeyB(TypedDict):
    kind: Literal['b']
    key: SecretBytes


class IssueModelB(BaseModel):
    kind: Literal['n'] = 'n'
    key: SecretStr


def issue_typed_dict_choice(
    labeled: Annotated[IssueKeyA, Tag('a')] | Annotated[IssueKeyB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


def issue_model_choice(labeled: Annotated[LabelledSecretA, Tag('a')] | Annotated[IssueModelB, Tag('n')]) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize(('by_alias', 'round_trip'), [(True, True), (None, False)])
@pytest.mark.parametrize(
    'function,raw,expected',
    [
        pytest.param(
            issue_typed_dict_choice, {'labeled': {'kind': 'b', 'key': b'text'}}, 'text', id='typeddict-secretbytes'
        ),
        pytest.param(issue_model_choice, {'labeled': {'kind': 'n', 'key': 'text'}}, 'text', id='model-secretstr'),
    ],
)
async def test_dump_json_function_args_reveals_labelled_secrets_without_a_validator_in_both_dump_modes(
    function: Callable[..., str], raw: dict[str, Any], expected: str, by_alias: bool | None, round_trip: bool
):
    """A labelled secret with no validator of its own arrives with its value and no warning, in both dump modes.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([function])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))[function.__name__]
    validated = tool.args_validator.validate_python(raw)

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=by_alias, round_trip=round_trip)

    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    assert shipped['labeled']['key'] == expected


def _prefix_once(value: str) -> str:
    if value.startswith('pre-'):
        raise ValueError('already prefixed')
    return 'pre-' + value


def _prefix_secret(secret: SecretStr) -> SecretStr:
    return SecretStr(_prefix_once(secret.get_secret_value()))


class _AfterValidatorSecret(BaseModel):
    kind: Literal['afterv'] = 'afterv'
    key: Annotated[SecretStr, AfterValidator(_prefix_secret)]


class _InsideSecretValidator(BaseModel):
    kind: Literal['insidev'] = 'insidev'
    key: Secret[Annotated[str, AfterValidator(_prefix_once)]]


class _FieldValidatorSecret(BaseModel):
    kind: Literal['fieldv'] = 'fieldv'
    key: SecretStr

    @field_validator('key')
    @classmethod
    def prefix_key(cls, secret: SecretStr) -> SecretStr:
        return _prefix_secret(secret)


class _ModelValidatorSecret(BaseModel):
    kind: Literal['modelv'] = 'modelv'
    key: SecretStr

    @model_validator(mode='after')
    def prefix_key(self) -> _ModelValidatorSecret:
        self.key = _prefix_secret(self.key)
        return self


class _PostInitSecret(BaseModel):
    kind: Literal['postinitv'] = 'postinitv'
    key: SecretStr

    def model_post_init(self, context: Any) -> None:
        self.key = _prefix_secret(self.key)


class _UpperPatternSecret(BaseModel):
    kind: Literal['upperv'] = 'upperv'
    key: Secret[Annotated[str, StringConstraints(to_upper=True, pattern='^[^A-Z]*$')]]


def after_validator_secret(
    choice: Annotated[_AfterValidatorSecret, Tag('afterv')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


def inside_secret_validator(
    choice: Annotated[_InsideSecretValidator, Tag('insidev')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


def field_validator_secret(
    choice: Annotated[_FieldValidatorSecret, Tag('fieldv')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


def model_validator_secret(
    choice: Annotated[_ModelValidatorSecret, Tag('modelv')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


def post_init_secret(
    choice: Annotated[_PostInitSecret, Tag('postinitv')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


def upper_pattern_secret(
    choice: Annotated[_UpperPatternSecret, Tag('upperv')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


def plain_after_validator_secret(choice: _AfterValidatorSecret) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize(
    'function,kind',
    [
        pytest.param(after_validator_secret, 'afterv', id='after-validator'),
        pytest.param(inside_secret_validator, 'insidev', id='inside-secret'),
        pytest.param(field_validator_secret, 'fieldv', id='field-validator'),
        pytest.param(model_validator_secret, 'modelv', id='model-validator'),
        pytest.param(post_init_secret, 'postinitv', id='model-post-init'),
        pytest.param(upper_pattern_secret, 'upperv', id='upper-with-pattern'),
    ],
)
@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_masks_a_labelled_secret_where_validating_runs_user_code(
    function: Callable[..., str], kind: str, round_trip: bool
):
    """Such a labelled secret stays masked, with the warning: the argument can't be sent back as the tool would read it.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([function])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))[function.__name__]
    validated = tool.args_validator.validate_python({'choice': {'kind': kind, 'key': 'dummy'}})

    with pytest.warns(UserWarning, match=r'`choice`'):
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)

    assert dumped['choice'] is validated['choice']
    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    assert shipped['choice']['key'] == '**********'


async def test_the_same_validator_on_a_plain_secret_is_unchanged():
    """A plain secret beside such a validator keeps `main`'s behaviour unchanged.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([plain_after_validator_secret])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['plain_after_validator_secret']
    validated = tool.args_validator.validate_python({'choice': {'kind': 'afterv', 'key': 'dummy'}})
    dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=True)
    assert dumped['choice']['key'] == 'pre-dummy'

    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    params = ToolsetCallToolParams('plain_after_validator_secret', tool_args=shipped, ctx=ctx, tool=tool)
    with pytest.raises(ValidationError):
        await revalidate_function_call(toolset, params, engine_spec=SPEC)


class _ForbidComputedChoice(BaseModel):
    model_config = ConfigDict(extra='forbid')
    kind: Literal['forbidm'] = 'forbidm'
    key: SecretStr

    @computed_field
    @property
    def size(self) -> int:
        return 1


def forbid_computed_choice(
    choice: Annotated[_ForbidComputedChoice, Tag('forbidm')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_keeps_a_forbid_choice_with_a_computed_field_masked(round_trip: bool):
    """A choice forbidding extras with a computed field keeps the whole argument masked, with the warning.

    The argument can't be sent back as the tool would read it, so it goes out exactly as `main` sends it.
    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([forbid_computed_choice])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['forbid_computed_choice']
    validated = tool.args_validator.validate_python({'choice': {'kind': 'forbidm', 'key': 'dummy'}})

    with pytest.warns(UserWarning, match=r'`choice`'):
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)

    assert dumped['choice'] is validated['choice']
    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    assert shipped == {'choice': {'kind': 'forbidm', 'key': '**********', 'size': 1}}


class _UnserializableSecretValue:
    pass


class _ObjectSecretChoice(BaseModel):
    kind: Literal['objm'] = 'objm'
    key: Secret[Any]


def object_secret_choice(
    choice: Annotated[_ObjectSecretChoice, Tag('objm')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


async def test_dump_json_function_args_keeps_a_labelled_secret_the_dump_cannot_write_masked():
    """A secret whose value the JSON dump cannot write stays masked, with the warning, and the dump does not fail.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([object_secret_choice])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['object_secret_choice']
    validated = tool.args_validator.validate_python({'choice': {'kind': 'objm', 'key': _UnserializableSecretValue()}})

    with pytest.warns(UserWarning, match=re.escape('`choice.key`')):
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=True)

    assert dumped['choice']['key'] == '**********'


class _AliasSwapChoice(BaseModel):
    first: Annotated[SecretStr, Field(alias='second')]
    second: Annotated[SecretStr, Field(alias='first')]


def alias_swap_choice(
    choice: Annotated[_AliasSwapChoice, Tag('aliasm')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize(
    ('by_alias', 'round_trip', 'reveals'),
    [(True, True, True), (None, False, False)],
)
async def test_dump_json_function_args_reveals_swapped_alias_fields_only_by_alias(
    by_alias: bool | None, round_trip: bool, reveals: bool
):
    """Two fields whose aliases are each other's names reveal by alias, and stay masked by name.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([alias_swap_choice])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['alias_swap_choice']
    validated = tool.args_validator.validate_python({'choice': {'second': 'dummy-1', 'first': 'dummy-2'}})

    if reveals:
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            dumped = dump_json_function_args(toolset, tool, validated, by_alias=by_alias, round_trip=round_trip)
        assert dumped == {'choice': {'second': 'dummy-1', 'first': 'dummy-2'}}
    else:
        with pytest.warns(UserWarning, match=r'`choice`'):
            dumped = dump_json_function_args(toolset, tool, validated, by_alias=by_alias, round_trip=round_trip)
        shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
        assert shipped == {'choice': {'first': '**********', 'second': '**********'}}


class _ExcludedAliasSecret(BaseModel):
    kind: Literal['exclalias'] = 'exclalias'
    token: SecretStr = Field(SecretStr('server-secret'), exclude=True, serialization_alias='note')
    note: str


class _ExcludedIfSecret(BaseModel):
    kind: Literal['exclif'] = 'exclif'
    token: SecretStr = Field(SecretStr('server-secret'), exclude_if=lambda value: True, serialization_alias='note')
    note: str


@pydantic_dataclass
class _ExcludedDataclassSecret:
    note: str
    token: SecretStr = Field(SecretStr('server-secret'), exclude=True, serialization_alias='note')
    kind: Literal['dcx'] = 'dcx'


class _ExcludedExtraSecret(BaseModel):
    model_config = ConfigDict(extra='allow')
    kind: Literal['extrax'] = 'extrax'
    token: SecretStr = Field(SecretStr('server-secret'), exclude=True, serialization_alias='x')


class _DuplicateKeySecret(BaseModel):
    kind: Literal['dupk'] = 'dupk'
    token: SecretStr = Field(SecretStr('server-secret'), serialization_alias='note')
    note: str


class _BesideExcludedPlain(BaseModel):
    kind: Literal['besidex'] = 'besidex'
    token: SecretStr
    drop: str = Field(default='x', exclude=True, serialization_alias='token')


def excluded_alias_secret(
    choice: Annotated[_ExcludedAliasSecret, Tag('exclalias')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


def excluded_if_secret(
    choice: Annotated[_ExcludedIfSecret, Tag('exclif')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


def excluded_dataclass_secret(
    choice: Annotated[_ExcludedDataclassSecret, Tag('dcx')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


def excluded_extra_secret(
    choice: Annotated[_ExcludedExtraSecret, Tag('extrax')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


def duplicate_key_secret(
    choice: Annotated[_DuplicateKeySecret, Tag('dupk')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


def beside_excluded_plain(
    choice: Annotated[_BesideExcludedPlain, Tag('besidex')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize(
    'function,raw,expected,whole_argument',
    [
        pytest.param(
            excluded_alias_secret,
            {'choice': {'kind': 'exclalias', 'note': '**********'}},
            {'kind': 'exclalias', 'note': '**********'},
            False,
            id='exclude-true-alias',
        ),
        pytest.param(
            excluded_if_secret,
            {'choice': {'kind': 'exclif', 'note': '**********'}},
            {'kind': 'exclif', 'note': '**********'},
            False,
            id='exclude-if-alias',
        ),
        pytest.param(
            excluded_dataclass_secret,
            {'choice': {'kind': 'dcx', 'note': '**********'}},
            {'kind': 'dcx', 'note': '**********'},
            False,
            id='dataclass-exclude-alias',
        ),
        pytest.param(
            excluded_extra_secret,
            {'choice': {'kind': 'extrax', 'x': '**********'}},
            {'kind': 'extrax', 'x': '**********'},
            False,
            id='excluded-alias-extra-key',
        ),
        pytest.param(
            duplicate_key_secret,
            {'choice': {'kind': 'dupk', 'note': '**********'}},
            {'kind': 'dupk', 'token': '**********', 'note': '**********'},
            True,
            id='two-fields-one-key',
        ),
    ],
)
@pytest.mark.parametrize(('by_alias', 'round_trip'), [(True, True), (None, False)])
async def test_dump_json_function_args_keeps_a_secret_masked_at_a_key_it_did_not_write(
    function: Callable[..., str],
    raw: dict[str, Any],
    expected: dict[str, Any],
    whole_argument: bool,
    by_alias: bool | None,
    round_trip: bool,
):
    """A secret whose field wrote no key of its own stays masked: the argument can't be sent back as the tool would read it.

    The whole argument goes out as `main` dumps it, in both dump modes. Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([function])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))[function.__name__]
    validated = tool.args_validator.validate_python(raw)

    with pytest.warns(UserWarning, match=r'`choice`'):
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=by_alias, round_trip=round_trip)

    if whole_argument:
        assert dumped['choice'] is validated['choice']
    sent = JSON_CODEC.dump(dict[str, Any], dumped)
    assert b'server-secret' not in sent
    shipped = JSON_CODEC.load(dict[str, Any], sent)
    assert shipped == {'choice': expected}


@pytest.mark.parametrize(('by_alias', 'round_trip'), [(True, True), (None, False)])
async def test_dump_json_function_args_reveals_a_secret_beside_an_excluded_plain_field(
    by_alias: bool | None, round_trip: bool
):
    """An excluded plain field sharing the secret's alias does not stop the secret's own key revealing.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([beside_excluded_plain])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['beside_excluded_plain']
    validated = tool.args_validator.validate_python({'choice': {'kind': 'besidex', 'token': 'dummy'}})

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=by_alias, round_trip=round_trip)

    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    assert shipped == {'choice': {'kind': 'besidex', 'token': 'dummy'}}


class _CrossedSecretFields(BaseModel):
    kind: Literal['crossx'] = 'crossx'
    first: SecretStr = Field(serialization_alias='second')
    second: SecretStr = Field(serialization_alias='first')


def crossed_secret_fields(
    choice: Annotated[_CrossedSecretFields, Tag('crossx')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize(
    ('by_alias', 'round_trip', 'reveals'),
    [(True, True, False), (None, False, True)],
)
async def test_dump_json_function_args_reveals_crossed_secret_fields_only_where_validation_reads_them_back(
    by_alias: bool | None, round_trip: bool, reveals: bool
):
    """Crossed serialization aliases reveal by name only, where validation reads each key back into its field.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([crossed_secret_fields])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['crossed_secret_fields']
    validated = tool.args_validator.validate_python(
        {'choice': {'kind': 'crossx', 'first': 'dummy-1', 'second': 'dummy-2'}}
    )

    if reveals:
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            dumped = dump_json_function_args(toolset, tool, validated, by_alias=by_alias, round_trip=round_trip)
        expected = {'kind': 'crossx', 'first': 'dummy-1', 'second': 'dummy-2'}
    else:
        with pytest.warns(UserWarning, match=r'`choice`'):
            dumped = dump_json_function_args(toolset, tool, validated, by_alias=by_alias, round_trip=round_trip)
        expected = {'kind': 'crossx', 'first': '**********', 'second': '**********'}
    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    assert shipped == {'choice': expected}


class _OtherFieldReadsKeyChoice(BaseModel):
    kind: Literal['otherread'] = 'otherread'
    token: SecretStr = Field(SecretStr('server-secret'))
    note: str = Field(default='x', validation_alias=AliasChoices('public_note', 'token'))


def other_field_reads_key(
    choice: Annotated[_OtherFieldReadsKeyChoice, Tag('otherread')] | Annotated[LabelledSecretB, Tag('b')],
) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize(('by_alias', 'round_trip'), [(True, True), (None, False)])
async def test_dump_json_function_args_keeps_a_secret_masked_where_another_field_reads_its_key(
    by_alias: bool | None, round_trip: bool
):
    """A secret whose key another field reads back through a validation alias stays masked, with the warning.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([other_field_reads_key])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['other_field_reads_key']
    validated = tool.args_validator.validate_python({'choice': {'kind': 'otherread', 'public_note': 'hello'}})

    with pytest.warns(UserWarning, match=r'`choice`'):
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=by_alias, round_trip=round_trip)

    sent = JSON_CODEC.dump(dict[str, Any], dumped)
    assert b'server-secret' not in sent
    shipped = JSON_CODEC.load(dict[str, Any], sent)
    assert shipped == {'choice': {'kind': 'otherread', 'token': '**********', 'note': 'hello'}}


@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_is_unchanged_where_a_secret_sits_outside_the_labelled_union_too(
    round_trip: bool,
):
    """A parameter taking a secret outside a labelled union is no labelled parameter at all, and dumps as before.

    Its dump equals main's: token and choice secret both revealed, no warning, and the schema records no
    labelled parameter for it. Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([secret_outside_labelled_too])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['secret_outside_labelled_too']
    function_schema = toolset.tools['secret_outside_labelled_too'].function_schema
    assert function_schema.labelled_secret_parameters == frozenset()
    assert function_schema.takes_labelled_secrets is False
    validated = tool.args_validator.validate_python(
        {'outer': {'token': 'dummy-token', 'choice': {'kind': 'a', 'key': 'dummy-key'}}}
    )

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)

    assert dumped == {'outer': {'token': 'dummy-token', 'choice': {'kind': 'a', 'key': 'dummy-key'}}}


class Credential(BaseModel):
    ref: str

    @computed_field
    @property
    def token(self) -> SecretStr:
        return SecretStr(f'vault:{self.ref}')


class SignIn(BaseModel):
    credential: Credential
    password: SecretStr


def sign_in(credential: Credential, attempt: SignIn) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_keeps_a_computed_secret_masked(round_trip: bool):
    """A secret that a computed field returns is dumped as Pydantic dumps it, at the top level of a model and nested.

    It isn't a tool argument: the durable unit computes it again, so sending it would only store it in the engine's
    history, and no warning is needed. The secret beside it is still sent. Not a VCR test: no model request is
    involved.
    """
    toolset = FunctionToolset[None]([sign_in])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['sign_in']
    validated = tool.args_validator.validate_python(
        {'credential': {'ref': 'a'}, 'attempt': {'credential': {'ref': 'b'}, 'password': 'hunter2'}}
    )

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)

    if round_trip:
        # `round_trip=True` leaves the computed fields out.
        assert dumped == snapshot(
            {'credential': {'ref': 'a'}, 'attempt': {'credential': {'ref': 'b'}, 'password': 'hunter2'}}
        )
    else:
        assert dumped == snapshot(
            {
                'credential': {'ref': 'a', 'token': '**********'},
                'attempt': {'credential': {'ref': 'b', 'token': '**********'}, 'password': 'hunter2'},
            }
        )

    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    params = ToolsetCallToolParams('sign_in', tool_args=shipped, ctx=ctx, tool=tool)
    revalidated = (await revalidate_function_call(toolset, params, engine_spec=SPEC)).tool_args
    assert revalidated['credential'].token.get_secret_value() == 'vault:a'
    assert revalidated['attempt'].credential.token.get_secret_value() == 'vault:b'
    assert revalidated['attempt'].password.get_secret_value() == 'hunter2'


class Sealed(BaseModel):
    token: SecretStr


class Mixed(BaseModel):
    token: SecretStr
    sealed: Json[Sealed]


class Renamed(BaseModel):
    token: SecretStr
    note: str

    @model_serializer(mode='wrap', when_used='json')
    def rename(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        dumped = handler(self)
        return {'note': dumped['note'], 'access_token': dumped['token']}


class Pinned(BaseModel):
    pin: Json[SecretStr]


def unseal(mixed: Mixed, label: str) -> str:
    return 'ok'  # pragma: no cover


def unlock(key: Json[SecretStr], pinned: Pinned) -> str:
    return 'ok'  # pragma: no cover


def rotate(keys: frozenset[SecretStr], label: str) -> str:
    return 'ok'  # pragma: no cover


class Record(BaseModel):
    account: int
    token: SecretStr


class Batch(BaseModel):
    token: SecretStr
    records: list[Record]
    pair: tuple[Record, Record]

    @field_serializer('records', 'pair', mode='wrap', when_used='json')
    def newest_first(self, records: Any, handler: SerializerFunctionWrapHandler) -> list[Any]:
        return list(reversed(handler(records)))


def settle(batch: Batch) -> str:
    return 'ok'  # pragma: no cover


def save(renamed: Renamed, label: str) -> str:
    return 'ok'  # pragma: no cover


@dataclass
class MaskedCase:
    function: Callable[..., str]
    model_args: dict[str, Any]
    dumped: dict[str, Any]
    warning: str


MASKED_CASES = [
    pytest.param(
        MaskedCase(
            unseal,
            {'mixed': {'token': 'hunter2', 'sealed': '{"token": "s3aled"}'}, 'label': 'x'},
            snapshot({'mixed': {'token': 'hunter2', 'sealed': '{"token":"**********"}'}, 'label': 'x'}),
            snapshot(
                "Tool 'unseal' will receive `'**********'` in place of the secret at `mixed.sealed` in its arguments, "
                "as its value can't be sent to the durable unit. "
                'See https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/#secrets-in-tool-arguments'
            ),
        ),
        id='json-value',
    ),
    pytest.param(
        MaskedCase(
            unlock,
            {'key': '"hunter2"', 'pinned': {'pin': '"1234"'}},
            snapshot({'key': '"**********"', 'pinned': {'pin': '"**********"'}}),
            snapshot(
                "Tool 'unlock' will receive `'**********'` in place of the secret at `key`, `pinned.pin` in its "
                "arguments, as its value can't be sent to the durable unit. "
                'See https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/#secrets-in-tool-arguments'
            ),
        ),
        id='json-secret',
    ),
    pytest.param(
        MaskedCase(
            rotate,
            {'keys': ['hunter2', 's3cret'], 'label': 'x'},
            snapshot({'keys': ['**********', '**********'], 'label': 'x'}),
            snapshot(
                "Tool 'rotate' will receive `'**********'` in place of the secret at `keys` in its arguments, "
                "as its value can't be sent to the durable unit. "
                'See https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/#secrets-in-tool-arguments'
            ),
        ),
        id='set',
    ),
    pytest.param(
        MaskedCase(
            settle,
            {
                'batch': {
                    'token': 'hunter2',
                    'records': [{'account': 1, 'token': 'one'}, {'account': 2, 'token': 'two'}],
                    'pair': [{'account': 3, 'token': 'three'}, {'account': 4, 'token': 'four'}],
                }
            },
            snapshot(
                {
                    'batch': {
                        'token': 'hunter2',
                        'records': [{'account': 2, 'token': '**********'}, {'account': 1, 'token': '**********'}],
                        'pair': [{'account': 4, 'token': '**********'}, {'account': 3, 'token': '**********'}],
                    }
                }
            ),
            snapshot(
                "Tool 'settle' will receive `'**********'` in place of the secret at `batch.records`, `batch.pair` "
                "in its arguments, as its value can't be sent to the durable unit. "
                'See https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/#secrets-in-tool-arguments'
            ),
        ),
        id='reordered-sequences',
    ),
    pytest.param(
        MaskedCase(
            save,
            {'renamed': {'token': 'hunter2', 'note': 'memo'}, 'label': 'x'},
            snapshot({'renamed': {'note': 'memo', 'access_token': '**********'}, 'label': 'x'}),
            snapshot(
                "Tool 'save' will receive `'**********'` in place of the secret at `renamed` in its arguments, "
                "as its value can't be sent to the durable unit. "
                'See https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/#secrets-in-tool-arguments'
            ),
        ),
        id='renamed-keys',
    ),
]


@pytest.mark.parametrize('case', MASKED_CASES)
async def test_dump_json_function_args_warns_once_about_a_secret_it_cant_send(case: MaskedCase):
    """A secret whose place in the JSON-mode dump can't be found is sent masked, and a warning says so, once per tool.

    A secret inside a `Json` value, or that is one, is part of a JSON string by then; the secret next to it is still
    sent. A set has no order to pair by. A serializer of the argument's own may reorder a sequence in JSON mode only:
    by position, account 2 would get account 1's secret, while the secret beside the sequence is still sent. A
    serializer that gives the JSON-mode dump other keys than the Python-mode one leaves nothing to pair: by position,
    `note` would get the secret. Another tool of the same name warns as well, as its argument may differ. Not a VCR
    test: no model request is involved.
    """
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    for _ in range(2):
        toolset = FunctionToolset[None]([case.function])
        tool = (await toolset.get_tools(ctx))[case.function.__name__]
        validated = tool.args_validator.validate_python(case.model_args)

        with pytest.warns(UserWarning) as record:
            assert dump_json_function_args(toolset, tool, validated, by_alias=True) == case.dumped
        assert [str(warning.message) for warning in record] == [case.warning]

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert dump_json_function_args(toolset, tool, validated, by_alias=True) == case.dumped


class Referenced(BaseModel):
    token: SecretStr

    @field_serializer('token', when_used='json')
    def reference(self, token: SecretStr) -> str:
        return 'vault:provider-token'


async def test_dump_json_function_args_keeps_a_secret_a_serializer_writes_its_own_way():
    """A secret that a serializer writes other than as Pydantic's mask, like as a reference to it, keeps that form.

    Only Pydantic's own masking is undone, so the value the tool gets is the one its serializer wrote, as before, and
    no warning is needed. Not a VCR test: no model request is involved.
    """

    def fetch(referenced: Referenced, label: str) -> str:
        return 'ok'  # pragma: no cover

    toolset = FunctionToolset[None]([fetch])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['fetch']
    validated = tool.args_validator.validate_python({'referenced': {'token': 'hunter2'}, 'label': 'x'})

    for round_trip in [False, True]:
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)
        assert dumped == snapshot({'referenced': {'token': 'vault:provider-token'}, 'label': 'x'})


class Accounts(BaseModel):
    keys: dict[int, SecretStr]
    names: dict[str, SecretStr]

    @field_serializer('keys', 'names', when_used='json')
    def newest_first(self, keys: dict[Any, SecretStr]) -> dict[Any, SecretStr]:
        return dict(reversed(keys.items()))


async def test_dump_json_function_args_pairs_a_reordered_dict_by_key():
    """A dict that a serializer reorders in JSON mode gets each secret under its own key.

    By position, account 2 would get account 1's key. Not a VCR test: no model request is involved.
    """

    def charge(accounts: Accounts) -> str:
        return 'ok'  # pragma: no cover

    toolset = FunctionToolset[None]([charge])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['charge']
    validated = tool.args_validator.validate_python(
        {'accounts': {'keys': {1: 'key1', 2: 'key2'}, 'names': {'a': 'key-a', 'b': 'key-b'}}}
    )

    dumped = dump_json_function_args(toolset, tool, validated, by_alias=True)

    assert dumped == snapshot({'accounts': {'keys': {'2': 'key2', '1': 'key1'}, 'names': {'b': 'key-b', 'a': 'key-a'}}})


async def test_dump_json_function_args_leaves_arguments_without_secrets_as_they_are():
    """A tool whose parameters take no secret or `Json` value gets back the arguments it was given, unchanged.

    So what an engine journals for every other tool stays byte-identical. Not a VCR test: no model request is involved.
    """

    def book(guests: list[dict[str, int]], venue: Venue, job: Job, label: str) -> str:
        return 'ok'  # pragma: no cover

    toolset = FunctionToolset[None]([book])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['book']
    validated = tool.args_validator.validate_python(
        {'guests': [{'adults': 2}], 'venue': {'roomName': 'A1'}, 'job': {'dry_run': True}, 'label': 'work'}
    )
    wire = JSON_CODEC.dump(dict[str, Any], validated)

    for round_trip in [False, True]:
        dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)
        assert dumped is validated
        assert JSON_CODEC.dump(dict[str, Any], dumped) == wire


class StrictOrder(BaseModel):
    model_config = ConfigDict(extra='forbid')

    qty: int

    @computed_field(alias='twice')
    @property
    def doubled(self) -> int:
        return self.qty * 2  # pragma: no cover


class StrictTransfer(BaseModel):
    model_config = ConfigDict(extra='forbid')

    destination: int = Field(0, validation_alias='recipient')


class Route(BaseModel):
    @computed_field
    @property
    def destination(self) -> str:
        return 'home'  # pragma: no cover


async def test_without_rejected_computed_fields_keeps_a_field_named_like_a_computed_field():
    """An extra input named like a computed field elsewhere, but also like an ordinary field, stays rejected.

    Dumped by name, `StrictTransfer.destination` is an extra input to the model that takes it as `recipient`, so
    leaving it out as `Route`'s computed field would run the tool with the default instead of the value it was
    called with. Not a VCR test: no model request is involved.
    """

    def transfer(transfer: StrictTransfer, route: Route) -> str:
        return 'ok'  # pragma: no cover

    toolset = FunctionToolset[None]([transfer])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['transfer']

    dumped = {'transfer': {'destination': 22}, 'route': {'destination': 'home'}}
    with pytest.raises(ValidationError) as exc_info:
        revalidate_function_args(toolset, tool, dumped)
    assert without_rejected_computed_fields(toolset, tool, dumped, exc_info.value) is None


async def test_without_rejected_computed_fields_leaves_out_only_those():
    """Arguments dumped with their computed fields lose the ones `extra='forbid'` rejected, by name or alias.

    Anything else the revalidation rejected, or a location that isn't a path into the arguments, leaves them as they
    are, and so does a tool whose arguments `revalidate_function_args` doesn't validate with the function's schema.
    Not a VCR test: no model request is involved.
    """

    def ship(orders: list[StrictOrder], label: str) -> str:
        return 'ok'  # pragma: no cover

    toolset = FunctionToolset[None]([ship])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['ship']

    def rejection(tool_args: dict[str, Any]) -> ValidationError:
        with pytest.raises(ValidationError) as exc_info:
            revalidate_function_args(toolset, tool, tool_args)
        return exc_info.value

    dumped = {'orders': [{'qty': 1, 'doubled': 2}, {'qty': 3, 'twice': 6}], 'label': 'x'}
    stripped = without_rejected_computed_fields(toolset, tool, dumped, rejection(dumped))
    assert stripped == {'orders': [{'qty': 1}, {'qty': 3}], 'label': 'x'}
    assert dumped == {'orders': [{'qty': 1, 'doubled': 2}, {'qty': 3, 'twice': 6}], 'label': 'x'}
    assert stripped is not None
    assert revalidate_function_args(toolset, tool, stripped) == {
        'orders': [StrictOrder(qty=1), StrictOrder(qty=3)],
        'label': 'x',
    }

    invalid = {'orders': [{'qty': 'many', 'doubled': 2}], 'label': 'x'}
    assert without_rejected_computed_fields(toolset, tool, invalid, rejection(invalid)) is None

    # An extra input that isn't a computed field is the caller's, so it stays rejected.
    unknown = {'orders': [{'qty': 1, 'bogus': 2}], 'label': 'x'}
    assert without_rejected_computed_fields(toolset, tool, unknown, rejection(unknown)) is None

    for loc in [('orders', 'StrictOrder', 'doubled'), ('orders', 0, 'doubled')]:
        error = ValidationError.from_exception_data('ship', [{'type': 'extra_forbidden', 'loc': loc, 'input': 2}])
        assert without_rejected_computed_fields(toolset, tool, {'orders': [{'qty': 1}], 'label': 'x'}, error) is None

    unvalidated = replace(tool, args_validator=SchemaValidator(core_schema.dict_schema()))
    assert without_rejected_computed_fields(toolset, unvalidated, dumped, rejection(dumped)) is None


async def test_dump_json_function_args_round_trips_computed_fields_keeping_set_file_fields():
    """With `round_trip`, an argument whose parameter has computed fields is dumped without them, `**kwargs` too.

    A `FileUrl`, `BinaryContent` or `UploadedFile` keeps the `media_type` and `identifier` its caller set, and only
    those: one left unset is inferred again after the boundary, as it was before it. Without `round_trip`, as on
    Hatchet, the arguments are returned as they are, and a `round_trip` dump outside `dump_json_function_args`, like
    one of a message history, still leaves the file fields out. Not a VCR test: no model request is involved.
    """

    def show(
        image: ImageUrl, inferred: ImageUrl, note: BinaryContent, upload: UploadedFile, label: str, **extra: ImageUrl
    ) -> str:
        return 'ok'  # pragma: no cover

    toolset = FunctionToolset[None]([show])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['show']
    validated = tool.args_validator.validate_python(
        {
            'image': {'url': 'https://example.com/a', 'media_type': 'image/png', 'identifier': 'img-1'},
            'inferred': {'url': 'https://example.com/b.gif'},
            'note': {'data': 'aGk=', 'media_type': 'text/plain', 'identifier': 'note-1'},
            'upload': {
                'file_id': 'file-abc',
                'provider_name': 'openai',
                'media_type': 'image/png',
                'identifier': 'upload-1',
            },
            'label': 'files',
            'logo': {'url': 'https://example.com/logo', 'media_type': 'image/png'},
        }
    )

    assert dump_json_function_args(toolset, tool, validated, by_alias=True) is validated
    assert dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=True) == snapshot(
        {
            'image': {
                'url': 'https://example.com/a',
                'force_download': False,
                'vendor_metadata': None,
                'kind': 'image-url',
                'media_type': 'image/png',
                'identifier': 'img-1',
            },
            'inferred': {
                'url': 'https://example.com/b.gif',
                'force_download': False,
                'vendor_metadata': None,
                'kind': 'image-url',
            },
            'note': {
                'data': 'aGk=',
                'media_type': 'text/plain',
                'vendor_metadata': None,
                'kind': 'binary',
                'identifier': 'note-1',
            },
            'upload': {
                'file_id': 'file-abc',
                'provider_name': 'openai',
                'vendor_metadata': None,
                'kind': 'uploaded-file',
                'media_type': 'image/png',
                'identifier': 'upload-1',
            },
            'label': 'files',
            'logo': {
                'url': 'https://example.com/logo',
                'force_download': False,
                'vendor_metadata': None,
                'kind': 'image-url',
                'media_type': 'image/png',
            },
        }
    )
    assert TypeAdapter(ImageUrl).dump_python(validated['image'], mode='json', round_trip=True) == snapshot(
        {'url': 'https://example.com/a', 'force_download': False, 'vendor_metadata': None, 'kind': 'image-url'}
    )


async def test_validation_context_rebuilt_on_a_shallow_copy_leaves_the_original_rebuildable():
    payloads: list[dict[str, Any]] = []
    agent = Agent(TestModel(), name='example', deps_type=str, validation_context=lambda ctx: {'tenant': ctx.deps})

    @agent.tool
    def capture(ctx: RunContext[str]) -> str:
        payloads.append(_round_trip(ctx))
        return 'ok'

    await agent.run('hello', deps='acme')
    original = DurableRunContext.restore(payloads[0], deps='acme', agent=agent, engine_spec=SPEC)
    shallow = copy.copy(original)

    assert shallow.validation_context == {'tenant': 'acme'}
    assert original.validation_context == {'tenant': 'acme'}


# A third-party engine whose function tool arguments cross its boundary as JSON, built on the public surface
# alone. Its `ParameterTransports` overrides `prepare_function_call` to return `revalidate_function_call`'s result,
# as the backend guide says, and its function call transport dumps the arguments with `pydantic_core.to_json`. The
# shared dispatch dumps a function tool's `Json` and secret arguments for it first, so they reach its transport as
# values its revalidation accepts. Not VCR tests: no provider request is involved.

THIRD_PARTY_SPEC = DurabilityEngineSpec(
    engine_name='Third-party JSON engine',
    durable_unit_noun='unit',
    durable_container_noun='journal',
    codec=JSON_CODEC,
)


class _JsonFunctionCallTransport(ParameterTransport[ToolsetCallToolParams, tuple[bytes, ToolsetCallToolParams]]):
    """Dumps the arguments to JSON as the engine's wire, and records each wire it sends.

    The run context and tool ride along by reference: the claim is only about the arguments.
    """

    def __init__(self, wires: list[dict[str, Any]]) -> None:
        self._wires = wires

    def dump(self, params: ToolsetCallToolParams) -> tuple[bytes, ToolsetCallToolParams]:
        wire = to_json(params.tool_args)
        self._wires.append(json.loads(wire))
        return wire, params

    def load(self, payload: tuple[bytes, ToolsetCallToolParams], *, runtime: object) -> ToolsetCallToolParams:
        wire, params = payload
        return ToolsetCallToolParams(params.name, tool_args=json.loads(wire), ctx=params.ctx, tool=params.tool)


class _JsonParameterTransports(ParameterTransports):
    def __init__(self) -> None:
        self.wires: list[dict[str, Any]] = []

    def function_call(self, toolset: FunctionToolset[Any]) -> _JsonFunctionCallTransport:
        return _JsonFunctionCallTransport(self.wires)

    async def prepare_function_call(
        self, toolset: FunctionToolset[Any], params: ToolsetCallToolParams
    ) -> ToolsetCallToolParams:
        return await revalidate_function_call(toolset, params, engine_spec=THIRD_PARTY_SPEC)


class _Bound:
    def __init__(self, operation: DurableOperation[Any, Any, Any]) -> None:
        self.operation = operation

    async def __call__(self, params: Any, *, config: object | None = None) -> Any:
        transport = self.operation.parameter_transport
        loaded = transport.load(transport.dump(params), runtime=None)
        with durable_unit_scope():
            return await self.operation.handler(loaded)


class _JsonBackend(RegisteredOperationBackend[None]):
    def __init__(self) -> None:
        super().__init__(
            namer=JournalOperationNamer('third-party'),
            config=RoleBasedOperationConfig(model=None, event=None, capability=None, tool=None),
            parameter_transports=_JsonParameterTransports(),
        )

    def register(
        self, operation: DurableOperation[Any, Any, Any], *, name: str, config: None
    ) -> tuple[BoundDurableOperation[Any, Any, Any], Sequence[Callable[..., object]]]:
        return _Bound(operation), ()


class ThirdPartyJsonDurability(BaseDurabilityCapability[Any]):
    engine_spec = THIRD_PARTY_SPEC

    def __init__(self) -> None:
        super().__init__()
        self.backend = _JsonBackend()

    @property
    def in_durable_context(self) -> bool:
        return True

    def get_durable_operation_backend(self) -> _JsonBackend:
        return self.backend


def _wires(durability: ThirdPartyJsonDurability) -> list[dict[str, Any]]:
    transports = durability.backend.parameter_transports
    assert isinstance(transports, _JsonParameterTransports)
    return transports.wires


def _call_once(name: str, args: dict[str, Any]) -> FunctionModel:
    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if returns:
            return ModelResponse(parts=[TextPart(f'{returns[0].outcome}: {returns[0].content}')])
        return ModelResponse(parts=[ToolCallPart(name, args)])

    return FunctionModel(model)


async def test_json_arguments_reach_a_third_party_transport_as_json_strings() -> None:
    """A validated `Json` value is the parsed list, which `revalidate_function_call` rejects with `json_type`.

    So the dispatch hands the engine's transport the JSON string again, and the tool gets the parsed list.
    """
    durability = ThirdPartyJsonDurability()
    agent = Agent(_call_once('sum_nums', {'nums': '[1, 2]'}), name='third-party-json', capabilities=[durability])
    seen: list[list[int]] = []

    @agent.tool_plain
    def sum_nums(nums: Json[list[int]]) -> int:
        seen.append(nums)
        return sum(nums)

    result = await agent.run('sum')

    assert result.output == 'success: 3'
    assert seen == [[1, 2]]
    assert _wires(durability) == [{'nums': '[1,2]'}]


class Line(BaseModel):
    image: ImageUrl
    nums: Json[list[int]]


async def test_json_arguments_in_a_list_keep_their_computed_fields_for_a_third_party_transport() -> None:
    """Without `round_trip`, the computed fields of each item in a list with a `Json` value are added back.

    So the `ImageUrl` media type the model set reaches the engine's transport and the tool, next to the JSON string.
    """
    durability = ThirdPartyJsonDurability()
    agent = Agent(
        _call_once(
            'tally', {'lines': [{'image': {'url': 'https://example.com/a', 'media_type': 'image/png'}, 'nums': '[7]'}]}
        ),
        name='third-party-json-list',
        capabilities=[durability],
    )
    seen: list[tuple[str, list[int]]] = []

    @agent.tool_plain
    def tally(lines: list[Line]) -> int:
        seen.extend((line.image.media_type, line.nums) for line in lines)
        return len(lines)

    result = await agent.run('tally')

    assert result.output == 'success: 1'
    assert seen == [('image/png', [7])]
    assert _wires(durability) == snapshot(
        [
            {
                'lines': [
                    {
                        'image': {
                            'url': 'https://example.com/a',
                            'force_download': False,
                            'vendor_metadata': None,
                            'kind': 'image-url',
                            'media_type': 'image/png',
                            'identifier': 'c4ed1c',
                        },
                        'nums': '[7]',
                    }
                ]
            }
        ]
    )


@dataclass
class _AddSession(AbstractCapability[Any]):
    """Adds a secret argument the model's response doesn't hold."""

    session: SecretStr = field(default_factory=lambda: SecretStr('s3ss10n'))

    async def before_tool_execute(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        return {**args, 'session': self.session}


def _from_vault(ref: str) -> str:
    # Revalidation in the unit runs the validator again, on the value it built.
    return ref if ref.startswith('vault:') else f'vault:{ref}'


async def test_secret_arguments_reach_a_third_party_transport_as_their_values() -> None:
    """`SecretStr`, `SecretBytes` and `Secret[T]` dump as `'**********'` in JSON mode, which the tool would get.

    So the dispatch hands the engine's transport their values: those the model sent, one a validator built and one
    a hook added, neither of which the model's response holds. The decision on #13942 sends secret tool arguments to
    a JSON engine's worker with their values, only for tools whose schema declares them.
    """
    durability = ThirdPartyJsonDurability()
    agent = Agent(
        _call_once('login', {'token': 'hunter2', 'key': 'k3y', 'pin': 1234, 'derived': 'ref'}),
        name='third-party-secrets',
        capabilities=[durability, _AddSession()],
    )
    seen: list[tuple[str, bytes, int, str, str | None]] = []

    @agent.tool_plain
    def login(
        token: SecretStr,
        key: SecretBytes,
        pin: Secret[int],
        derived: Annotated[SecretStr, BeforeValidator(_from_vault)],
        session: SecretStr | None = None,
    ) -> str:
        seen.append(
            (
                token.get_secret_value(),
                key.get_secret_value(),
                pin.get_secret_value(),
                derived.get_secret_value(),
                session.get_secret_value() if session is not None else None,
            )
        )
        return 'ok'

    result = await agent.run('log in')

    assert result.output == 'success: ok'
    assert seen == [('hunter2', b'k3y', 1234, 'vault:ref', 's3ss10n')]
    assert _wires(durability) == [
        {'token': 'hunter2', 'key': 'k3y', 'pin': 1234, 'derived': 'vault:ref', 'session': 's3ss10n'}
    ]


async def test_a_tools_validation_unit_gets_json_and_secret_arguments_prepared_too() -> None:
    """A tool with an `args_validator` runs it in its own durable unit, which revalidates the arguments as well.

    So the dispatch prepares the arguments for that unit's transport too: both wires carry the JSON string and the
    secret's value, and the validator and the tool both get the parsed list and the secret.
    """
    durability = ThirdPartyJsonDurability()
    agent = Agent(
        _call_once('pay', {'amounts': '[1, 2]', 'token': 'hunter2'}),
        name='third-party-validate',
        capabilities=[durability],
    )
    validated: list[tuple[list[int], str]] = []
    seen: list[tuple[list[int], str]] = []

    def check(ctx: RunContext[Any], amounts: Json[list[int]], token: SecretStr) -> None:
        validated.append((amounts, token.get_secret_value()))

    @agent.tool_plain(args_validator=check)
    def pay(amounts: Json[list[int]], token: SecretStr) -> str:
        seen.append((amounts, token.get_secret_value()))
        return 'paid'

    result = await agent.run('pay')

    assert result.output == 'success: paid'
    assert validated == [([1, 2], 'hunter2')]
    assert seen == [([1, 2], 'hunter2')]
    assert _wires(durability) == [
        {'amounts': '[1,2]', 'token': 'hunter2'},
        {'amounts': '[1,2]', 'token': 'hunter2'},
    ]


class Login(BaseModel):
    token: SecretStr = Field(alias='apiToken')


async def test_a_third_party_transport_gets_a_nested_model_by_alias() -> None:
    """A model nested in a secret argument reaches a third-party engine's transport by alias.

    That's what the tool's schema reads back, so the model needn't validate by name too.
    """
    durability = ThirdPartyJsonDurability()
    agent = Agent(
        _call_once('sign_in', {'login': {'apiToken': 'hunter2'}}), name='third-party-alias', capabilities=[durability]
    )
    seen: list[str] = []

    @agent.tool_plain
    def sign_in(login: Login) -> str:
        seen.append(login.token.get_secret_value())
        return 'ok'

    result = await agent.run('sign in')

    assert result.output == 'success: ok'
    assert seen == ['hunter2']
    assert _wires(durability) == [{'login': {'apiToken': 'hunter2'}}]


async def test_arguments_without_json_or_secrets_reach_a_third_party_transport_as_they_are() -> None:
    """A tool whose schema declares no `Json` value or secret gets its arguments to the transport unchanged."""
    durability = ThirdPartyJsonDurability()
    agent = Agent(_call_once('greet', {'name': 'Ada'}), name='third-party-plain', capabilities=[durability])

    @agent.tool_plain
    def greet(name: str) -> str:
        return f'hi {name}'

    result = await agent.run('greet')

    assert result.output == 'success: hi Ada'
    assert _wires(durability) == [{'name': 'Ada'}]


def test_a_denial_in_a_unit_that_carried_no_tracer_is_not_recorded() -> None:
    """A rebuilt context without a tracer records nothing rather than raising.

    Not a VCR test: no provider request is involved.
    """
    record_denied_tool_call(DurableRunContext(None, run_id='run'), ToolCallPart('t', {}, tool_call_id='call-1'))


class Base64Keys(BaseModel):
    model_config = ConfigDict(ser_json_bytes='base64', val_json_bytes='base64')
    key: SecretBytes
    generic: Secret[bytes]
    plain: bytes
    password: SecretStr


class HexKeys(BaseModel):
    model_config = ConfigDict(ser_json_bytes='hex', val_json_bytes='hex')
    key: SecretBytes
    generic: Secret[bytes]


@dataclass
@with_config(ConfigDict(ser_json_bytes='hex', val_json_bytes='hex'))
class HexVault:
    key: SecretBytes


@with_config(ConfigDict(ser_json_bytes='base64', val_json_bytes='base64'))
class Base64Note(TypedDict):
    key: SecretBytes


class HexRoot(RootModel[SecretBytes]):
    model_config = ConfigDict(ser_json_bytes='hex', val_json_bytes='hex')


@with_config(ConfigDict(val_json_bytes='base64'))
class Base64Label(TypedDict):
    label: SecretBytes


@with_config(ConfigDict(val_json_bytes='base64'))
class Base64Item(TypedDict):
    item: SecretBytes


@with_config(ConfigDict(val_json_bytes='hex'))
class HexItem(TypedDict):
    item: SecretBytes


@with_config(ConfigDict(val_json_bytes='base64'))
class Base64Pair(TypedDict):
    pair: Secret[bytes]


@with_config(ConfigDict(val_json_bytes='hex'))
class HexExtra(TypedDict):
    extra: SecretBytes


class Utf8Keys(BaseModel):
    key: SecretBytes


class PlainNote(TypedDict):
    key: SecretBytes


@dataclass
class PlainVault:
    key: SecretBytes


class Base64Outer(BaseModel):
    """A secret under a model, dataclass or `TypedDict` with no config of its own, which inherit the outer one."""

    model_config = ConfigDict(val_json_bytes='base64')
    own: SecretBytes
    inherited: tuple[PlainNote, PlainVault]


class ReadsUtf8(BaseModel):
    model_config = ConfigDict(ser_json_bytes='base64')
    key: SecretBytes


class ReadsBase64(BaseModel):
    model_config = ConfigDict(val_json_bytes='base64')
    key: SecretBytes


def store(
    b64: Base64Keys,
    hexed: HexKeys,
    vault: HexVault,
    note: Base64Note,
    root: HexRoot,
    maybe: Base64Label | None,
    listed: list[Base64Item],
    mapped: dict[str, HexItem],
    paired: tuple[Base64Pair, int],
    outer: Base64Outer,
    utf8: Utf8Keys,
    top: SecretBytes,
    reads_utf8: ReadsUtf8,
    reads_base64: ReadsBase64,
    **extra: HexExtra,
) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_encodes_secret_bytes_as_their_position_reads_them(round_trip: bool):
    """A revealed `SecretBytes` or `Secret[bytes]` is written with the `val_json_bytes` its position is read with.

    That is the `config` of the nearest model, dataclass or `TypedDict`, which a model doesn't inherit from the one
    around it. The non-UTF-8 values can only cross as base64 or hex. Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([store])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['store']
    keys = {'key': b'\xff\x00', 'generic': Secret(b'\xfe\x01')}
    validated = tool.args_validator.validate_python(
        {
            'b64': {**keys, 'plain': b'\xfd\x02', 'password': 'hunter2'},
            'hexed': keys,
            'vault': {'key': b'\xff\x01'},
            'note': {'key': b'\xff\x02'},
            'root': b'\xff\x03',
            'maybe': {'label': b'\xff\x04'},
            'listed': [{'item': b'\xff\x05'}],
            'mapped': {'a': {'item': b'\xff\x06'}},
            'paired': ({'pair': Secret(b'\xff\x07')}, 1),
            'outer': {'own': b'\xff\x08', 'inherited': ({'key': b'\xff\x09'}, {'key': b'\xff\x0a'})},
            'utf8': {'key': b'text'},
            'top': b'text',
            'reads_utf8': {'key': b'text'},
            'reads_base64': {'key': b'\xff\x0b'},
            'spare': {'extra': b'\xff\x0c'},
        }
    )

    dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)

    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    params = ToolsetCallToolParams('store', tool_args=shipped, ctx=ctx, tool=tool)
    revalidated = (await revalidate_function_call(toolset, params, engine_spec=SPEC)).tool_args
    assert _revealed(revalidated) == _revealed(validated)
    assert dumped == snapshot(
        {
            'b64': {'key': '_wA=', 'generic': '_gE=', 'plain': '_QI=', 'password': 'hunter2'},
            'hexed': {'key': 'ff00', 'generic': 'fe01'},
            'vault': {'key': 'ff01'},
            'note': {'key': '_wI='},
            'root': 'ff03',
            'maybe': {'label': '_wQ='},
            'listed': [{'item': '_wU='}],
            'mapped': {'a': {'item': 'ff06'}},
            'paired': [{'pair': '_wc='}, 1],
            'outer': {'own': '_wg=', 'inherited': [{'key': '_wk='}, {'key': '_wo='}]},
            'utf8': {'key': b'text'},
            'top': b'text',
            'reads_utf8': {'key': b'text'},
            'reads_base64': {'key': '_ws='},
            'spare': {'extra': 'ff0c'},
        }
    )


SECRET_BYTES_SCHEMA = TypeAdapter(SecretBytes).core_schema


def _typed_dict(
    inner: core_schema.CoreSchema,
    ref: str | None = None,
    val_json_bytes: Literal['utf8', 'base64', 'hex'] | None = None,
) -> core_schema.TypedDictSchema:
    config = core_schema.CoreConfig(val_json_bytes=val_json_bytes) if val_json_bytes else None
    return core_schema.typed_dict_schema({'k': core_schema.typed_dict_field(inner)}, ref=ref, config=config)


@pytest.mark.parametrize(
    'schema,root_config,payload,read,mode',
    [
        pytest.param(
            _typed_dict(SECRET_BYTES_SCHEMA, val_json_bytes='base64'),
            None,
            {'k': 'dGV4dA=='},
            {'k': b'text'},
            'base64',
            id='config-of-the-nearest-typed-dict',
        ),
        pytest.param(
            _typed_dict(core_schema.list_schema(SECRET_BYTES_SCHEMA), val_json_bytes='hex'),
            None,
            {'k': ['74657874']},
            {'k': [b'text']},
            'hex',
            id='list-in-a-typed-dict',
        ),
        pytest.param(
            _typed_dict(_typed_dict(SECRET_BYTES_SCHEMA), val_json_bytes='base64'),
            None,
            {'k': {'k': 'dGV4dA=='}},
            {'k': {'k': b'dGV4dA=='}},
            None,
            id='an-inner-schema-without-config-is-not-given-the-outer-one',
        ),
        pytest.param(
            _typed_dict(SECRET_BYTES_SCHEMA),
            core_schema.CoreConfig(val_json_bytes='base64'),
            {'k': 'dGV4dA=='},
            {'k': b'dGV4dA=='},
            None,
            id='a-config-the-schema-is-built-under-is-not-the-typed-dicts',
        ),
        pytest.param(
            core_schema.definitions_schema(
                _typed_dict(core_schema.definition_reference_schema('r'), val_json_bytes='base64'),
                [_typed_dict(SECRET_BYTES_SCHEMA, ref='r')],
            ),
            None,
            {'k': {'k': 'dGV4dA=='}},
            {'k': {'k': b'dGV4dA=='}},
            None,
            id='a-definition-is-not-read-with-the-config-of-where-it-is-used',
        ),
        pytest.param(
            core_schema.definitions_schema(
                _typed_dict(core_schema.definition_reference_schema('r')),
                [_typed_dict(SECRET_BYTES_SCHEMA, ref='r', val_json_bytes='base64')],
            ),
            None,
            {'k': {'k': 'dGV4dA=='}},
            {'k': {'k': b'text'}},
            None,
            id='a-definition-reads-with-its-own-config',
        ),
        pytest.param(
            core_schema.typed_dict_schema(
                {
                    'a': core_schema.typed_dict_field(SECRET_BYTES_SCHEMA),
                    'b': core_schema.typed_dict_field(_typed_dict(SECRET_BYTES_SCHEMA, val_json_bytes='hex')),
                },
                config=core_schema.CoreConfig(val_json_bytes='base64'),
            ),
            None,
            {'a': 'dGV4dA==', 'b': {'k': '74657874'}},
            {'a': b'text', 'b': {'k': b'text'}},
            None,
            id='secrets-read-with-different-modes',
        ),
    ],
)
def test_secret_bytes_mode_follows_how_pydantic_core_reads_a_position(
    schema: core_schema.CoreSchema,
    root_config: core_schema.CoreConfig | None,
    payload: dict[str, Any],
    read: dict[str, Any],
    mode: Literal['base64', 'hex'] | None,
):
    """A mode is found only where pydantic-core reads every secret of a schema with one non-UTF-8 mode.

    Each case is read by a real `SchemaValidator`, so the rule can't drift from pydantic-core: a position is read with
    the `val_json_bytes` of its own schema's config, never an enclosing one's or the root's, and a definition is read
    as built. Not a VCR test: no model request is involved.
    """
    assert _revealed(SchemaValidator(schema, root_config).validate_python(payload)) == read
    assert _secret_bytes_mode(schema) == mode


@with_config(ConfigDict(val_json_bytes='base64'))
class Upload(TypedDict):
    kind: Literal['upload']
    key: SecretBytes


class Stored(TypedDict):
    kind: Literal['stored']
    key: SecretBytes


class KeyPair(NamedTuple):
    key: SecretBytes


@with_config(ConfigDict(val_json_bytes='base64'))
class Base64Pairs(TypedDict):
    first: KeyPair
    second: KeyPair


Nested = TypeAliasType('Nested', 'list[Nested | SecretBytes]')


@with_config(ConfigDict(val_json_bytes='base64'))
class Base64Nest(TypedDict):
    nest: Nested


def keep_secret(key: SecretBytes) -> SecretBytes:
    return key


@with_config(ConfigDict(val_json_bytes='base64'))
class Checked(TypedDict):
    key: Annotated[SecretBytes, AfterValidator(keep_secret)]


class Extras(BaseModel):
    model_config = ConfigDict(val_json_bytes='base64', extra='allow')
    key: SecretBytes


class AfterInit(BaseModel):
    model_config = ConfigDict(val_json_bytes='base64')
    key: SecretBytes

    def model_post_init(self, context: Any) -> None:
        """Runs user code after validation, which may read the secret another way."""


class CustomInit(BaseModel):
    model_config = ConfigDict(val_json_bytes='base64')
    key: SecretBytes

    def __init__(self, **data: Any) -> None:
        """Runs user code in place of validation, which may read the secret another way."""
        super().__init__(**data)


class Anything(BaseModel):
    model_config = ConfigDict(val_json_bytes='base64')
    key: SecretBytes
    other: Any


class MixedModes(BaseModel):
    model_config = ConfigDict(val_json_bytes='base64')
    key: SecretBytes
    inner: HexKeys


class Reordered(BaseModel):
    model_config = ConfigDict(val_json_bytes='base64')
    keys: dict[str, SecretBytes]

    @field_serializer('keys')
    def reverse(self, keys: dict[str, SecretBytes]) -> dict[str, SecretBytes]:
        return dict(reversed(keys.items()))


class StrippedSecret(SecretBytes):
    """A `SecretBytes` whose schema reads the bytes with a validator of its own."""

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
        secret: Any = super().__get_pydantic_core_schema__(source, handler)
        inner = core_schema.no_info_after_validator_function(
            cls, core_schema.no_info_before_validator_function(bytes.strip, core_schema.bytes_schema())
        )
        stripped: Any = {
            **secret,
            'lax_schema': {**secret['lax_schema'], 'json_schema': inner, 'python_schema': inner},
            'strict_schema': {**secret['strict_schema'], 'json_schema': inner, 'python_schema': inner},
        }
        return stripped


def _to_bytes(value: SecretBytes | str) -> bytes:
    return value.get_secret_value() if isinstance(value, SecretBytes) else value.encode()


class TextSecretBytes(SecretBytes):
    """A `SecretBytes` that reads text as UTF-8 with a schema of its own and masks like `SecretBytes`."""

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
        secret: Any = super().__get_pydantic_core_schema__(source, handler)
        return core_schema.no_info_plain_validator_function(
            lambda value: cls(_to_bytes(value)),
            serialization=secret['lax_schema']['serialization'],
            json_schema_input_schema=core_schema.str_schema(),
        )


class Base64Optional(BaseModel):
    model_config = ConfigDict(val_json_bytes='base64')
    key: SecretBytes


class PlainValidated(BaseModel):
    token: Secret[Annotated[bytes, PlainValidator(_to_bytes, json_schema_input_type=str)]]
    keys: Base64Optional | None = None


class TextSubclass(BaseModel):
    token: TextSecretBytes
    keys: Base64Optional | None = None


class TextOrBytesSecret(BaseModel):
    model_config = ConfigDict(val_json_bytes='base64')
    token: Secret[str | bytes]


class OwnSchema(BaseModel):
    model_config = ConfigDict(val_json_bytes='base64')
    key: StrippedSecret


class Base64Pointer(BaseModel):
    model_config = ConfigDict(val_json_bytes='base64')
    key: SecretBytes


def secret_with_a_plain_validator(cfg: PlainValidated) -> str:
    return 'ok'  # pragma: no cover


def secret_subclass_with_a_text_schema(cfg: TextSubclass) -> str:
    return 'ok'  # pragma: no cover


def secret_of_text_or_bytes(mixed: TextOrBytesSecret) -> str:
    return 'ok'  # pragma: no cover


def secret_subclass_with_its_own_schema(own: OwnSchema) -> str:
    return 'ok'  # pragma: no cover


def union_with_an_ordered_dict(item: Upload | OrderedDict[str, SecretBytes]) -> str:
    return 'ok'  # pragma: no cover


def union_with_a_shared_type(item: Upload | Stored, backup: Stored) -> str:
    return 'ok'  # pragma: no cover


def one_object_in_two_modes(pair: tuple[Base64Pointer, Utf8Keys]) -> str:
    return 'ok'  # pragma: no cover


def named_tuple_used_twice(pairs: Base64Pairs) -> str:
    return 'ok'  # pragma: no cover


def recursive_alias(nest: Base64Nest) -> str:
    return 'ok'  # pragma: no cover


def validated_secret(checked: Checked) -> str:
    return 'ok'  # pragma: no cover


def extra_fields(extras: Extras) -> str:
    return 'ok'  # pragma: no cover


def model_post_init_hook(after_init: AfterInit) -> str:
    return 'ok'  # pragma: no cover


def custom_init_hook(custom_init: CustomInit) -> str:
    return 'ok'  # pragma: no cover


def any_field(anything: Anything) -> str:
    return 'ok'  # pragma: no cover


def mixed_modes(mixed: MixedModes) -> str:
    return 'ok'  # pragma: no cover


def reordering_serializer(reordered: Reordered) -> str:
    return 'ok'  # pragma: no cover


def reordering_serializer_in_kwargs(**extra: Reordered) -> str:
    return 'ok'  # pragma: no cover


SHARED_KEY = SecretBytes(b'text')


@pytest.mark.parametrize(
    'function,arguments,sent',
    [
        pytest.param(
            secret_with_a_plain_validator,
            {'cfg': {'token': 'hi'}},
            {'cfg': {'token': b'hi', 'keys': None}},
            id='secret-with-a-plain-validator-beside-a-base64-model',
        ),
        pytest.param(
            secret_subclass_with_a_text_schema,
            {'cfg': {'token': 'hi'}},
            {'cfg': {'token': b'hi', 'keys': None}},
            id='secret-subclass-with-a-text-schema-beside-a-base64-model',
        ),
        pytest.param(
            secret_of_text_or_bytes,
            {'mixed': {'token': Secret(b'text')}},
            {'mixed': {'token': b'text'}},
            id='secret-of-text-or-bytes',
        ),
        pytest.param(
            secret_subclass_with_its_own_schema,
            {'own': {'key': b' text '}},
            {'own': {'key': b'text'}},
            id='secret-subclass-with-its-own-schema',
        ),
        pytest.param(
            union_with_an_ordered_dict,
            {'item': {'key': b'text'}},
            {'item': {'key': b'text'}},
            id='union-with-an-ordered-dict',
        ),
        pytest.param(
            union_with_a_shared_type,
            {'item': {'kind': 'stored', 'key': b'text'}, 'backup': {'kind': 'stored', 'key': b'text'}},
            {'item': {'kind': 'stored', 'key': b'text'}, 'backup': {'kind': 'stored', 'key': b'text'}},
            id='union-with-a-shared-type',
        ),
        pytest.param(
            one_object_in_two_modes,
            {'pair': (Base64Pointer(key=SHARED_KEY), Utf8Keys(key=SHARED_KEY))},
            {'pair': [{'key': b'text'}, {'key': b'text'}]},
            id='one-object-in-two-modes',
        ),
        pytest.param(
            named_tuple_used_twice,
            {'pairs': {'first': (b'text',), 'second': (b'text',)}},
            {'pairs': {'first': [b'text'], 'second': [b'text']}},
            id='named-tuple-used-twice',
        ),
        pytest.param(
            recursive_alias,
            {'nest': {'nest': [b'text', [b'text']]}},
            {'nest': {'nest': [b'text', [b'text']]}},
            id='recursive-alias',
        ),
        pytest.param(
            validated_secret, {'checked': {'key': b'text'}}, {'checked': {'key': b'text'}}, id='validator-function'
        ),
        pytest.param(extra_fields, {'extras': {'key': b'text'}}, {'extras': {'key': b'text'}}, id='extra-fields'),
        pytest.param(
            model_post_init_hook,
            {'after_init': {'key': b'text'}},
            {'after_init': {'key': b'text'}},
            id='model-post-init',
        ),
        pytest.param(
            custom_init_hook,
            {'custom_init': {'key': b'text'}},
            {'custom_init': {'key': b'text'}},
            id='custom-init',
        ),
        pytest.param(
            any_field,
            {'anything': {'key': b'text', 'other': SecretBytes(b'text')}},
            {'anything': {'key': b'text', 'other': b'text'}},
            id='any',
        ),
        pytest.param(
            mixed_modes,
            {'mixed': {'key': b'text', 'inner': {'key': b'text', 'generic': Secret(b'text')}}},
            {'mixed': {'key': b'text', 'inner': {'key': b'text', 'generic': b'text'}}},
            id='mixed-modes',
        ),
        pytest.param(
            reordering_serializer,
            {'reordered': {'keys': {'a': b'a', 'b': b'b'}}},
            {'reordered': {'keys': {'b': b'b', 'a': b'a'}}},
            id='serializer-that-reorders',
        ),
        pytest.param(
            reordering_serializer_in_kwargs,
            {'spare': {'keys': {'a': b'a', 'b': b'b'}}},
            {'spare': {'keys': {'b': b'b', 'a': b'a'}}},
            id='serializer-that-reorders-in-kwargs',
        ),
    ],
)
async def test_dump_json_function_args_sends_secret_bytes_as_they_are_where_the_schema_does_not_decide_a_mode(
    function: Callable[..., str], arguments: dict[str, Any], sent: dict[str, Any]
):
    """A parameter that isn't built only of models, dataclasses, `TypedDict`s, containers and plain values keeps its bytes.

    That's a union, a shared or recursive type, a validator, extra fields, `Any`, code that runs after
    validation, a serializer that moves a secret, and positions that read with different modes. No mode is found for
    it, so the bytes go as they did before: for the first two cases, what `main` sent for the value that a choice other
    than the first validated, and for one object at two places. Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([function])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))[function.__name__]
    function_schema = toolset.tools[function.__name__].function_schema
    assert function_schema.secret_bytes_modes == {}
    assert function_schema.secret_bytes_kwargs_mode is None

    validated = tool.args_validator.validate_python(arguments)

    assert dump_json_function_args(toolset, tool, validated, by_alias=True) == sent


def encode_each(first: Base64Pointer, second: Utf8Keys) -> str:
    return 'ok'  # pragma: no cover


async def test_dump_json_function_args_decides_a_mode_for_each_parameter():
    """One secret object in two parameters is written as each of them reads it.

    Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([encode_each])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['encode_each']
    validated = {'first': Base64Pointer(key=SHARED_KEY), 'second': Utf8Keys(key=SHARED_KEY)}

    dumped = dump_json_function_args(toolset, tool, validated, by_alias=True)

    assert dumped == {'first': {'key': 'dGV4dA=='}, 'second': {'key': b'text'}}


def use_base64(keys: Base64Keys) -> str:
    return 'ok'  # pragma: no cover


def use_hex(keys: HexKeys) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize(
    'function,mode,arguments,sent',
    [
        pytest.param(
            use_base64,
            'base64',
            {'keys': {'key': b'\xff\x00', 'generic': Secret(b'\xfe\x01'), 'plain': b'\xfd\x02', 'password': 'hunter2'}},
            {'keys': {'key': '_wA=', 'generic': '_gE=', 'plain': '_QI=', 'password': 'hunter2'}},
            id='base64',
        ),
        pytest.param(
            use_hex,
            'hex',
            {'keys': {'key': b'\xff\x00', 'generic': Secret(b'\xfe\x01')}},
            {'keys': {'key': 'ff00', 'generic': 'fe01'}},
            id='hex',
        ),
    ],
)
async def test_dump_json_function_args_encodes_the_secret_bytes_of_a_single_model_argument(
    function: Callable[..., str], mode: str, arguments: dict[str, Any], sent: dict[str, Any]
):
    """A tool with one model argument, the shape of the issue's report, finds its mode under the argument's own name.

    A single model-like argument reaches the dump through the validator's `function-wrap` rather than a `TypedDict`
    field. The original bytes come back through `JSON_CODEC` and the worker's revalidation. Not a VCR test: no model
    request is involved.
    """
    toolset = FunctionToolset[None]([function])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))[function.__name__]
    function_schema = toolset.tools[function.__name__].function_schema
    assert function_schema.secret_bytes_modes == {'keys': mode}
    validated = tool.args_validator.validate_python(arguments)

    dumped = dump_json_function_args(toolset, tool, validated, by_alias=True)

    assert dumped == sent
    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    params = ToolsetCallToolParams(function.__name__, tool_args=shipped, ctx=ctx, tool=tool)
    revalidated = (await revalidate_function_call(toolset, params, engine_spec=SPEC)).tool_args
    assert _revealed(revalidated) == _revealed(validated)


class FieldNamedComputedFields(BaseModel):
    computed_fields: dict[str, int]


def test_a_field_named_computed_fields_is_not_read_as_a_schemas_computed_fields():
    """A tool argument model with an ordinary field named `computed_fields` registers, and isn't read as having any.

    Not a VCR test: no model request is involved, only building the tool's schema.
    """

    def tool(named: FieldNamedComputedFields) -> int:
        return len(named.computed_fields)  # pragma: no cover

    assert function_schema(tool, GenerateToolJsonSchema).computed_field_names == frozenset()
