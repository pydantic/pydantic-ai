"""`DurableRunContext` rebuilt from a JSON payload, as an engine with out-of-process units sees it."""

from __future__ import annotations

import asyncio
import contextvars
import copy
import json
import warnings
from collections.abc import AsyncIterable, Callable, Sequence
from dataclasses import InitVar, dataclass, field, replace
from typing import Annotated, Any, Literal, NamedTuple, cast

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
    Json,
    RootModel,
    Secret,
    SecretBytes,
    SecretStr,
    SerializerFunctionWrapHandler,
    Tag,
    TypeAdapter,
    ValidationError,
    computed_field,
    field_serializer,
    model_serializer,
    with_config,
)
from pydantic_core import to_json, to_jsonable_python
from typing_extensions import TypeAliasType, TypedDict

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    _function_schema,
)
from pydantic_ai._enqueue import recording_unit_side_effects
from pydantic_ai._instrumentation import record_denied_tool_call
from pydantic_ai.capabilities import AbstractCapability, Capability, ValidatedToolArgs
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
from pydantic_ai.durable_exec._engine_support import dump_json_function_args
from pydantic_ai.durable_exec._operation import EventStreamHandlerParams
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import AgentStreamEvent, BinaryContent, CustomEvent, ImageUrl, UploadedFile
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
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


class Base64Keys(BaseModel):
    model_config = ConfigDict(ser_json_bytes='base64', val_json_bytes='base64')
    key: SecretBytes
    generic: Secret[bytes]
    plain: bytes


class HexKeys(BaseModel):
    model_config = ConfigDict(ser_json_bytes='hex', val_json_bytes='hex')
    key: SecretBytes
    generic: Secret[bytes]
    plain: bytes


@dataclass
@with_config(ConfigDict(ser_json_bytes='hex', val_json_bytes='hex'))
class HexVault:
    key: SecretBytes


@with_config(ConfigDict(ser_json_bytes='base64', val_json_bytes='base64'))
class Base64Note(TypedDict):
    key: SecretBytes


@with_config(ConfigDict(ser_json_bytes='base64', val_json_bytes='base64'))
class Base64Label(TypedDict):
    label: SecretBytes


class Utf8Keys(BaseModel):
    key: SecretBytes


class Utf8Item(BaseModel):
    key: SecretBytes


class Utf8Note(BaseModel):
    key: SecretBytes


class HexRoot(RootModel[SecretBytes]):
    model_config = ConfigDict(ser_json_bytes='hex', val_json_bytes='hex')


class PlainNote(TypedDict):
    key: SecretBytes


@dataclass
class PlainVault:
    key: SecretBytes


class KeyPair(NamedTuple):
    key: SecretBytes


class Base64Tree(BaseModel):
    """Containers and wrapper schemas between the model's config and its secrets."""

    model_config = ConfigDict(ser_json_bytes='base64', val_json_bytes='base64', extra='allow')
    # Typing the extra items narrows `BaseModel`'s `dict[str, Any] | None`.
    __pydantic_extra__: dict[str, SecretBytes] = Field(init=False)  # pyright: ignore[reportIncompatibleVariableOverride]

    items: list[SecretBytes]
    pair: tuple[SecretBytes, int]
    many: tuple[SecretBytes, ...]
    by_name: dict[str, SecretBytes]
    by_number: dict[int, SecretBytes]
    either: Utf8Item | SecretBytes | None = None
    nested: HexRoot
    checked: Annotated[SecretBytes, AfterValidator(lambda v: v)]
    sized: tuple[SecretBytes] | tuple[SecretBytes, SecretBytes]
    notes: list[Utf8Note | Base64Label]
    inherited: tuple[PlainNote, PlainVault, KeyPair]


class Cat(BaseModel):
    model_config = ConfigDict(ser_json_bytes='hex', val_json_bytes='hex')
    kind: Literal['cat']
    key: SecretBytes


class Dog(BaseModel):
    kind: Literal['dog']
    key: SecretBytes


def store(
    b64: Base64Keys,
    hexed: HexKeys,
    vault: HexVault,
    note: Base64Note,
    plain: Utf8Keys,
    top: SecretBytes,
    tree: Base64Tree,
    pet: Annotated[Cat | Dog, Field(discriminator='kind')],
) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize('round_trip', [False, True])
async def test_dump_json_function_args_encodes_secret_bytes_as_their_position_does(round_trip: bool):
    """A revealed `SecretBytes` or `Secret[bytes]` is written with the `val_json_bytes` that applies to its position.

    That's the `config` of the nearest model, dataclass or `TypedDict`, which a nested model doesn't inherit. The
    non-UTF-8 values can only cross as base64 or hex. Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([store])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['store']
    keys = {'key': b'\xff\x00', 'generic': Secret(b'\xfe\x01'), 'plain': b'\xfd\x02'}
    validated = tool.args_validator.validate_python(
        {
            'b64': keys,
            'hexed': keys,
            'vault': {'key': b'\xff\x00'},
            'note': {'key': b'\xff\x00'},
            'plain': {'key': b'text'},
            'top': b'text',
            'tree': {
                'items': [b'\xff\x02'],
                'pair': (b'\xff\x03', 1),
                'many': (b'\xff\x04',),
                'by_name': {'a': b'\xff\x05'},
                'by_number': {1: b'\xff\x0b'},
                'either': SecretBytes(b'\xff\x06'),
                'nested': b'\xff\x07',
                'checked': b'\xff\x08',
                'sized': (b'\xff\x0c', b'\xff\x0d'),
                'notes': [{'label': b'\xff\x0e'}, Utf8Note(key=SecretBytes(b'text'))],
                'inherited': ({'key': b'\xff\x0f'}, {'key': b'\xff\x10'}, (b'\xff\x11',)),
                'extra_key': b'\xff\x09',
            },
            'pet': {'kind': 'cat', 'key': b'\xff\x0a'},
        }
    )

    dumped = dump_json_function_args(toolset, tool, validated, by_alias=True, round_trip=round_trip)

    shipped = JSON_CODEC.load(dict[str, Any], JSON_CODEC.dump(dict[str, Any], dumped))
    params = ToolsetCallToolParams('store', tool_args=shipped, ctx=ctx, tool=tool)
    revalidated = (await revalidate_function_call(toolset, params, engine_spec=SPEC)).tool_args
    assert _revealed(revalidated) == _revealed(validated)
    assert dumped == snapshot(
        {
            'b64': {'key': '_wA=', 'generic': '_gE=', 'plain': '_QI='},
            'hexed': {'key': 'ff00', 'generic': 'fe01', 'plain': 'fd02'},
            'vault': {'key': 'ff00'},
            'note': {'key': '_wA='},
            'plain': {'key': b'text'},
            'top': b'text',
            'tree': {
                'items': ['_wI='],
                'pair': ['_wM=', 1],
                'many': ['_wQ='],
                'by_name': {'a': '_wU='},
                'by_number': {'1': '_ws='},
                'either': '_wY=',
                'nested': 'ff07',
                'checked': '_wg=',
                'sized': ['_ww=', '_w0='],
                'notes': [{'label': '_w4='}, {'key': b'text'}],
                'inherited': [{'key': '_w8='}, {'key': '_xA='}, ['_xE=']],
                'extra_key': '_wk=',
            },
            'pet': {'kind': 'cat', 'key': 'ff0a'},
        }
    )


async def test_dump_json_function_args_writes_a_secret_shared_by_two_encodings_as_utf8():
    """One `SecretBytes` object at two positions of an argument with different `val_json_bytes` is written as UTF-8.

    A hook can put the same object in both, and the object alone doesn't say which position it's dumped at.
    Not a VCR test: no model request is involved.
    """

    def copy_key(keys: tuple[Utf8Keys, Base64Note]) -> str:
        return 'ok'  # pragma: no cover

    toolset = FunctionToolset[None]([copy_key])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['copy_key']
    shared = SecretBytes(b'text')

    dumped = dump_json_function_args(
        toolset, tool, {'keys': (Utf8Keys(key=shared), Base64Note(key=shared))}, by_alias=True
    )

    assert dumped == {'keys': [{'key': b'text'}, {'key': b'text'}]}


class ReadsUtf8(BaseModel):
    model_config = ConfigDict(ser_json_bytes='base64')
    key: SecretBytes


class ReadsBase64(BaseModel):
    model_config = ConfigDict(val_json_bytes='base64')
    key: SecretBytes


@pytest.mark.parametrize(
    'model,key,sent',
    [
        pytest.param(ReadsUtf8, b'text', b'text', id='written-base64-read-utf8'),
        pytest.param(ReadsBase64, b'\xff\x00', '_wA=', id='written-utf8-read-base64'),
    ],
)
async def test_dump_json_function_args_writes_secret_bytes_as_the_worker_reads_them(
    model: type[ReadsUtf8] | type[ReadsBase64], key: bytes, sent: bytes | str
):
    """Where a model's `ser_json_bytes` and `val_json_bytes` differ, a secret is written with `val_json_bytes`.

    The dump is only read back by the worker's validation. Where that reads UTF-8, the bytes are passed on as they
    are. Not a VCR test: no model request is involved.
    """

    def use_key(keys: ReadsUtf8 | ReadsBase64) -> str:
        return 'ok'  # pragma: no cover

    toolset = FunctionToolset[None]([use_key])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['use_key']
    validated = {'keys': model(key=SecretBytes(key))}

    dumped = dump_json_function_args(toolset, tool, validated, by_alias=True)

    assert dumped == {'keys': {'key': sent}}


@with_config(ConfigDict(val_json_bytes='base64'))
class Base64Pairs(TypedDict):
    first: KeyPair
    second: KeyPair


Nested = TypeAliasType('Nested', 'list[Nested | SecretBytes]')


@with_config(ConfigDict(val_json_bytes='base64'))
class Base64Nest(TypedDict):
    nest: Nested


@with_config(ConfigDict(val_json_bytes='base64'))
class Base64Mixed(TypedDict):
    direct: SecretBytes
    first: KeyPair
    second: KeyPair


def keep_pairs(pairs: Base64Pairs, nest: Base64Nest, mixed: Base64Mixed) -> str:
    return 'ok'  # pragma: no cover


async def test_dump_json_function_args_sends_secret_bytes_in_a_definition_as_they_are():
    """A secret in a shared or recursive definition is sent as it is, however its container is configured.

    pydantic-core reads a definition that sets no config of its own with the config of whatever it is compiled under, not
    its position's, so there is no mode to write it with: it is sent as UTF-8, as before secret bytes were encoded. A
    secret outside a definition, beside one, is still encoded. Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([keep_pairs])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['keep_pairs']
    validated = tool.args_validator.validate_python(
        {
            'pairs': {'first': (b'text',), 'second': (b'text',)},
            'nest': {'nest': [b'text', [b'text']]},
            'mixed': {'direct': b'\xff\x00', 'first': (b'text',), 'second': (b'text',)},
        }
    )

    dumped = dump_json_function_args(toolset, tool, validated, by_alias=True)

    assert dumped == snapshot(
        {
            'pairs': {'first': [b'text'], 'second': [b'text']},
            'nest': {'nest': [b'text', [b'text']]},
            'mixed': {'direct': '_wA=', 'first': [b'text'], 'second': [b'text']},
        }
    )


@with_config(ConfigDict(val_json_bytes='base64'))
class Upload(TypedDict):
    kind: Literal['upload']
    key: SecretBytes


class Stored(TypedDict):
    kind: Literal['stored']
    key: SecretBytes


@with_config(ConfigDict(val_json_bytes='base64'))
class Direct(TypedDict):
    key: SecretBytes


def save_item(
    item: Upload | Stored,
    backup: Stored,
    direct: Direct,
    tagged: Annotated[Upload | Stored, Field(discriminator='kind')],
    # Left unset: a secret under labelled choices is masked whatever its mode. The parameter covers the choices' labels.
    labeled: Annotated[Upload, Tag('upload')] | Annotated[Stored, Tag('stored')] | None = None,
    **extra: Upload | Stored,
) -> str:
    return 'ok'  # pragma: no cover


async def test_dump_json_function_args_sends_secret_bytes_as_they_are_where_a_union_has_a_definition():
    """A parameter whose schema has a union with a shared choice is sent as it is, however its other choices are configured.

    The choice that validated a value can't be told from the others without following the definition, and a choice
    that reads `base64` would give its mode to a value that a shared `TypedDict` validated. Another parameter of the
    same tool is still encoded. Not a VCR test: no model request is involved.
    """
    toolset = FunctionToolset[None]([save_item])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['save_item']
    validated = tool.args_validator.validate_python(
        {
            'item': {'kind': 'stored', 'key': b'text'},
            'backup': {'kind': 'stored', 'key': b'text'},
            'direct': {'key': b'\xff\x00'},
            'tagged': {'kind': 'stored', 'key': b'text'},
            'spare': {'kind': 'stored', 'key': b'text'},
        }
    )

    dumped = dump_json_function_args(toolset, tool, validated, by_alias=True)

    assert dumped == snapshot(
        {
            'item': {'kind': 'stored', 'key': b'text'},
            'backup': {'kind': 'stored', 'key': b'text'},
            'direct': {'key': '_wA='},
            'tagged': {'kind': 'stored', 'key': b'text'},
            'labeled': None,
            'spare': {'kind': 'stored', 'key': b'text'},
        }
    )


class Lit(TypedDict):
    kind: Literal['lit']
    value: SecretStr


class Call(TypedDict):
    kind: Literal['call']
    args: list[Expr]


Expr = Annotated[Lit | Call, Field(discriminator='kind')]


@with_config(ConfigDict(val_json_bytes='base64'))
class Base64Program(TypedDict):
    key: SecretBytes


def run_expr(expr: Expr) -> str:
    return 'ok'  # pragma: no cover


def run_program(program: Base64Program, expr: Expr) -> str:
    return 'ok'  # pragma: no cover


@pytest.mark.parametrize(
    'tool_function,walks',
    [
        pytest.param(run_expr, False, id='no-base64-or-hex'),
        pytest.param(run_program, True, id='base64-beside-a-recursive-union-parameter'),
    ],
)
async def test_dump_json_function_args_walks_only_where_a_position_sets_base64_or_hex(
    tool_function: Callable[..., str], walks: bool, monkeypatch: pytest.MonkeyPatch
):
    """Arguments are walked for their secret bytes' modes only if a position outside a definition sets base64 or hex.

    Where one does, a parameter whose schema has a union with a definition is not walked, so a recursive union costs
    nothing, whatever its depth. Counting
    calls rather than timing them, so the test doesn't depend on the runner. Not a VCR test: no model request is
    involved.
    """
    walked: list[Any] = []
    find_bytes_modes = _function_schema._find_bytes_modes  # pyright: ignore[reportPrivateUsage]

    def count_walk(*args: Any) -> None:
        walked.append(args)
        find_bytes_modes(*args)

    monkeypatch.setattr(_function_schema, '_find_bytes_modes', count_walk)
    toolset = FunctionToolset[None]([tool_function])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))[tool_function.__name__]
    expr: dict[str, Any] = {'kind': 'lit', 'value': 'leaf'}
    for _ in range(40):
        expr = {'kind': 'call', 'args': [expr]}
    arguments = {'expr': expr} if tool_function is run_expr else {'program': {'key': b'\xff\x00'}, 'expr': expr}
    validated = tool.args_validator.validate_python(arguments)

    dumped = dump_json_function_args(toolset, tool, validated, by_alias=True)

    assert bool(walked) is walks
    assert len(walked) <= 8
    assert 'leaf' in to_json(dumped).decode()


@dataclass
@with_config(ConfigDict(val_json_bytes='base64'))
class SaltedKey:
    key: SecretBytes
    salt: InitVar[str]


async def test_dump_json_function_args_sends_a_secret_beside_an_init_var():
    """A dataclass with an `InitVar`, which isn't stored on the instance, still sends the secret beside it.

    Not a VCR test: no model request is involved.
    """

    def sign_in(login: SaltedKey) -> str:
        return 'ok'  # pragma: no cover

    toolset = FunctionToolset[None]([sign_in])
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['sign_in']
    validated = tool.args_validator.validate_python({'login': {'key': b'\xff\x00', 'salt': 'x'}})

    assert dump_json_function_args(toolset, tool, validated, by_alias=True) == {'login': {'key': '_wA='}}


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
