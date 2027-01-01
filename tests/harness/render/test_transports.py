from __future__ import annotations

import dataclasses
import inspect
from dataclasses import dataclass
from datetime import date
from typing import Annotated

import pytest
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    Json,
    SecretStr,
    TypeAdapter,
    ValidationError,
    computed_field,
    with_config,
)
from pydantic.dataclasses import dataclass as pydantic_dataclass
from render.workflows import TaskContext, Workflows
from typing_extensions import TypedDict

from pydantic_ai import Agent, RunContext, Tool, capture_run_messages
from pydantic_ai._instrumentation import model_request_parameters_attributes
from pydantic_ai.capabilities import AbstractCapability, Hooks
from pydantic_ai.durable_exec import ModelCompactMessagesParams, ModelRequestParams
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    BinaryContent,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolKind,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_harness import RenderWorkflows
from tests.durable_exec._telemetry_params import run_params

from ...durable_exec.revalidation_errors import assert_holds_no_input, upper_once
from .conftest import RecordingTaskContext, run_agent_in_task


@dataclass
class Deps:
    tenant: str


class TypedPayload(BaseModel):
    due: date
    labels: list[str]


class TypedDeps(TypedDict):
    tenant: str


class CountDeps(TypedDict):
    retries: int


def typed_argument_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del info
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('typed arguments arrived')])
    return ModelResponse(
        parts=[
            ToolCallPart(
                'typed_lookup',
                {
                    'payload': {'due': '2026-09-15', 'labels': ['render', 'pydantic']},
                    'dates': ['2026-09-16', '2026-09-17'],
                },
                tool_call_id='typed-lookup',
            )
        ]
    )


def invalid_then_valid_typed_argument_model(
    messages: list[ModelMessage],
    info: AgentInfo,
) -> ModelResponse:
    del info
    parts = [part for message in messages for part in message.parts]
    returns = [part for part in parts if isinstance(part, ToolReturnPart)]
    if any(part.outcome != 'retried' for part in returns):
        return ModelResponse(parts=[TextPart('typed arguments recovered')])
    due = '2026-09-15' if returns else 'not-a-date'
    return ModelResponse(
        parts=[
            ToolCallPart(
                'typed_lookup',
                {'payload': {'due': due, 'labels': ['render']}, 'dates': ['2026-09-16']},
                tool_call_id='typed-lookup',
            )
        ]
    )


async def test_model_and_function_transports_round_trip_public_run_context() -> None:
    seen: list[tuple[Deps, str | None, RunUsage, UsageLimits | None, object]] = []
    model = TestModel(call_tools=['lookup'])
    runtime = RenderWorkflows[Deps](Workflows(), deps_type=Deps)
    agent = Agent[Deps, str](
        model,
        name='transport-agent',
        deps_type=Deps,
        capabilities=[runtime],
    )

    @agent.tool
    async def lookup(ctx: RunContext[Deps], value: str) -> str:
        seen.append((ctx.deps, ctx.run_id, ctx.usage, ctx.usage_limits, ctx.model))
        return f'{ctx.deps.tenant}:{value}'

    async def run_agent_impl(ctx: TaskContext) -> str:
        del ctx
        result = await agent.run(
            'look up status',
            deps=Deps('acme'),
            usage=RunUsage(requests=2, input_tokens=10),
            usage_limits=UsageLimits(request_limit=8),
        )
        return result.output

    run_agent = runtime.task(run_agent_impl)
    context = RecordingTaskContext()
    pending = run_agent.func(context)
    assert inspect.isawaitable(pending)
    assert isinstance(await pending, str)

    assert seen
    deps, run_id, usage, usage_limits, child_model = seen[0]
    assert deps == Deps('acme')
    assert run_id is not None
    assert usage.requests >= 3
    assert usage_limits == UsageLimits(request_limit=8)
    assert child_model is model
    assert 'transport-agent__model.request' in context.task_names
    assert 'transport-agent__function_toolset__<agent>.call_tool' in context.task_names


async def test_function_arguments_are_revalidated_after_the_json_boundary() -> None:
    seen: list[tuple[TypedPayload, list[date]]] = []
    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    agent = Agent[None, str](
        FunctionModel(typed_argument_model),
        name='typed-arguments',
        deps_type=type(None),
        capabilities=[runtime],
    )

    @agent.tool_plain
    async def typed_lookup(payload: TypedPayload, dates: list[date]) -> str:
        seen.append((payload, dates))
        return 'ok'

    async def run_agent_impl(ctx: TaskContext) -> str:
        del ctx
        return (await agent.run('use typed arguments')).output

    run_agent = runtime.task(run_agent_impl)
    context = RecordingTaskContext()
    pending = run_agent.func(context)
    assert inspect.isawaitable(pending)

    assert await pending == 'typed arguments arrived'
    assert seen == [
        (
            TypedPayload(due=date(2026, 9, 15), labels=['render', 'pydantic']),
            [date(2026, 9, 16), date(2026, 9, 17)],
        )
    ]
    assert 'typed-arguments__function_toolset__<agent>.call_tool' in context.task_names


async def test_function_argument_revalidation_error_holds_no_input() -> None:
    """Not a VCR test: no model request is involved, only the transport's validation of a call's arguments."""
    from pydantic_ai.durable_exec import ToolsetCallToolParams

    def note(text: Annotated[str, AfterValidator(upper_once)]) -> str:
        return text  # pragma: no cover

    agent = Agent(TestModel(), name='revalidation-error', capabilities=[RenderWorkflows(Workflows())])
    runtime = RenderWorkflows.from_agent(agent)
    assert runtime is not None
    transports = runtime.get_durable_operation_backend().parameter_transports
    toolset = FunctionToolset[None]([note], id='tools')
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['note']

    with pytest.raises(ValidationError) as exc_info:
        await transports.prepare_function_call(
            toolset, ToolsetCallToolParams('note', tool_args={'text': 'SECRET'}, ctx=ctx, tool=tool)
        )
    assert_holds_no_input(exc_info.value)


def aliased_argument_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del info
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('aliased arguments arrived')])
    args = {'guestName': 'Ada', 'nights': 2}
    return ModelResponse(parts=[ToolCallPart('book', args, tool_call_id='book')])


async def test_aliased_function_arguments_are_revalidated_after_the_json_boundary() -> None:
    """Render's JSON codec ships validated arguments by Python name, while the tool's schema reads `guestName`."""
    seen: list[tuple[str, int]] = []
    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    agent = Agent[None, str](
        FunctionModel(aliased_argument_model),
        name='aliased-arguments',
        deps_type=type(None),
        capabilities=[runtime],
    )

    @agent.tool_plain
    async def book(guest: Annotated[str, Field(alias='guestName')], nights: int) -> str:
        seen.append((guest, nights))
        return 'ok'

    async def run_agent_impl(ctx: TaskContext) -> str:
        del ctx
        return (await agent.run('book Paris for Ada')).output

    run_agent = runtime.task(run_agent_impl)
    context = RecordingTaskContext()
    pending = run_agent.func(context)
    assert inspect.isawaitable(pending)

    assert await pending == 'aliased arguments arrived'
    assert seen == [('Ada', 2)]
    assert 'aliased-arguments__function_toolset__<agent>.call_tool' in context.task_names


class Room(BaseModel):
    name: str = Field(alias='roomName')
    max_price: float | None = Field(None, alias='maxPrice')


@pydantic_dataclass
class Guest:
    name: Annotated[str, Field(alias='guestName')]


def nested_aliased_argument_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del info
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('nested aliased arguments arrived')])
    args = {'room': {'roomName': 'A1', 'maxPrice': 10}, 'guest': {'guestName': 'Ada'}}
    return ModelResponse(parts=[ToolCallPart('book', args, tool_call_id='book')])


async def test_nested_aliased_function_arguments_cross_the_json_boundary_by_alias() -> None:
    """By Python name, the required `roomName` would fail revalidation and `maxPrice` would revalidate to its default.

    Not a VCR test: the claim is about the arguments crossing into the chained task run, and no provider request
    is involved.
    """
    seen: list[tuple[str, float | None, str]] = []
    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    agent = Agent[None, str](
        FunctionModel(nested_aliased_argument_model),
        name='nested-aliased-arguments',
        deps_type=type(None),
        capabilities=[runtime],
    )

    @agent.tool_plain
    async def book(room: Room, guest: Guest) -> str:
        seen.append((room.name, room.max_price, guest.name))
        return 'ok'

    async def run_agent_impl(ctx: TaskContext) -> str:
        del ctx
        return (await agent.run('book A1 for Ada')).output

    run_agent = runtime.task(run_agent_impl)
    pending = run_agent.func(RecordingTaskContext())
    assert inspect.isawaitable(pending)

    assert await pending == 'nested aliased arguments arrived'
    assert seen == [('A1', 10.0, 'Ada')]


class Batch(BaseModel):
    nums: Json[list[int]]


class Line(BaseModel):
    image: ImageUrl
    nums: Json[list[int]] | None = None

    @computed_field
    @property
    def count(self) -> int:
        return len(self.nums or [])


def json_argument_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del info
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if returns:
        return ModelResponse(parts=[TextPart(', '.join(f'{part.tool_name}: {part.outcome}' for part in returns))])
    return ModelResponse(
        parts=[
            ToolCallPart('sum_nums', {'nums': '[1, 2]'}, tool_call_id='nums'),
            ToolCallPart('sum_batch', {'nums': '[3, 4]'}, tool_call_id='batch'),
            ToolCallPart('sum_named', {'a': '[5]', 'b': '[6]'}, tool_call_id='named'),
            ToolCallPart(
                'tally',
                {
                    'lines': [
                        {'image': {'url': 'https://example.com/a', 'media_type': 'image/png'}, 'nums': '[7]'},
                        {'image': {'url': 'https://example.com/b', 'media_type': 'image/gif'}},
                    ],
                    'label': 'images',
                },
                tool_call_id='tally',
            ),
        ]
    )


async def test_json_function_arguments_cross_the_json_boundary_as_json_strings() -> None:
    """A validated `Json` value is the parsed list, which the tool's schema rejects with `json_type` after the boundary.

    So it crosses as a JSON string again: at the top level, nested in a model and taken by `**kwargs`. The `ImageUrl`
    media types the model set, which `round_trip=True` leaves out with the computed fields, still reach the tool.

    Not a VCR test: the claim is about the arguments crossing into the chained task run, and no provider request
    is involved.
    """
    seen: dict[str, object] = {}
    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    agent = Agent[None, str](
        FunctionModel(json_argument_model),
        name='json-arguments',
        deps_type=type(None),
        capabilities=[runtime],
    )

    @agent.tool_plain
    async def sum_nums(nums: Json[list[int]]) -> int:
        seen['sum_nums'] = nums
        return sum(nums)

    @agent.tool_plain
    async def sum_batch(batch: Batch) -> int:
        seen['sum_batch'] = batch.nums
        return sum(batch.nums)

    @agent.tool_plain
    async def sum_named(**named: Json[list[int]]) -> int:
        seen['sum_named'] = named
        return sum(map(sum, named.values()))

    @agent.tool_plain
    async def tally(lines: list[Line], label: str) -> int:
        seen['tally'] = [(line.image.media_type, line.nums, line.count) for line in lines], label
        return len(lines)

    async def run_agent_impl(ctx: TaskContext) -> str:
        del ctx
        return (await agent.run('sum the numbers')).output

    run_agent = runtime.task(run_agent_impl)
    pending = run_agent.func(RecordingTaskContext())
    assert inspect.isawaitable(pending)

    assert await pending == 'sum_nums: success, sum_batch: success, sum_named: success, tally: success'
    assert seen == {
        'sum_nums': [1, 2],
        'sum_batch': [3, 4],
        'sum_named': {'a': [5], 'b': [6]},
        'tally': ([('image/png', [7], 1), ('image/gif', None, 0)], 'images'),
    }


class StrictOrder(BaseModel):
    model_config = ConfigDict(extra='forbid')

    qty: int

    @computed_field
    @property
    def doubled(self) -> int:
        return self.qty * 2


def computed_argument_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del info
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(
        parts=[
            ToolCallPart('place', {'order': {'qty': 2}}, tool_call_id='place'),
            ToolCallPart(
                'show',
                {
                    'image': {'url': 'https://example.com/a', 'media_type': 'image/png'},
                    'note': {'data': 'aGk=', 'media_type': 'text/plain', 'identifier': 'note-1'},
                    'derived': {'data': 'aGk=', 'media_type': 'text/plain'},
                    'upload': {
                        'file_id': 'file-abc',
                        'provider_name': 'openai',
                        'media_type': 'image/png',
                        'identifier': 'upload-1',
                    },
                },
                tool_call_id='show',
            ),
        ]
    )


async def test_computed_field_function_arguments_cross_the_json_boundary() -> None:
    """Arguments with computed fields run in the chained task run with the values the agent validated.

    The computed field of a model with `extra='forbid'` is left out, which validation after the boundary would
    reject with `extra_forbidden`, and computed again there. The `ImageUrl` media type, `BinaryContent` identifier and
    `UploadedFile` media type and identifier the model set are kept, so the URL with no extension has a media type and
    the identifiers aren't derived from the data or file ID instead.

    Not a VCR test: the claim is about the arguments crossing into the chained task run, and no provider request
    is involved.
    """
    seen: dict[str, object] = {}
    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    agent = Agent[None, str](
        FunctionModel(computed_argument_model),
        name='computed-arguments',
        deps_type=type(None),
        capabilities=[runtime],
    )

    @agent.tool_plain
    async def place(order: StrictOrder) -> str:
        seen['place'] = order, order.doubled
        return 'placed'

    @agent.tool_plain
    async def show(image: ImageUrl, note: BinaryContent, derived: BinaryContent, upload: UploadedFile) -> str:
        seen['show'] = (image.media_type, note.identifier, derived.identifier, upload.media_type, upload.identifier)
        return 'shown'

    async def run_agent_impl(ctx: TaskContext) -> str:
        del ctx
        return (await agent.run('place the order')).output

    run_agent = runtime.task(run_agent_impl)
    pending = run_agent.func(RecordingTaskContext())
    assert inspect.isawaitable(pending)

    assert await pending == 'done'
    assert seen == {
        'place': (StrictOrder(qty=2), 4),
        'show': ('image/png', 'note-1', 'c22b5f', 'image/png', 'upload-1'),
    }


class Creds(BaseModel):
    token: SecretStr = Field(alias='apiToken')


def secret_argument_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del info
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('logged in')])
    return ModelResponse(parts=[ToolCallPart('login', {'token': 'hunter2', 'creds': {'apiToken': 'swordfish'}})])


async def test_secret_function_arguments_cross_the_json_boundary_as_their_values() -> None:
    """A `SecretStr` dumps as `'**********'` in JSON mode, which the tool would get as the secret after the boundary.

    So it crosses as its value: at the top level, and nested in a model under an alias.

    Not a VCR test: the claim is about the arguments crossing into the chained task run, and no provider request
    is involved.
    """
    seen: list[tuple[str, str]] = []
    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    agent = Agent[None, str](
        FunctionModel(secret_argument_model),
        name='secret-arguments',
        deps_type=type(None),
        capabilities=[runtime],
    )

    @agent.tool_plain
    async def login(token: SecretStr, creds: Creds) -> str:
        seen.append((token.get_secret_value(), creds.token.get_secret_value()))
        return 'ok'

    async def run_agent_impl(ctx: TaskContext) -> str:
        del ctx
        return (await agent.run('log in')).output

    run_agent = runtime.task(run_agent_impl)
    pending = run_agent.func(RecordingTaskContext())
    assert inspect.isawaitable(pending)

    assert await pending == 'logged in'
    assert seen == [('hunter2', 'swordfish')]


class Venue(TypedDict):
    room: Annotated[str, Field(alias='roomName')]


@with_config(ConfigDict(validate_by_name=True))
class NamedVenue(TypedDict):
    room: Annotated[str, Field(alias='roomName')]


def typed_dict_aliased_argument_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del info
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if returns:
        return ModelResponse(parts=[TextPart(', '.join(f'{part.tool_name}: {part.outcome}' for part in returns))])
    args = {'venue': {'roomName': 'A1'}, 'guests': 2}
    return ModelResponse(
        parts=[
            ToolCallPart('book_venue', args, tool_call_id='venue'),
            ToolCallPart('book_named_venue', args, tool_call_id='named-venue'),
        ]
    )


async def test_typed_dict_aliased_fields_need_validate_by_name_to_cross_the_json_boundary() -> None:
    """A validated `TypedDict` parameter is a plain dict keyed by Python name, so it crosses the boundary that way.

    The serializer for the arguments sees no field types, so it can't write the `TypedDict`'s aliases. After the
    boundary, the tool's schema reads `roomName`, so the argument revalidates only when the `TypedDict` also
    validates by name.

    Not a VCR test: the claim is about the arguments crossing into the chained task run, and no provider request
    is involved.
    """
    seen: list[str] = []
    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    agent = Agent[None, str](
        FunctionModel(typed_dict_aliased_argument_model),
        name='typed-dict-aliased-arguments',
        deps_type=type(None),
        capabilities=[runtime],
    )

    # Revalidation rejects the by-name `venue`, so this tool never runs.
    @agent.tool_plain
    async def book_venue(venue: Venue, guests: int) -> str:  # pragma: no cover
        return venue['room']

    @agent.tool_plain
    async def book_named_venue(venue: NamedVenue, guests: int) -> str:
        seen.append(venue['room'])
        return 'ok'

    async def run_agent_impl(ctx: TaskContext) -> str:
        del ctx
        return (await agent.run('book A1')).output

    run_agent = runtime.task(run_agent_impl)
    pending = run_agent.func(RecordingTaskContext())
    assert inspect.isawaitable(pending)

    assert await pending == 'book_venue: retried, book_named_venue: success'
    assert seen == ['A1']


async def test_invalid_typed_arguments_follow_normal_model_retry_control_flow() -> None:
    seen: list[TypedPayload] = []
    runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
    agent = Agent[None, str](
        FunctionModel(invalid_then_valid_typed_argument_model),
        name='invalid-typed-arguments',
        deps_type=type(None),
        retries=1,
        capabilities=[runtime],
    )

    @agent.tool_plain
    async def typed_lookup(payload: TypedPayload, dates: list[date]) -> str:
        assert dates == [date(2026, 9, 16)]
        seen.append(payload)
        return 'ok'

    async def run_agent_impl(ctx: TaskContext) -> str:
        del ctx
        return (await agent.run('retry invalid typed arguments')).output

    run_agent = runtime.task(run_agent_impl)
    context = RecordingTaskContext()
    pending = run_agent.func(context)
    assert inspect.isawaitable(pending)

    assert await pending == 'typed arguments recovered'
    assert seen == [TypedPayload(due=date(2026, 9, 15), labels=['render'])]
    call_task = 'invalid-typed-arguments__function_toolset__<agent>.call_tool'
    # Pydantic rejects the malformed date before dispatching the tool call. The
    # corrected retry is the only invocation that crosses the task boundary.
    assert context.task_names.count(call_task) == 1


async def test_parameterized_mapping_dependencies_round_trip() -> None:
    seen: list[dict[str, str]] = []
    deps_type = dict[str, str]
    runtime = RenderWorkflows[dict[str, str]](Workflows(), deps_type=deps_type)
    agent = Agent[dict[str, str], str](
        TestModel(call_tools=['lookup']),
        name='mapping-deps',
        deps_type=deps_type,
        capabilities=[runtime],
    )

    @agent.tool
    async def lookup(ctx: RunContext[dict[str, str]], value: str) -> str:
        seen.append(ctx.deps)
        return f'{ctx.deps["tenant"]}:{value}'

    async def run_agent_impl(ctx: TaskContext) -> str:
        del ctx
        return (await agent.run('lookup', deps={'tenant': 'acme'})).output

    run_agent = runtime.task(run_agent_impl)
    pending = run_agent.func(RecordingTaskContext())
    assert inspect.isawaitable(pending)
    assert isinstance(await pending, str)
    assert seen == [{'tenant': 'acme'}]


async def test_typed_dict_dependencies_round_trip() -> None:
    seen: list[TypedDeps] = []
    runtime = RenderWorkflows[TypedDeps](Workflows(), deps_type=TypedDeps)
    agent = Agent[TypedDeps, str](
        TestModel(call_tools=['lookup']),
        name='typed-dict-deps',
        deps_type=TypedDeps,
        capabilities=[runtime],
    )

    @agent.tool
    async def lookup(ctx: RunContext[TypedDeps], value: str) -> str:
        seen.append(ctx.deps)
        return f'{ctx.deps["tenant"]}:{value}'

    async def run_agent_impl(ctx: TaskContext) -> str:
        del ctx
        return (await agent.run('lookup', deps=TypedDeps(tenant='acme'))).output

    run_agent = runtime.task(run_agent_impl)
    pending = run_agent.func(RecordingTaskContext())
    assert inspect.isawaitable(pending)
    assert isinstance(await pending, str)
    assert seen == [TypedDeps(tenant='acme')]


async def test_invalid_typed_dict_dependencies_fail_codec_validation() -> None:
    runtime = RenderWorkflows[CountDeps](Workflows(), deps_type=CountDeps)
    agent = Agent[CountDeps, str](
        TestModel(),
        name='invalid-typed-dict-deps',
        deps_type=CountDeps,
        capabilities=[runtime],
    )

    async def run_agent_impl(ctx: TaskContext) -> str:
        del ctx
        invalid_deps = {'retries': 'not-an-integer'}
        return (await agent.run('inspect', deps=invalid_deps)).output  # type: ignore[arg-type]

    run_agent = runtime.task(run_agent_impl)
    pending = run_agent.func(RecordingTaskContext())
    assert inspect.isawaitable(pending)
    with (
        pytest.warns(UserWarning, match='Expected `int`'),
        pytest.raises(UserError, match='Render operation invalid request'),
    ):
        await pending


async def test_child_task_model_is_guarded_when_the_worker_registers_no_instance() -> None:
    # A model-name string is deliberately not resolved when the agent is bound, so nothing is
    # registered under `default` and a child task has no instance to attach to its run context.
    runtime = RenderWorkflows[None](Workflows())
    agent = Agent[None, str]('test', name='string-model-agent', deps_type=type(None), capabilities=[runtime])

    @agent.tool
    async def inspect_model(ctx: RunContext[None]) -> str:
        return str(ctx.model)

    with pytest.raises(UserError, match="'model' is not available on 'RenderRunContext'"):
        await run_agent_in_task(agent, runtime, RecordingTaskContext())


async def test_registered_model_id_resolves_to_its_instance_in_the_child_task() -> None:
    alternate = TestModel(custom_output_text='from the alternate model')
    runtime = RenderWorkflows[None](Workflows(), models={'alternate': alternate})
    agent = Agent[None, str](
        TestModel(call_tools=['inspect_model']),
        name='registry-agent',
        deps_type=type(None),
        capabilities=[runtime],
    )
    seen: list[object] = []

    @agent.tool
    async def inspect_model(ctx: RunContext[None]) -> str:
        seen.append(ctx.model)
        return 'ok'

    output = await run_agent_in_task(agent, runtime, RecordingTaskContext(), model='alternate')

    assert output == 'from the alternate model'
    assert seen == [alternate]


async def test_unregistered_model_instance_is_rejected_before_dispatch() -> None:
    runtime = RenderWorkflows[None](Workflows())
    agent = Agent[None, str](TestModel(), name='instance-agent', deps_type=type(None), capabilities=[runtime])
    context = RecordingTaskContext()

    async def run_agent_impl(ctx: TaskContext) -> str:
        del ctx
        return (await agent.run('inspect', model=TestModel(custom_output_text='unregistered'))).output

    run_agent = runtime.task(run_agent_impl)
    pending = run_agent.func(context)
    assert inspect.isawaitable(pending)

    # An instance cannot cross the task boundary, so the run fails before any task is started
    # rather than rebuilding a different model from its name on the worker.
    with pytest.raises(UserError, match='was not registered with `RenderWorkflows`'):
        await pending
    assert context.task_names == []


async def test_worker_context_keeps_availability_validation_and_queue_guards() -> None:
    """What a child task's tool enqueues reaches the parent only through the task's JSON result.

    The child runs on a context rebuilt from JSON, with no live path to the parent's queue, so the parent's history
    holding the message shows the result carried it. Replaying a recorded result isn't exercised here. Changing a
    queued message inside the task still raises.
    """
    runtime = RenderWorkflows[None](Workflows())
    agent = Agent[None, str](
        TestModel(call_tools=['inspect_context']),
        name='worker-context-contract',
        deps_type=type(None),
        validation_context=lambda ctx: {'worker_run_id': ctx.run_id},
        capabilities=[Hooks(id='visible'), runtime],
    )

    @agent.tool
    def inspect_context(ctx: RunContext[None]) -> str:
        assert ctx.available_tool_names == {'inspect_context'}
        assert 'visible' in ctx.active_capability_ids
        assert ctx.is_tool_available('inspect_context')
        assert ctx.validation_context == {'worker_run_id': ctx.run_id}
        enqueue_id = ctx.enqueue('carried to the parent')
        assert enqueue_id is not None
        with pytest.raises(UserError, match='not supported inside a durable task'):
            ctx.dequeue(enqueue_id)
        with pytest.raises(UserError, match='not supported inside a durable task'):
            ctx.cancel()
        with pytest.raises(UserError, match="'messages' is not available"):
            _ = ctx.messages
        return 'context checked'

    context = RecordingTaskContext()
    with capture_run_messages() as messages:
        assert 'context checked' in await run_agent_in_task(agent, runtime, context)
    assert 'worker-context-contract__function_toolset__<agent>.call_tool' in context.task_names
    assert [part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart)] == [
        'go',
        'carried to the parent',
    ]


async def test_in_flight_works_in_workflow_code_and_raises_in_child_tasks() -> None:
    """`ctx.in_flight` works in workflow code, such as a capability hook, and raises in a child task."""
    errors: list[str] = []
    live: list[int] = []

    class InFlightInWorkflowCode(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            live.append(len(ctx.in_flight.live()))

    runtime = RenderWorkflows[None](Workflows())
    agent = Agent[None, str](
        TestModel(call_tools=['in_task']),
        name='in-flight-contract',
        deps_type=type(None),
        capabilities=[InFlightInWorkflowCode(), runtime],
    )

    @agent.tool
    async def in_task(ctx: RunContext[None]) -> str:
        with pytest.raises(UserError) as exc_info:
            _ = ctx.in_flight
        errors.append(str(exc_info.value))
        return 'checked'

    context = RecordingTaskContext()
    assert 'checked' in await run_agent_in_task(agent, runtime, context)
    assert 'in-flight-contract__function_toolset__<agent>.call_tool' in context.task_names
    assert live == [0]
    assert errors == [
        "`ctx.in_flight` is not supported inside a durable task: the durable runtime replays the task's recorded "
        'result without re-running your code, so work it started or registered would be lost.'
    ]


async def test_model_compaction_preserves_settings_and_rebuilds_the_worker_model() -> None:
    from pydantic_ai import ModelRequestContext
    from pydantic_ai.models import ModelRequestParameters

    class CompactModel(TestModel):
        async def compact_messages(
            self, request_context: ModelRequestContext, *, instructions: str | None = None
        ) -> ModelResponse:
            assert request_context.model is self
            assert request_context.model_settings == {'temperature': 0.2}
            assert instructions == 'Keep decisions'
            return ModelResponse(parts=[TextPart('compacted')])

    model = CompactModel()
    agent = Agent(model, name='compact', capabilities=[RenderWorkflows(Workflows())])
    runtime = RenderWorkflows.from_agent(agent)
    assert runtime is not None
    request = ModelRequestContext(
        model=model,
        messages=[],
        model_settings={'temperature': 0.2},
        model_request_parameters=ModelRequestParameters(),
    )

    async def handler(context: ModelRequestContext) -> ModelResponse:
        return await context.model.compact_messages(context, instructions='Keep decisions')

    tasks = RecordingTaskContext()
    with runtime.activate(tasks):
        result = await runtime.wrap_model_request(
            RunContext(deps=None, model=model, usage=RunUsage()), request_context=request, handler=handler
        )
    assert result.parts == [TextPart('compacted')]
    assert tasks.task_names == ['compact__model.compact_messages']


async def test_worker_context_names_tools_by_kind_on_copies() -> None:
    lookup_kind = ToolKind('test_render_transports', 'lookup')

    def lookup(query: str) -> str:
        return query  # pragma: no cover - only listed

    def inspect_kinds(ctx: RunContext[None]) -> str:
        assert ctx.tool_name_for_kind(lookup_kind) == 'lookup'
        assert dataclasses.replace(ctx).tool_name_for_kind(lookup_kind) == 'lookup'
        return 'kinds checked'

    runtime = RenderWorkflows[None](Workflows())
    agent = Agent[None, str](
        TestModel(call_tools=['inspect_kinds']),
        name='worker-tool-kinds',
        deps_type=type(None),
        toolsets=[FunctionToolset([Tool(lookup, tool_kind=lookup_kind), inspect_kinds], id='kinds')],
        capabilities=[runtime],
    )

    context = RecordingTaskContext()
    assert 'kinds checked' in await run_agent_in_task(agent, runtime, context)


def test_model_request_transport_carries_the_attempt() -> None:
    """The child task gets the attempt at the request step, which its stream events record as their origin's.

    Not a VCR test: the claim is about the attempt crossing the Render payload boundary, which involves no provider
    request.
    """
    from pydantic_ai.durable_exec import ModelRequestParams
    from pydantic_ai.messages import ModelRequest
    from pydantic_ai.models import ModelRequestParameters

    agent = Agent(TestModel(), name='attempt-transport', capabilities=[RenderWorkflows(Workflows())])
    runtime = RenderWorkflows.from_agent(agent)
    assert runtime is not None
    transport = runtime.get_durable_operation_backend().parameter_transports.model_request(ModelResponse)
    params = ModelRequestParams(
        None,
        messages=[ModelRequest.user_text_prompt('hi')],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
        run_context=RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run', run_step=1),
        attempt=3,
    )
    assert transport.load(transport.dump(params), runtime=None).attempt == 3


def test_model_request_transport_carries_mcp_telemetry_redaction_fields() -> None:
    """The child task redacts a URL-derived MCP identity on the model unit's span, as in-process runs do."""
    identity = 'mcp.example.test'
    agent = Agent(TestModel(), name='telemetry-transport', capabilities=[RenderWorkflows(Workflows())])
    runtime = RenderWorkflows.from_agent(agent)
    assert runtime is not None
    transports = runtime.get_durable_operation_backend().parameter_transports
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run', run_step=1)

    def parameters() -> ModelRequestParameters:
        return ModelRequestParameters(
            function_tools=[ToolDefinition(name='ping', capability_id=identity)],
            _telemetry_mcp_url_ids={identity},
            _telemetry_mcp_url_toolset_ids={identity},
            _telemetry_mcp_url_tool_names={'ping'},
            deferred_capability_ids={'SENTINEL-skill'},
            _telemetry_content_capability_ids={'SENTINEL-skill'},
        )

    def assert_restored(restored: ModelRequestParameters) -> None:
        assert restored._telemetry_mcp_url_ids == {identity}  # pyright: ignore[reportPrivateUsage]
        assert restored._telemetry_mcp_url_toolset_ids == {identity}  # pyright: ignore[reportPrivateUsage]
        assert restored._telemetry_mcp_url_tool_names == {'ping'}  # pyright: ignore[reportPrivateUsage]
        assert restored._telemetry_content_capability_ids == {'SENTINEL-skill'}  # pyright: ignore[reportPrivateUsage]
        assert identity not in str(model_request_parameters_attributes(restored))
        attributes = str(model_request_parameters_attributes(restored, include_content=False))
        assert identity not in attributes
        assert 'SENTINEL-skill' not in attributes

    request_transport = transports.model_request(ModelResponse)
    params = ModelRequestParams(
        None,
        messages=[ModelRequest.user_text_prompt('hi')],
        model_settings=None,
        model_request_parameters=parameters(),
        run_context=ctx,
        attempt=1,
    )
    assert_restored(request_transport.load(request_transport.dump(params), runtime=None).model_request_parameters)

    # A payload from before the content id set existed still loads.
    old_payload = request_transport.dump(params)
    assert isinstance(old_payload, dict)
    del old_payload['telemetry_content_capability_ids']
    old = request_transport.load(old_payload, runtime=None).model_request_parameters
    assert old._telemetry_content_capability_ids == set()  # pyright: ignore[reportPrivateUsage]

    compact_transport = transports.compact_messages()
    compact = ModelCompactMessagesParams(
        None,
        request_context=ModelRequestContext(
            model=TestModel(),
            messages=[ModelRequest.user_text_prompt('hi')],
            model_settings=None,
            model_request_parameters=parameters(),
        ),
        instructions=None,
        run_context=ctx,
    )
    assert_restored(
        compact_transport.load(compact_transport.dump(compact), runtime=None).request_context.model_request_parameters
    )


async def test_only_dynamic_tool_call_payloads_carry_the_discovered_fingerprint() -> None:
    """A function tool call's payload has no `discovered_fingerprint` key, so it's what it was before the key existed.

    A dynamic tool call's payload recorded before the key existed decodes with no fingerprint, which runs the call
    unchecked, as it did then.
    """
    from pydantic_ai.durable_exec import DynamicToolsetCallToolParams, ToolsetCallToolParams
    from pydantic_ai.toolsets import DynamicToolset

    def double(x: int) -> int:
        return x * 2  # pragma: no cover

    agent = Agent(TestModel(), name='fingerprint-transport', capabilities=[RenderWorkflows(Workflows())])
    runtime = RenderWorkflows.from_agent(agent)
    assert runtime is not None
    transports = runtime.get_durable_operation_backend().parameter_transports
    toolset = FunctionToolset[None]([double], id='tools')
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run', run_step=1)
    tool = (await toolset.get_tools(ctx))['double']

    function_payload = transports.function_call(toolset).dump(
        ToolsetCallToolParams('double', tool_args={'x': 1}, ctx=ctx, tool=tool)
    )
    assert 'discovered_fingerprint' not in function_payload

    dynamic_transport = transports.dynamic_call(DynamicToolset[None](lambda ctx: toolset, id='dynamic'))
    dynamic_payload = dynamic_transport.dump(
        DynamicToolsetCallToolParams(
            'double', tool_args={'x': 1}, ctx=ctx, tool_def=tool.tool_def, discovered_fingerprint='fingerprint'
        )
    )
    assert dynamic_transport.load(dynamic_payload, runtime=None).discovered_fingerprint == 'fingerprint'

    del dynamic_payload['discovered_fingerprint']
    assert dynamic_transport.load(dynamic_payload, runtime=None).discovered_fingerprint is None


async def test_capability_operation_payload_from_2_82_decodes_without_the_history_processed_flag() -> None:
    """A 2.82.0 payload carries a `_history_processed` flag beside the run context codec's keys, which it ignores.

    Not a VCR test: the claim is about decoding a payload, which only a 2.82.0 worker or a hand-built one carries, and
    no provider request is involved.
    """
    from pydantic_ai.capabilities import durable_operation
    from pydantic_ai.durable_exec import CapabilityOperationParams

    class BeforeModelRequest(AbstractCapability[None]):
        id = 'before'

        @durable_operation('before_model_request')
        async def before_model_request(  # pragma: no cover - only its declaration is used
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            return request_context

    agent = Agent(
        TestModel(),
        name='history-processed-transport',
        deps_type=type(None),
        capabilities=[BeforeModelRequest(), RenderWorkflows[None](Workflows())],
    )
    runtime = RenderWorkflows.from_agent(agent)
    assert runtime is not None
    declaration = runtime._capability_declarations[('before', 'before_model_request')]  # pyright: ignore[reportPrivateUsage]
    transport = runtime.get_durable_operation_backend().parameter_transports.capability_operation(declaration)
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run', run_step=1)

    payload = transport.dump(CapabilityOperationParams(ctx, arguments={}, model_id='test'))
    run_context = payload['run_context']
    assert isinstance(run_context, dict)
    assert '_history_processed' not in run_context
    run_context['_history_processed'] = True

    params = transport.load(payload, runtime=None)

    assert (params.run_context.run_id, params.run_context.run_step, params.model_id) == ('run', 1, 'test')
    assert not hasattr(params.run_context, '_history_processed')
    assert not params.history_processed


@pytest.mark.parametrize('compact', [False, True])
@pytest.mark.parametrize('rebuilt', [False, True])
@pytest.mark.parametrize('content_ids', [False, True])
def test_render_model_request_payload_matches_the_one_main_records(content_ids: bool, rebuilt: bool, compact: bool):
    """A run without content ids sends what `main` sends, so a payload it dumped means the same here.

    Not a VCR test: it pins the task input, which no run shows.
    """
    model = TestModel()
    ctx = RunContext(deps=None, model=model, usage=RunUsage(), run_id='run', run_step=1)
    parameters = run_params(content_ids, rebuilt)
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('hi')]
    agent = Agent(model, name='wire', capabilities=[RenderWorkflows(Workflows())])
    runtime = RenderWorkflows.from_agent(agent)
    assert runtime is not None
    transports = runtime.get_durable_operation_backend().parameter_transports
    if compact:
        request = ModelRequestContext(
            model=model, messages=messages, model_settings=None, model_request_parameters=parameters
        )
        payload = transports.compact_messages().dump(
            ModelCompactMessagesParams(request_context=request, instructions=None, run_context=ctx)
        )
    else:
        payload = transports.model_request(ModelResponse).dump(
            ModelRequestParams(
                messages=messages, model_settings=None, model_request_parameters=parameters, run_context=ctx
            )
        )
    wire = TypeAdapter(dict[str, object]).validate_python(payload)

    # The wire keys and trace-only values `main` sends for the same run.
    keys = (
        {
            'instructions',
            'messages',
            'model_id',
            'model_request_parameters',
            'model_settings',
            'run_context',
            'streaming',
            'telemetry_mcp_url_ids',
            'telemetry_mcp_url_tool_names',
            'telemetry_mcp_url_toolset_ids',
        }
        if compact
        else {
            'attempt',
            'messages',
            'model_id',
            'model_request_parameters',
            'model_settings',
            'run_context',
            'telemetry_mcp_url_ids',
            'telemetry_mcp_url_tool_names',
            'telemetry_mcp_url_toolset_ids',
        }
    )
    telemetry: dict[str, object] = {
        'telemetry_mcp_url_ids': [],
        'telemetry_mcp_url_toolset_ids': [],
        'telemetry_mcp_url_tool_names': None if rebuilt else [],
    }
    if content_ids:
        keys.add('telemetry_content_capability_ids')
        telemetry['telemetry_content_capability_ids'] = ['docs']
    assert set(wire) == keys
    assert {key: value for key, value in wire.items() if key.startswith('telemetry_')} == telemetry
