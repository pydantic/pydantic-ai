import asyncio
import json
import sys
from collections.abc import Generator
from dataclasses import replace
from datetime import datetime, timedelta
from functools import partial
from importlib import import_module
from typing import Annotated, Any, Self
from uuid import UUID

import pytest
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    Json,
    JsonValue,
    SecretStr,
    TypeAdapter,
    ValidationError,
    computed_field,
)
from pydantic.dataclasses import dataclass as pydantic_dataclass

from pydantic_ai import (
    Agent,
    Choice,
    Choices,
    RunContext,
)
from pydantic_ai._instrumentation import model_request_parameters_attributes
from pydantic_ai.capabilities import AbstractCapability, durable_operation
from pydantic_ai.durable_exec import ModelCompactMessagesParams, ModelRequestParams
from pydantic_ai.messages import (
    BinaryContent,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolKind,
    UploadedFile,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset, ToolsetTool
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef

from ...conftest import try_import
from ...durable_exec._telemetry_params import run_params
from ...durable_exec.revalidation_errors import assert_holds_no_input, upper_once
from ...workspace_fakes import InMemoryProvider

with try_import() as imports_successful:
    from durabletask import task
    from durabletask.client import OrchestrationFailedError

    import pydantic_ai_harness
    from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability, run_durable

    from .worker import (
        InMemoryWorker,
        completed,
        registered_agent,
        run_agent,
        schedule_agent,
    )

pytestmark = pytest.mark.skipif(not imports_successful(), reason='durabletask not installed')


def test_import_without_mcp(monkeypatch: pytest.MonkeyPatch) -> None:
    package = 'pydantic_ai_harness.azure_durable_task'
    monkeypatch.delattr(pydantic_ai_harness, 'azure_durable_task', raising=False)
    for name in [name for name in sys.modules if name == package or name.startswith(f'{package}.')]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, 'pydantic_ai.mcp', None)

    durability_type = import_module(package).AzureDurableTaskDurability
    durability = durability_type.from_agent(Agent(TestModel(), name='no-mcp', capabilities=[durability_type()]))
    assert durability is not None
    assert durability.get_durable_operation_backend().registrations()


@pytest.mark.parametrize('non_utf8', [False, True])
def test_serialization_failure_is_terminal_with_native_retries(
    durable_worker: 'InMemoryWorker', non_utf8: bool
) -> None:
    effects: list[str] = []
    agent = Agent(
        TestModel(custom_output_text='done'),
        name='bad-json',
        capabilities=[
            AzureDurableTaskDurability(
                tool_options=task.RetryPolicy(first_retry_interval=timedelta(seconds=1), max_number_of_attempts=2)
            )
        ],
    )

    @agent.tool_plain
    def write() -> object:
        effects.append('written')
        return b'\xff' if non_utf8 else object()

    with registered_agent(durable_worker, agent):
        handle = schedule_agent(durable_worker, agent, 'Go', deps=None)
        durable_worker.run_until_idle()
        assert effects == ['written']
        assert durable_worker.timers == []
        with pytest.raises(OrchestrationFailedError, match='Durable Task serialization failed'):
            completed(durable_worker, handle)
    assert effects == ['written']


def test_typed_tool_arguments_are_restored_from_json(durable_worker: 'InMemoryWorker') -> None:
    class Payload(BaseModel):
        value: int
        timestamp: datetime
        identifier: UUID
        encoded: Json[list[int]]

    args = {
        'value': 42,
        'timestamp': '2026-01-01T00:00:00Z',
        'identifier': '12345678-1234-5678-1234-567812345678',
        'encoded': '[1,2]',
    }
    observed: list[int] = []
    validated: list[int] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[ToolCallPart('consume', json.dumps(args))] if len(messages) == 1 else [TextPart('done')]
        )

    agent = Agent(FunctionModel(model), deps_type=int, name='typed-args', capabilities=[AzureDurableTaskDurability()])

    def validate(ctx: RunContext[int], payload: Payload) -> None:
        assert isinstance(payload, Payload)
        assert ctx.deps == 7
        validated.append(payload.value)

    @agent.tool_plain(args_validator=validate)
    def consume(payload: Payload) -> str:
        assert isinstance(payload, Payload)
        assert payload.timestamp.year == 2026
        assert payload.identifier.hex == '12345678123456781234567812345678'
        assert payload.encoded == [1, 2]
        observed.append(payload.value)
        return 'typed'

    with registered_agent(durable_worker, agent):
        assert run_agent(durable_worker, agent, 'Hi', deps=7).output == 'done'
    assert observed == [42]
    assert validated == [42]


async def test_tool_argument_revalidation_error_holds_no_input() -> None:
    """Not a VCR test: no model request is involved, only the transport's validation of a call's arguments."""
    from pydantic_ai.durable_exec import ToolsetCallToolParams

    def note(text: Annotated[str, AfterValidator(upper_once)]) -> str:
        return text  # pragma: no cover

    agent = Agent(TestModel(), name='revalidation-error', capabilities=[AzureDurableTaskDurability()])
    capability = AzureDurableTaskDurability.from_agent(agent)
    assert capability is not None
    transports = capability.get_durable_operation_backend().parameter_transports
    toolset = FunctionToolset[None]([note], id='tools')
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    tool = (await toolset.get_tools(ctx))['note']

    async with capability._activity_scope(None):  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(ValidationError) as exc_info:
            await transports.prepare_function_call(
                toolset, ToolsetCallToolParams('note', tool_args={'text': 'SECRET'}, ctx=ctx, tool=tool)
            )
    assert_holds_no_input(exc_info.value)


def test_aliased_tool_arguments_are_restored_from_json(durable_worker: 'InMemoryWorker') -> None:
    """The activity input carries validated arguments by Python name, while the tool's schema reads `guestName`."""
    observed: list[tuple[str, int]] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        args = {'guestName': 'Ada', 'nights': 2}
        return ModelResponse(parts=[ToolCallPart('book', args)] if len(messages) == 1 else [TextPart('done')])

    agent = Agent(FunctionModel(model), name='aliased-args', capabilities=[AzureDurableTaskDurability()])

    @agent.tool_plain
    def book(guest: Annotated[str, Field(alias='guestName')], nights: int) -> str:
        observed.append((guest, nights))
        return 'booked'

    with registered_agent(durable_worker, agent):
        assert run_agent(durable_worker, agent, 'Hi', deps=None).output == 'done'
    assert observed == [('Ada', 2)]


def test_nested_aliased_tool_arguments_cross_the_activity_input_by_alias(durable_worker: 'InMemoryWorker') -> None:
    """By Python name, the required `roomName` would fail revalidation and `maxPrice` would revalidate to its default.

    Not a VCR test: the claim is about the arguments crossing into the activity input, and no provider request is
    involved.
    """

    class Room(BaseModel):
        name: str = Field(alias='roomName')
        max_price: float | None = Field(None, alias='maxPrice')

    @pydantic_dataclass
    class Guest:
        name: Annotated[str, Field(alias='guestName')]

    observed: list[tuple[str, float | None, str]] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        args = {'room': {'roomName': 'A1', 'maxPrice': 10}, 'guest': {'guestName': 'Ada'}}
        return ModelResponse(parts=[ToolCallPart('book', args)] if len(messages) == 1 else [TextPart('done')])

    agent = Agent(FunctionModel(model), name='nested-aliased-args', capabilities=[AzureDurableTaskDurability()])

    @agent.tool_plain
    def book(room: Room, guest: Guest) -> str:
        observed.append((room.name, room.max_price, guest.name))
        return 'booked'

    with registered_agent(durable_worker, agent):
        assert run_agent(durable_worker, agent, 'Hi', deps=None).output == 'done'
    assert observed == [('A1', 10.0, 'Ada')]


def test_json_tool_arguments_cross_the_activity_input_as_json_strings(durable_worker: 'InMemoryWorker') -> None:
    """A validated `Json` value is the parsed list, which the tool's schema rejects with `json_type` in the activity.

    So it crosses as a JSON string again: a top-level parameter's too, which the activity input's untyped dump
    can't tell apart from a list.

    Not a VCR test: the claim is about the arguments crossing into the activity input, and no provider request is
    involved.
    """

    class Batch(BaseModel):
        nums: Json[list[int]]

    seen: dict[str, list[int]] = {}

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(
            parts=[
                ToolCallPart('sum_nums', {'nums': '[1, 2]'}, tool_call_id='nums'),
                ToolCallPart('sum_batch', {'nums': '[3, 4]'}, tool_call_id='batch'),
            ]
        )

    agent = Agent(FunctionModel(model), name='json-args', capabilities=[AzureDurableTaskDurability()])

    @agent.tool_plain
    def sum_nums(nums: Json[list[int]]) -> int:
        seen['sum_nums'] = nums
        return sum(nums)

    @agent.tool_plain
    def sum_batch(batch: Batch) -> int:
        seen['sum_batch'] = batch.nums
        return sum(batch.nums)

    with registered_agent(durable_worker, agent):
        assert run_agent(durable_worker, agent, 'Hi', deps=None).output == 'done'
    assert seen == {'sum_nums': [1, 2], 'sum_batch': [3, 4]}


def test_secret_tool_arguments_cross_the_activity_input_as_their_values(durable_worker: 'InMemoryWorker') -> None:
    """A `SecretStr` dumps as `'**********'` in JSON mode, which the tool would get as the secret in the activity.

    So it crosses as its value: at the top level, and nested in a model under an alias.

    Not a VCR test: the claim is about the arguments crossing into the activity input, and no provider request is
    involved.
    """

    class Creds(BaseModel):
        token: SecretStr = Field(alias='apiToken')

    seen: list[tuple[str, str]] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        args = {'token': 'hunter2', 'creds': {'apiToken': 'swordfish'}}
        return ModelResponse(parts=[ToolCallPart('login', args)] if len(messages) == 1 else [TextPart('done')])

    agent = Agent(FunctionModel(model), name='secret-args', capabilities=[AzureDurableTaskDurability()])

    @agent.tool_plain
    def login(token: SecretStr, creds: Creds) -> str:
        seen.append((token.get_secret_value(), creds.token.get_secret_value()))
        return 'ok'

    with registered_agent(durable_worker, agent):
        assert run_agent(durable_worker, agent, 'Hi', deps=None).output == 'done'
    assert seen == [('hunter2', 'swordfish')]


def test_computed_field_tool_arguments_cross_the_activity_input(durable_worker: 'InMemoryWorker') -> None:
    """Arguments with computed fields run in the activity with the values the orchestrator validated.

    The computed field of a model with `extra='forbid'` is left out, which the activity's validation would reject
    with `extra_forbidden`, and computed again there. The `ImageUrl` media type, `BinaryContent` identifier and
    `UploadedFile` media type and identifier the model set are kept, which `round_trip=True` leaves out with the
    computed fields, so the URL with no extension has a media type and the identifiers aren't derived from the data
    or file ID instead.

    Not a VCR test: the claim is about the arguments crossing into the activity input, and no provider request is
    involved.
    """

    class Order(BaseModel):
        model_config = ConfigDict(extra='forbid')

        qty: int

        @computed_field
        @property
        def doubled(self) -> int:
            return self.qty * 2

    seen: dict[str, object] = {}

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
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

    agent = Agent(FunctionModel(model), name='computed-args', capabilities=[AzureDurableTaskDurability()])

    @agent.tool_plain
    def place(order: Order) -> str:
        seen['place'] = order, order.doubled
        return 'placed'

    @agent.tool_plain
    def show(image: ImageUrl, note: BinaryContent, derived: BinaryContent, upload: UploadedFile) -> str:
        seen['show'] = (image.media_type, note.identifier, derived.identifier, upload.media_type, upload.identifier)
        return 'shown'

    with registered_agent(durable_worker, agent):
        assert run_agent(durable_worker, agent, 'Hi', deps=None).output == 'done'
    assert seen == {
        'place': (Order(qty=2), 4),
        'show': ('image/png', 'note-1', 'c22b5f', 'image/png', 'upload-1'),
    }


def test_choice_action_output_and_partial_output(durable_worker: 'InMemoryWorker') -> None:
    choices = Choices({'answer': Choice(value=lambda: 42)})
    choice_agent = Agent(TestModel(), output_type=choices, name='choice', capabilities=[AzureDurableTaskDurability()])
    with registered_agent(durable_worker, choice_agent):
        assert run_agent(durable_worker, choice_agent, 'Hi', deps=None).output == 42

    def output(prefix: str, value: str) -> str:
        return f'{prefix}:{value}'

    partial_agent = Agent(
        TestModel(custom_output_args={'value': 'x'}),
        output_type=partial(output, 'prefix'),
        name='partial',
        capabilities=[AzureDurableTaskDurability()],
    )
    with registered_agent(durable_worker, partial_agent):
        assert run_agent(durable_worker, partial_agent, 'Hi', deps=None).output == 'prefix:x'


def test_strict_and_json_outputs_round_trip(durable_worker: 'InMemoryWorker') -> None:
    class StrictOutput(BaseModel):
        model_config = ConfigDict(strict=True)
        timestamp: datetime

    class JsonOutput(BaseModel):
        data: Json[list[int]]

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, '{"timestamp":"2026-01-01T00:00:00Z"}')])

    strict = Agent(
        FunctionModel(model),
        output_type=StrictOutput,
        name='strict',
        capabilities=[AzureDurableTaskDurability()],
    )
    expected = strict.run_sync('Hi').output
    with registered_agent(durable_worker, strict):
        assert run_agent(durable_worker, strict, 'Hi', deps=None).output == expected

    json_agent = Agent(
        TestModel(custom_output_args={'data': '[1,2]'}),
        output_type=JsonOutput,
        name='json',
        capabilities=[AzureDurableTaskDurability()],
    )
    expected_json = json_agent.run_sync('Hi').output
    with registered_agent(durable_worker, json_agent):
        assert run_agent(durable_worker, json_agent, 'Hi', deps=None).output == expected_json


def test_incompatible_persisted_tool_definition_is_rejected(durable_worker: 'InMemoryWorker') -> None:
    agent = Agent(TestModel(), name='removed', capabilities=[AzureDurableTaskDurability()])

    @agent.tool_plain
    def original() -> str:
        # The invalid persisted name must be rejected before this tool runs.
        return 'original'  # pragma: no cover

    with registered_agent(durable_worker, agent):
        run = schedule_agent(durable_worker, agent, 'Hi', deps=None)
        for _ in range(20):
            if not (durable_worker.activity_queue and durable_worker.activity_queue[0][1].endswith('.call_tool')):
                assert durable_worker.step()
        assert durable_worker.activity_queue and durable_worker.activity_queue[0][1].endswith('.call_tool')
        instance_id, name, task_id, encoded = durable_worker.activity_queue.popleft()
        assert encoded is not None
        payload = json.loads(encoded)
        payload['parameters']['name'] = 'removed'
        payload['parameters']['original_name'] = 'removed'
        payload['parameters']['tool_def']['name'] = 'removed'
        durable_worker.activity_queue.appendleft((instance_id, name, task_id, json.dumps(payload)))
        with pytest.raises(OrchestrationFailedError, match='is no longer available'):
            completed(durable_worker, run)


def test_replaced_activity_context_preserves_tool_kind_snapshot(durable_worker: 'InMemoryWorker') -> None:
    lookup_kind = ToolKind('azure_activity_context', 'lookup')
    names: list[str | None] = []
    agent = Agent(
        TestModel(custom_output_text='done'),
        name='context-copy',
        capabilities=[AzureDurableTaskDurability()],
    )

    @agent.tool(tool_kind=lookup_kind)
    async def lookup(ctx: RunContext[object]) -> str:
        copied = replace(ctx, tool_call_id='copied-call')
        assert copied is not ctx
        assert copied.tool_call_id == 'copied-call'
        assert ctx.tool_name_for_kind(lookup_kind) == 'lookup'
        names.append(copied.tool_name_for_kind(lookup_kind))
        assert copied.tool_name_for_kind('azure_activity_context.missing') is None
        return 'found'

    with registered_agent(durable_worker, agent):
        assert run_agent(durable_worker, agent, 'Hi', deps=None).output == 'done'
    assert names == ['lookup']
    assert 'context--copy__function_toolset__-x3C-agent-x3E-.call_tool' in durable_worker.activity_calls


@pytest.mark.parametrize('stage', ['envelope', 'parameters', 'dependencies'])
def test_invalid_activity_input_is_terminal(durable_worker: 'InMemoryWorker', stage: str) -> None:
    agent = Agent(
        TestModel(),
        deps_type=str,
        name='invalid-wire',
        capabilities=[
            AzureDurableTaskDurability(
                tool_options=task.RetryPolicy(first_retry_interval=timedelta(seconds=1), max_number_of_attempts=2)
            )
        ],
    )
    with registered_agent(durable_worker, agent):
        run = schedule_agent(durable_worker, agent, 'Hi', deps='valid')
        assert durable_worker.step()
        instance_id, name, task_id, encoded = durable_worker.activity_queue.popleft()
        assert encoded is not None
        payload = json.loads(encoded)
        if stage == 'envelope':
            payload = {}
        elif stage == 'parameters':
            payload['parameters'] = None
        else:
            payload['deps_input'] = {'not': 'a string'}
        durable_worker.activity_queue.append((instance_id, name, task_id, json.dumps(payload)))
        with pytest.raises(OrchestrationFailedError, match='Durable Task serialization failed'):
            completed(durable_worker, run)
    assert durable_worker.timers == []
    assert durable_worker.activity_calls == ['invalid--wire__model.request']


@pytest.mark.parametrize('kind', ['function', 'mcp'])
@pytest.mark.parametrize('cancel', [False, True])
def test_activity_toolset_scope_closes_after_failure_or_cancellation(
    durable_worker: 'InMemoryWorker', kind: str, cancel: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    lifetimes: list[str] = []

    def fail() -> None:
        assert lifetimes[-1] == 'enter'
        if cancel:
            raise asyncio.CancelledError('cancel tool')
        raise RuntimeError('failed tool')

    toolset: AbstractToolset[object]
    if kind == 'function':

        class Functions(FunctionToolset[object]):
            async def __aenter__(self) -> Self:
                lifetimes.append('enter')
                return await super().__aenter__()

            async def __aexit__(self, *args: Any) -> None:
                try:
                    await super().__aexit__(*args)
                finally:
                    lifetimes.append('exit')

        toolset = Functions([fail], id='tools')
    else:
        with try_import() as mcp_imports:
            from fastmcp import FastMCP

            from pydantic_ai.mcp import MCPToolset
        if not mcp_imports():
            # Optional-extra probes can skip here; all-extras coverage does not.
            pytest.skip('mcp not installed')  # pragma: lax no cover

        server: FastMCP[None] = FastMCP()
        server.tool(fail)

        class MCP(MCPToolset[object]):
            async def __aenter__(self) -> Self:
                entered = await super().__aenter__()
                lifetimes.append('enter')
                return entered

            async def __aexit__(self, *args: Any) -> bool | None:
                try:
                    return await super().__aexit__(*args)
                finally:
                    lifetimes.append('exit')

            async def call_tool(
                self, name: str, tool_args: dict[str, Any], ctx: RunContext[object], tool: ToolsetTool[object]
            ) -> Any:
                fail()

        toolset = MCP(server, id='tools')

    agent = Agent(TestModel(), name='lifetimes', toolsets=[toolset], capabilities=[AzureDurableTaskDurability()])
    activity_turn = durable_worker.activity_turn

    def checked_activity_turn(instance_id: str, name: str, task_id: int, encoded: str | None) -> None:
        activity_turn(instance_id, name, task_id, encoded)
        assert lifetimes.count('enter') == lifetimes.count('exit')

    monkeypatch.setattr(durable_worker, 'activity_turn', checked_activity_turn)
    with registered_agent(durable_worker, agent):
        with pytest.raises(OrchestrationFailedError) as error:
            run_agent(durable_worker, agent, 'Hi', deps=None)
    if not cancel:
        assert 'failed tool' in str(error.value)
    assert 'enter' in lifetimes


@pytest.mark.parametrize('kind', ['collision', 'missing-format', 'codec-failure', 'non-utf8'])
def test_activity_result_wire_contract(durable_worker: 'InMemoryWorker', kind: str) -> None:
    lookalike: JsonValue = {
        'format': 'pydantic-ai-durabletask-result-v1',
        'value': 'user data',
        'error': 'not a failure',
    }
    returned: list[object] = []

    class Producer(AbstractCapability[object]):
        id = 'producer'

        async def before_run(self, ctx: RunContext[object]) -> None:
            returned.append(await self.produce(ctx))

        @durable_operation('produce')
        async def produce(self, ctx: RunContext[object]) -> object:
            if kind == 'codec-failure':
                return object()
            if kind == 'non-utf8':
                return b'\xff'
            return lookalike

    agent = Agent(TestModel(), name='wire', capabilities=[Producer(), AzureDurableTaskDurability()])
    with registered_agent(durable_worker, agent):
        run = schedule_agent(durable_worker, agent, 'Hi', deps=None)
        if kind == 'collision':
            completed(durable_worker, run)
            # A value shaped like the result envelope comes back as the value, not as an error.
            assert returned and all(value == lookalike for value in returned)
            return
        if kind == 'missing-format':
            assert durable_worker.step()  # Schedule the capability operation.
            assert durable_worker.step()  # Run it.
            event = durable_worker.instances[run].new_events[0]
            recorded = json.loads(event.taskCompleted.result.value)
            del recorded['format']
            event.taskCompleted.result.value = json.dumps(recorded)
        with pytest.raises(
            OrchestrationFailedError,
            match='Field required' if kind == 'missing-format' else 'Durable Task serialization failed',
        ):
            completed(durable_worker, run)


def test_model_compaction_restores_the_model(durable_worker: 'InMemoryWorker') -> None:
    class CompactModel(TestModel):
        async def compact_messages(
            self, request_context: ModelRequestContext, *, instructions: str | None = None
        ) -> ModelResponse:
            assert request_context.model is self
            assert request_context.model_settings == {'temperature': 0.2}
            assert instructions == 'Keep decisions'
            return ModelResponse(parts=[TextPart('compacted')])

    model = CompactModel()
    agent = Agent(model, name='compact', capabilities=[AzureDurableTaskDurability()])
    capability = AzureDurableTaskDurability.from_agent(agent)
    assert capability is not None

    def orchestrator(context: task.OrchestrationContext, payload: object) -> Generator[task.Task[object], object, bool]:
        async def body() -> bool:
            request = ModelRequestContext(
                model=model,
                messages=[],
                model_settings={'temperature': 0.2},
                model_request_parameters=ModelRequestParameters(),
            )

            async def handler(context: ModelRequestContext) -> ModelResponse:
                return await context.model.compact_messages(context, instructions='Keep decisions')

            result = await capability.wrap_model_request(
                RunContext(deps=None, model=model, usage=RunUsage()), request_context=request, handler=handler
            )
            return result.parts == [TextPart('compacted')]

        return (yield from run_durable(context, body))

    with registered_agent(durable_worker, agent):
        durable_worker.add_orchestrator(orchestrator)
        instance_id = durable_worker.schedule(orchestrator)
        state = durable_worker.wait(instance_id)
    state.raise_if_failed()
    assert state.get_output() is True
    assert durable_worker.activity_calls == ['compact__model.compact_messages']


@pytest.mark.parametrize('restore', [True, False])
def test_workspace_is_reconstructed_in_activities(durable_worker: 'InMemoryWorker', restore: bool) -> None:
    provider = InMemoryProvider()
    durability = AzureDurableTaskDurability[object]()

    class Workspaces(AbstractCapability[object]):
        def get_workspace(self, ctx: RunContext[object], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
            return provider.backend(ref) if ref is None or restore or durability.in_durable_context else None

        async def before_run(self, ctx: RunContext[object]) -> None:
            await ctx.workspace.write_text('hook.txt', 'written in hook')

    agent = Agent(
        TestModel(custom_output_text='done'),
        name='workspace',
        capabilities=[Workspaces(), durability],
    )

    @agent.tool
    async def read(ctx: RunContext[object]) -> str:
        assert await ctx.workspace.read_text('hook.txt') == 'written in hook'
        return 'read in activity'

    with registered_agent(durable_worker, agent):
        run = schedule_agent(durable_worker, agent, 'Hi', deps=None)
        if not restore:
            with pytest.raises(OrchestrationFailedError, match='No capability can supply the workspace'):
                completed(durable_worker, run)
            return
        assert completed(durable_worker, run) == 'done'
    assert 'workspace__capability__workspace.call' in durable_worker.activity_calls
    assert len(provider.environments) == 1


def test_mcp_discovery_instructions_and_calls(durable_worker: 'InMemoryWorker') -> None:
    with try_import() as mcp_imports:
        from fastmcp import FastMCP

        from pydantic_ai.mcp import MCPToolset
    if not mcp_imports():
        # Optional-extra probes can skip here; all-extras coverage does not.
        pytest.skip('mcp not installed')  # pragma: lax no cover

    server: FastMCP[None] = FastMCP(name='calc', instructions='Add numbers.')
    calls: list[int] = []

    @server.tool
    def add(a: int, b: int) -> int:
        calls.append(a + b)
        return a + b

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('add', {'a': 2, 'b': 3})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model),
        name='mcp',
        toolsets=[MCPToolset[object](server, id='calc', include_instructions=True)],
        capabilities=[AzureDurableTaskDurability()],
    )
    with registered_agent(durable_worker, agent):
        assert run_agent(durable_worker, agent, 'Hi', deps=None).output == 'done'
    assert calls == [5]
    assert durable_worker.activity_calls == [
        'mcp__mcp_server__calc.get_tools',
        'mcp__mcp_server__calc.get_instructions',
        'mcp__model.request',
        'mcp__mcp_server__calc.call_tool',
        'mcp__mcp_server__calc.get_instructions',
        'mcp__model.request',
    ]


def test_mcp_app_tool_input_crosses_into_its_activity(durable_worker: 'InMemoryWorker') -> None:
    with try_import() as mcp_imports:
        from tests.durable_exec.mcp_app_scenario import mcp_app_model, mcp_app_toolset
    if not mcp_imports():
        # Optional-extra probes can skip here; all-extras coverage does not.
        pytest.skip('mcp not installed')  # pragma: lax no cover

    agent = Agent(
        mcp_app_model(), name='mcp_app', toolsets=[mcp_app_toolset()], capabilities=[AzureDurableTaskDurability()]
    )
    with registered_agent(durable_worker, agent):
        assert run_agent(durable_worker, agent, 'Hi', deps=None).output == "{'city': 'a'}"
    assert 'mcp_app__mcp_server__app.call_tool' in durable_worker.activity_calls


async def test_model_request_transport_carries_the_attempt() -> None:
    """The activity gets the attempt at the request step, which its stream events record as their origin's.

    Not a worker test: the attempt only goes above 1 once a fallback or retry capability moves on, and this pins
    the wire field it travels in.
    """
    from pydantic_ai.durable_exec import ModelRequestParams
    from pydantic_ai.messages import ModelRequest

    agent = Agent(TestModel(), name='attempt-transport', capabilities=[AzureDurableTaskDurability()])
    capability = AzureDurableTaskDurability.from_agent(agent)
    assert capability is not None
    transport = capability.get_durable_operation_backend().parameter_transports.model_request(ModelResponse)
    params = ModelRequestParams(
        None,
        messages=[ModelRequest.user_text_prompt('hi')],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
        run_context=RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run', run_step=1),
        attempt=3,
    )
    async with capability._activity_scope(None):  # pyright: ignore[reportPrivateUsage]
        assert transport.load(transport.dump(params), runtime=None).attempt == 3


async def test_model_request_transport_carries_mcp_telemetry_redaction_fields() -> None:
    """The activity redacts a URL-derived MCP identity on the model unit's span, as in-process runs do."""
    identity = 'mcp.example.test'
    agent = Agent(TestModel(), name='telemetry-transport', capabilities=[AzureDurableTaskDurability()])
    capability = AzureDurableTaskDurability.from_agent(agent)
    assert capability is not None
    transports = capability.get_durable_operation_backend().parameter_transports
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

    async with capability._activity_scope(None):  # pyright: ignore[reportPrivateUsage]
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
        payload_adapter = TypeAdapter(dict[str, JsonValue])
        old_payload = payload_adapter.validate_python(request_transport.dump(params))
        parameters_payload = payload_adapter.validate_python(old_payload['parameters'])
        del parameters_payload['telemetry_content_capability_ids']
        old = request_transport.load(
            {**old_payload, 'parameters': parameters_payload}, runtime=None
        ).model_request_parameters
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
            compact_transport.load(
                compact_transport.dump(compact), runtime=None
            ).request_context.model_request_parameters
        )


async def test_only_dynamic_tool_call_activity_inputs_carry_the_discovered_fingerprint() -> None:
    """A function tool call's activity input has no `discovered_fingerprint` key, so it's what it was before.

    A dynamic tool call's input recorded before the key existed decodes with no fingerprint, which runs the call
    unchecked, as it did then.
    """
    from pydantic_ai.durable_exec import DynamicToolsetCallToolParams, ToolsetCallToolParams
    from pydantic_ai.toolsets import DynamicToolset

    def double(x: int) -> int:
        return x * 2  # pragma: no cover

    agent = Agent(TestModel(), name='fingerprint-transport', capabilities=[AzureDurableTaskDurability()])
    capability = AzureDurableTaskDurability.from_agent(agent)
    assert capability is not None
    transports = capability.get_durable_operation_backend().parameter_transports
    toolset = FunctionToolset[object]([double], id='tools')
    ctx = RunContext[object](deps=None, model=TestModel(), usage=RunUsage(), run_id='run', run_step=1)
    tool = (await toolset.get_tools(ctx))['double']

    function_input = transports.function_call(toolset).dump(
        ToolsetCallToolParams('double', tool_args={'x': 1}, ctx=ctx, tool=tool)
    )
    assert isinstance(function_input, dict) and isinstance(function_input['parameters'], dict)
    assert 'discovered_fingerprint' not in function_input['parameters']

    async with capability._activity_scope(None):  # pyright: ignore[reportPrivateUsage]
        dynamic_transport = transports.dynamic_call(DynamicToolset[object](lambda ctx: toolset, id='dynamic'))
        dynamic_input = dynamic_transport.dump(
            DynamicToolsetCallToolParams(
                'double', tool_args={'x': 1}, ctx=ctx, tool_def=tool.tool_def, discovered_fingerprint='fingerprint'
            )
        )
        assert dynamic_transport.load(dynamic_input, runtime=None).discovered_fingerprint == 'fingerprint'

        assert isinstance(dynamic_input, dict) and isinstance(dynamic_input['parameters'], dict)
        del dynamic_input['parameters']['discovered_fingerprint']
        assert dynamic_transport.load(dynamic_input, runtime=None).discovered_fingerprint is None


async def test_capability_operation_activity_input_from_2_82_decodes_without_the_history_processed_flag() -> None:
    """An activity input dispatched by 2.82.0 carries a `_history_processed` flag, which never reaches the run context.

    Not a VCR test: the claim is about decoding an activity input, which only a 2.82.0 worker or a hand-built one
    carries, and no provider request is involved.
    """
    from pydantic_ai.durable_exec import CapabilityOperationParams

    class BeforeModelRequest(AbstractCapability[object]):
        id = 'before'

        @durable_operation('before_model_request')
        async def before_model_request(  # pragma: no cover - only its declaration is used
            self, ctx: RunContext[object], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            return request_context

    agent = Agent(
        TestModel(),
        name='history-processed-transport',
        capabilities=[BeforeModelRequest(), AzureDurableTaskDurability()],
    )
    capability = AzureDurableTaskDurability.from_agent(agent)
    assert capability is not None
    declaration = capability._capability_declarations[('before', 'before_model_request')]  # pyright: ignore[reportPrivateUsage]
    transport = capability.get_durable_operation_backend().parameter_transports.capability_operation(declaration)
    ctx = RunContext[object](deps=None, model=TestModel(), usage=RunUsage(), run_id='run', run_step=1)

    async with capability._activity_scope(None):  # pyright: ignore[reportPrivateUsage]
        activity_input: JsonValue = transport.dump(CapabilityOperationParams(ctx, arguments={}, model_id='test'))
        assert isinstance(activity_input, dict)
        parameters = activity_input['parameters']
        assert isinstance(parameters, dict)
        wrapper = parameters['context']
        assert isinstance(wrapper, dict)
        context = wrapper['context']
        assert isinstance(context, dict)
        assert '_history_processed' not in context
        context['_history_processed'] = True

        params = transport.load(activity_input, runtime=None)

    assert (params.run_context.run_id, params.run_context.run_step, params.model_id) == ('run', 1, 'test')
    assert not hasattr(params.run_context, '_history_processed')
    assert not params.history_processed


@pytest.mark.parametrize('compact', [False, True])
@pytest.mark.parametrize('rebuilt', [False, True])
@pytest.mark.parametrize('content_ids', [False, True])
async def test_azure_model_request_payload_matches_the_one_main_records(
    content_ids: bool, rebuilt: bool, compact: bool
):
    """A run without content ids sends what `main` sends, so a payload it dumped means the same here.

    Not a VCR test: it pins the task input, which no run shows.
    """
    model = TestModel()
    ctx = RunContext(deps=None, model=model, usage=RunUsage(), run_id='run', run_step=1)
    parameters = run_params(content_ids, rebuilt)
    messages: list[ModelMessage] = [ModelRequest.user_text_prompt('hi')]
    agent = Agent(model, name='wire', capabilities=[AzureDurableTaskDurability()])
    capability = AzureDurableTaskDurability.from_agent(agent)
    assert capability is not None
    transports = capability.get_durable_operation_backend().parameter_transports
    async with capability._activity_scope(None):  # pyright: ignore[reportPrivateUsage]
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
    adapter = TypeAdapter(dict[str, JsonValue])
    wire = adapter.validate_python(adapter.validate_python(payload)['parameters'])

    # The wire keys and trace-only values `main` sends for the same run.
    keys = {
        'attempt',
        'context',
        'instructions',
        'messages',
        'model_id',
        'model_request_parameters',
        'model_settings',
        'streaming',
        'telemetry_mcp_url_ids',
        'telemetry_mcp_url_tool_names',
        'telemetry_mcp_url_toolset_ids',
    }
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
