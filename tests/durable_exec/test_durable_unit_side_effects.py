"""What a durable unit enqueues and emits travels in its recorded result, so a replay re-applies it (#7971).

The engine here journals each unit's JSON payload by name and position, and a run that finds a unit in the
journal returns the recorded payload without running the unit's body, as DBOS recovery, a Prefect cache hit
or a Temporal replay does.
"""

from __future__ import annotations

import asyncio
import copy
import pickle
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any, cast

import anyio
import pytest
from pydantic_core import PydanticSerializationError

from pydantic_ai import Agent, AgentRunResultEvent, AgentStreamEvent, RunContext, Tool
from pydantic_ai._compaction_requests import CompactionRequests, RequestedCompaction
from pydantic_ai._enqueue import EnqueueGuard, UnitSideEffects, recorded_unit_side_effects, recording_unit_side_effects
from pydantic_ai.capabilities import AbstractCapability, Hooks, durable_operation
from pydantic_ai.capabilities.abstract import RawToolArgs, ValidatedToolArgs, WrapToolValidateHandler
from pydantic_ai.durable_exec import DurabilityEngineSpec, DurableRunContext
from pydantic_ai.durable_exec._base import BaseDurabilityCapability
from pydantic_ai.durable_exec._codec import (
    JSON_CODEC,
    _JsonCodec,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.durable_exec._operation import DurableOperationId, OperationConfigRole
from pydantic_ai.durable_exec._operation_backend import CallableOperationBackend
from pydantic_ai.durable_exec._operation_names import JournalOperationNamer
from pydantic_ai.durable_exec._toolset import (
    FAILED_UNIT_SIDE_EFFECTS_KEY,
    CallToolResult,
    ToolConfig,
    apply_unit_side_effects,
    carrying_unit_side_effects,
    record_child_workflow_usage,
    record_tool_call_result,
    tool_call_side_effects,
    tool_call_usage_delta,
    unwrap_tool_call_result,
    wrap_tool_call_result,
)
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import (
    CapabilityEvent,
    CapabilityPart,
    CapabilitySource,
    CustomEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    StatePart,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, DynamicToolset, FunctionToolset
from pydantic_ai.usage import RunUsage

from .._inline_snapshot import snapshot
from .._timeouts import READINESS_WAIT_TIMEOUT
from ..unbuildable_event import UNBUILDABLE_EVENT_WARNING, unbuildable_event_registered


@dataclass(kw_only=True)
class SyncProgress(CustomEvent, name='durable_unit_sync_progress'):
    done: int
    total: int


class _Config:
    def base(self, role: OperationConfigRole, operation_id: DurableOperationId) -> ToolConfig:
        return {}

    def for_tool(
        self, role: OperationConfigRole, operation_id: DurableOperationId, tool: object | None, tool_name: str
    ) -> ToolConfig:
        return {}


class _JournalBackend(CallableOperationBackend[ToolConfig]):
    def __init__(self, durability: JournalDurability) -> None:
        super().__init__(namer=JournalOperationNamer(durability.name), config=_Config())
        self._durability = durability

    async def execute(
        self,
        *,
        operation_id: DurableOperationId,
        name: str,
        body: Callable[[], Awaitable[object]],
        cache_key: tuple[object, ...],
        config: object,
    ) -> object:
        journal = self._durability.journal
        position = self._durability.positions.get(name, 0)
        self._durability.positions[name] = position + 1
        if (name, position) not in journal:
            # A deep copy stands in for persisting the payload: nothing the run holds can leak into the journal.
            journal[(name, position)] = copy.deepcopy(await body())
        return copy.deepcopy(journal[(name, position)])


class JournalDurability(BaseDurabilityCapability[Any]):
    engine_spec = DurabilityEngineSpec(
        engine_name='journal',
        durable_unit_noun='unit',
        durable_container_noun='journal',
        codec=JSON_CODEC,
    )

    # The body's error is raised here, and a failed unit isn't journaled, so a replay runs it again.
    _delivers_failed_unit_side_effects = True

    def __init__(self, journal: dict[tuple[str, int], object]) -> None:
        super().__init__()
        self.journal = journal
        self.positions: dict[str, int] = {}

    @property
    def in_durable_context(self) -> bool:
        return True

    def get_durable_operation_backend(self) -> CallableOperationBackend[ToolConfig]:
        return _JournalBackend(self)


@dataclass
class _SyncAgent:
    agent: Agent[None, str]
    tool_runs: list[int]
    requests: list[list[ModelMessage]]


def _sync_agent(journal: dict[tuple[str, int], object], *, crash_on_second_request: bool = False) -> _SyncAgent:
    tool_runs: list[int] = []
    requests: list[list[ModelMessage]] = []

    async def stream_model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        requests.append(messages)
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='sync_files', json_args='{"count": 2}', tool_call_id='call-1')}
            return
        if crash_on_second_request:
            raise RuntimeError('worker crashed')
        yield 'summarized'

    agent = Agent(
        FunctionModel(stream_function=stream_model),
        name='sync',
        deps_type=type(None),
        capabilities=[JournalDurability(journal)],
    )

    @agent.tool
    async def sync_files(ctx: RunContext[None], count: int) -> str:
        tool_runs.append(count)
        await ctx.emit(SyncProgress(done=count, total=count))
        ctx.enqueue('Sync finished. Summarize the diff for the user.')
        return 'synced'

    return _SyncAgent(agent, tool_runs, requests)


async def _run(agent: Agent[None, str]) -> tuple[list[ModelMessage], list[AgentStreamEvent]]:
    events: list[AgentStreamEvent] = []
    messages: list[ModelMessage] = []
    async with agent.run_stream_events('Sync the repo') as stream:
        async for event in stream:
            if isinstance(event, AgentRunResultEvent):
                messages = event.result.all_messages()
            else:
                events.append(event)
    return messages, events


def _shape(messages: list[ModelMessage]) -> list[list[tuple[str, object]]]:
    """Each message's parts as (kind, content), leaving out what differs between runs (timestamps, run IDs)."""
    shape: list[list[tuple[str, object]]] = []
    for message in messages:
        if isinstance(message, ModelRequest):
            shape.append(
                [
                    (part.part_kind, part.content if isinstance(part, UserPromptPart | ToolReturnPart) else None)
                    for part in message.parts
                ]
            )
        else:
            shape.append(
                [(part.part_kind, part.content if isinstance(part, TextPart) else None) for part in message.parts]
            )
    return shape


def _event_shape(events: list[AgentStreamEvent]) -> list[object]:
    return [
        (event.done, event.total, event.tool_call_id) if isinstance(event, SyncProgress) else event.event_kind
        for event in events
    ]


async def test_replay_applies_recorded_enqueue_and_emit_like_the_first_run():
    journal: dict[tuple[str, int], object] = {}

    first = _sync_agent(journal)
    first_messages, first_events = await _run(first.agent)

    assert first.tool_runs == [2]
    # The enqueued message goes right after the tool's result, in the request the model answers.
    assert _shape(first_messages) == [
        [('user-prompt', 'Sync the repo')],
        [('tool-call', None)],
        [('tool-return', 'synced'), ('user-prompt', 'Sync finished. Summarize the diff for the user.')],
        [('text', 'summarized')],
    ]
    # The event is attributed to the tool call, and reaches the stream once, before the tool's result: live, as the
    # body ran here, and not again from the recorded result.
    assert _event_shape(first_events).count((2, 2, 'call-1')) == 1
    progress_at = _event_shape(first_events).index((2, 2, 'call-1'))
    result_at = next(i for i, event in enumerate(first_events) if isinstance(event, FunctionToolResultEvent))
    assert progress_at < result_at

    # The recorded tool result carries both.
    [tool_payload] = [payload for (name, _), payload in journal.items() if 'call_tool' in name]
    recorded = JSON_CODEC.load(CallToolResult, tool_payload)
    assert recorded.side_effects is not None
    assert [type(event) for event in recorded.side_effects.emitted] == [SyncProgress]
    assert len(recorded.side_effects.enqueued) == 1

    replay = _sync_agent(journal)
    replay_messages, replay_events = await _run(replay.agent)

    # Nothing ran again, and the run saw the same messages and events.
    assert replay.tool_runs == []
    assert replay.requests == []
    assert _shape(replay_messages) == _shape(first_messages)
    assert _event_shape(replay_events) == _event_shape(first_events)


async def test_unit_body_running_in_process_delivers_events_live_on_the_first_run():
    """A unit body the engine runs in the run's process, like a DBOS step, delivers its events while it runs.

    The tool waits for the stream's consumer to have seen its event before it returns, so a run that held the
    event back until the unit completed would never finish. A replay emits the recorded event, once.
    """
    journal: dict[tuple[str, int], object] = {}
    seen_live = asyncio.Event()
    tool_runs: list[str] = []

    def build() -> Agent[None, str]:
        agent = Agent(TestModel(), name='live', deps_type=type(None), capabilities=[JournalDurability(journal)])

        @agent.tool
        async def report(ctx: RunContext[None]) -> str:
            tool_runs.append('report')
            await ctx.emit(SyncProgress(done=1, total=1))
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await seen_live.wait()
            return 'reported'

        return agent

    async def run(agent: Agent[None, str]) -> list[AgentStreamEvent]:
        events: list[AgentStreamEvent] = []
        async with agent.run_stream_events('Report') as stream:
            async for event in stream:
                if isinstance(event, SyncProgress):
                    seen_live.set()
                if not isinstance(event, AgentRunResultEvent):
                    events.append(event)
        return events

    first = await run(build())
    replayed = await run(build())

    assert tool_runs == ['report']
    assert [event for event in first if isinstance(event, SyncProgress)] == [
        SyncProgress(done=1, total=1, tool_call_id='pyd_ai_tool_call_id__report', tool_name='report')
    ]
    assert _event_shape(replayed) == _event_shape(first)


async def test_recovery_after_a_crash_keeps_the_enqueued_message_exactly_once():
    journal: dict[tuple[str, int], object] = {}

    crashed = _sync_agent(journal, crash_on_second_request=True)
    with pytest.raises(RuntimeError, match='worker crashed'):
        await _run(crashed.agent)
    assert crashed.tool_runs == [2]

    recovered = _sync_agent(journal)
    messages, events = await _run(recovered.agent)

    # The tool's unit was recorded before the crash, so recovery replays it instead of running it again.
    assert recovered.tool_runs == []
    [request] = recovered.requests
    sent = [part.content for message in request for part in message.parts if isinstance(part, UserPromptPart)]
    assert sent == ['Sync the repo', 'Sync finished. Summarize the diff for the user.']
    assert _shape(messages)[2] == [
        ('tool-return', 'synced'),
        ('user-prompt', 'Sync finished. Summarize the diff for the user.'),
    ]
    assert _event_shape(events).count((2, 2, 'call-1')) == 1


async def test_tool_that_enqueues_then_asks_for_a_retry_delivers_its_message_on_first_run_and_replay():
    """The unit's recorded result carries the message along with the retry, so neither run drops or repeats it."""
    journal: dict[tuple[str, int], object] = {}
    tool_runs: list[str] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('check_lockfile', {}, tool_call_id='call-1')])
        return ModelResponse(parts=[TextPart('checked')])

    def build(*durability: JournalDurability) -> Agent[None, str]:
        agent = Agent(FunctionModel(model), name='retry', deps_type=type(None), capabilities=[*durability])

        @agent.tool
        async def check_lockfile(ctx: RunContext[None]) -> str:
            tool_runs.append('check_lockfile')
            ctx.enqueue('The lockfile is stale.')
            raise ModelRetry('Regenerate the lockfile first.')

        return agent

    plain = await build().run('Check the lockfile')
    first = await build(JournalDurability(journal)).run('Check the lockfile')
    assert tool_runs == ['check_lockfile', 'check_lockfile']
    replayed = await build(JournalDurability(journal)).run('Check the lockfile')

    # The body ran once durably; the replay delivered the message from the recorded result, as in a plain run.
    assert tool_runs == ['check_lockfile', 'check_lockfile']
    assert _shape(plain.all_messages()) == [
        [('user-prompt', 'Check the lockfile')],
        [('tool-call', None)],
        [('tool-return', 'Regenerate the lockfile first.'), ('user-prompt', 'The lockfile is stale.')],
        [('text', 'checked')],
    ]
    assert _shape(first.all_messages()) == _shape(plain.all_messages())
    assert _shape(replayed.all_messages()) == _shape(plain.all_messages())


async def _recovered(
    ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs, error: Exception
) -> str:
    return f'Recovered from {type(error).__name__}.'


async def test_tool_that_enqueues_then_raises_delivers_its_message_when_the_run_recovers():
    """A tool that raises after it enqueued and emitted leaves both, as in a plain run, when a hook recovers the error.

    The engine records no result for a unit whose body raised, so the error carries them to the container (#19681).
    The body ran in the run's process, so its event was delivered live, and isn't emitted again.
    Not a VCR test: it compares the history a `FunctionModel` run records with and without the journaling engine.
    """
    journal: dict[tuple[str, int], object] = {}
    tool_runs: list[str] = []

    async def stream_model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='look_up', json_args='{}', tool_call_id='call-1')}
            return
        yield 'looked up'

    def build(*durability: JournalDurability) -> Agent[None, str]:
        agent = Agent(
            FunctionModel(stream_function=stream_model),
            name='enqueue_then_raise',
            deps_type=type(None),
            capabilities=[Hooks[None](tool_execute_error=_recovered), *durability],
        )

        @agent.tool
        async def look_up(ctx: RunContext[None]) -> str:
            tool_runs.append('look_up')
            await ctx.emit(SyncProgress(done=1, total=1))
            ctx.enqueue('The lookup service is flaky today.')
            raise RuntimeError('lookup failed')

        return agent

    plain_messages, _ = await _run(build())
    first_messages, first_events = await _run(build(JournalDurability(journal)))

    assert _shape(plain_messages) == [
        [('user-prompt', 'Sync the repo')],
        [('tool-call', None)],
        [('tool-return', 'Recovered from RuntimeError.'), ('user-prompt', 'The lookup service is flaky today.')],
        [('text', 'looked up')],
    ]
    assert _shape(first_messages) == _shape(plain_messages)
    assert _event_shape(first_events).count((1, 1, 'call-1')) == 1
    # Nothing was recorded for the failed unit, so a replay runs the tool again, and delivers the same.
    assert not [name for name, _ in journal if 'call_tool' in name]
    replay_messages, _ = await _run(build(JournalDurability(journal)))
    assert tool_runs == ['look_up', 'look_up', 'look_up']
    assert _shape(replay_messages) == _shape(plain_messages)


@dataclass
class _RecoverValidation(AbstractCapability[Any]):
    """Turns an unexpected error from a tool's argument validation into the arguments it was given."""

    async def wrap_tool_validate(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
        handler: WrapToolValidateHandler,
    ) -> ValidatedToolArgs:
        try:
            return await handler(args)
        except RuntimeError:
            return {'count': 0}


@pytest.mark.parametrize('kind', ['function', 'dynamic'])
async def test_args_validator_that_enqueues_then_raises_delivers_its_message_when_the_run_recovers(kind: str):
    """A validator that raises after it enqueued leaves its message, as in a plain run, when a hook recovers (#19681).

    Not a VCR test: it compares the history a `FunctionModel` run records with and without the journaling engine.
    """

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('sync_files', {'count': 2}, tool_call_id='call-1')])
        return ModelResponse(parts=[TextPart('summarized')])

    async def check_count(ctx: RunContext[None], count: int) -> None:
        ctx.enqueue('The file index is stale.')
        raise RuntimeError('index lookup failed')

    async def sync_files(ctx: RunContext[None], count: int) -> str:
        return f'synced {count}'

    def build(*durability: JournalDurability) -> Agent[None, str]:
        tool = Tool(sync_files, args_validator=check_count)
        toolset: AbstractToolset[None] = FunctionToolset([tool], id='validate_then_raise')
        if kind == 'dynamic':
            toolset = DynamicToolset(lambda ctx: FunctionToolset([tool]), id='validate_then_raise_dynamic')
        return Agent(
            FunctionModel(model),
            name=f'validate_then_raise_{kind}',
            deps_type=type(None),
            toolsets=[toolset],
            capabilities=[_RecoverValidation(), *durability],
        )

    plain = await build().run('Sync the repo')
    durable = await build(JournalDurability({})).run('Sync the repo')

    prompts = [part[1] for message in _shape(plain.all_messages()) for part in message if part[0] == 'user-prompt']
    assert prompts == ['Sync the repo', 'The file index is stale.']
    assert _shape(durable.all_messages()) == _shape(plain.all_messages())


class _ForgetfulJournal(JournalDurability):
    """An engine whose recorded failure wouldn't keep the error's attributes, so it doesn't deliver them at all."""

    _delivers_failed_unit_side_effects = False


async def test_an_engine_that_doesnt_deliver_failed_side_effects_drops_them():
    """A recovery would raise the recorded error without them, so the first run doesn't deliver them either.

    Not a VCR test: it reads the history a `FunctionModel` run records.
    """

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('look_up', {}, tool_call_id='call-1')])
        return ModelResponse(parts=[TextPart('looked up')])

    agent = Agent(
        FunctionModel(model),
        name='forgetful',
        deps_type=type(None),
        capabilities=[Hooks[None](tool_execute_error=_recovered), _ForgetfulJournal({})],
    )

    @agent.tool
    async def look_up(ctx: RunContext[None]) -> str:
        ctx.enqueue('The lookup service is flaky today.')
        raise RuntimeError('lookup failed')

    result = await agent.run('Look it up')
    assert _shape(result.all_messages())[2] == [('tool-return', 'Recovered from RuntimeError.')]


class _StatusCheck(AbstractCapability[Any]):
    """Checks a status from its durable operation, which raises after enqueueing; `before_run` recovers."""

    id = 'status_check'

    @durable_operation('check_status')
    async def check_status(self, ctx: RunContext[Any]) -> None:
        ctx.enqueue('The status page is unreachable.')
        raise RuntimeError('status check failed')

    async def before_run(self, ctx: RunContext[Any]) -> None:
        try:
            await self.check_status(ctx)
        except RuntimeError:
            pass


async def test_durable_operation_that_enqueues_then_raises_delivers_its_message_when_the_caller_recovers():
    """A durable operation's error carries what it enqueued too, so a hook that catches it leaves its message (#19681).

    Not a VCR test: it compares the history a `FunctionModel` run records with and without the journaling engine.
    """
    journal: dict[tuple[str, int], object] = {}

    def build(*durability: JournalDurability) -> Agent[None, str]:
        return Agent(
            FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('ok')])),
            name='status',
            capabilities=[_StatusCheck(), *durability],
        )

    plain = await build().run('Check it')
    durable = await build(JournalDurability(journal)).run('Check it')

    prompts = [part[1] for message in _shape(plain.all_messages()) for part in message if part[0] == 'user-prompt']
    assert prompts == ['Check it', 'The status page is unreachable.']
    assert _shape(durable.all_messages()) == _shape(plain.all_messages())


@pytest.mark.parametrize('forged', [False, True], ids=['plain', 'forged'])
async def test_tool_that_raises_without_enqueueing_carries_nothing_on_its_error(forged: bool):
    """Only a body that enqueued or emitted marks its error, so an error from any other unit reaches the run as is.

    A record the body put on the error or its cause by hand is dropped: only the unit's own reaches the container.
    Not a VCR test: it reads the error a `FunctionModel` run's hook receives.
    """

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('fail', {}, tool_call_id='call-1')])
        return ModelResponse(parts=[TextPart('done')])

    seen: list[Exception] = []

    async def record(
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> str:
        seen.append(error)
        return 'recovered'

    agent = Agent(
        FunctionModel(model),
        name='raise_only',
        deps_type=type(None),
        capabilities=[Hooks[None](tool_execute_error=record), JournalDurability({})],
    )

    cause = ValueError('upstream')
    if forged:
        setattr(cause, FAILED_UNIT_SIDE_EFFECTS_KEY, {'enqueued': [], 'emitted': []})

    @agent.tool_plain
    async def fail() -> str:
        raise RuntimeError('failed') from cause

    await agent.run('Go')
    [error] = seen
    assert error.__dict__ == {}
    assert cause.__dict__ == {}


@pytest.mark.parametrize(
    'dump_error',
    [PydanticSerializationError('Unable to serialize unknown type'), ValueError('Circular reference detected')],
    ids=['unserializable', 'circular'],
)
def test_error_with_side_effects_that_dont_dump_keeps_its_own_type(
    monkeypatch: pytest.MonkeyPatch, dump_error: Exception
):
    """A body's error stays the error it raised when what it emitted can't be dumped as JSON, without them.

    Not a VCR test: it calls the helper directly, with a dump that fails, as which values fail to dump, such as one
    that refers to itself or a field holding an arbitrary object, varies with the Pydantic version.
    """

    def failing_dump(tp: Any, value: Any) -> Any:
        raise dump_error

    monkeypatch.setattr(JSON_CODEC, 'dump', failing_dump)

    def fail() -> None:
        with carrying_unit_side_effects() as effects:
            effects.emitted.append(SyncProgress(done=1, total=1))
            raise RuntimeError('failed')

    with pytest.raises(RuntimeError, match='failed') as raised:
        fail()

    assert raised.value.__dict__ == {}


class _HouseStyleNote(AbstractCapability[Any]):
    id = 'house_style_note'

    def __init__(self, calls: list[int]) -> None:
        self.calls = calls

    @durable_operation('before_model_request')
    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.calls.append(len(request_context.messages))
        ctx.enqueue('Remember the house style.')
        return request_context


async def test_durable_model_request_hook_enqueue_is_recorded_and_replayed():
    journal: dict[tuple[str, int], object] = {}
    calls: list[int] = []

    def build(*durability: JournalDurability) -> Agent[None, str]:
        return Agent(
            FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('ok')])),
            name='hook',
            capabilities=[_HouseStyleNote(calls), *durability],
        )

    plain = await build().run('Write it')
    first = await build(JournalDurability(journal)).run('Write it')
    assert calls == [1, 1]
    replayed = await build(JournalDurability(journal)).run('Write it')

    # The durable hook ran once; its recorded result delivered the message on the replay too, as in a plain run.
    assert calls == [1, 1]
    assert _shape(plain.all_messages()) == [
        [('user-prompt', 'Write it')],
        [('user-prompt', 'Remember the house style.')],
        [('text', 'ok')],
    ]
    assert _shape(first.all_messages()) == _shape(plain.all_messages())
    assert _shape(replayed.all_messages()) == _shape(plain.all_messages())


def test_payload_without_side_effects_keeps_its_shape():
    """A result that carries nothing journals as it did before results could carry anything."""
    payload = {'result': 'synced', 'kind': 'tool_return'}

    recorded = JSON_CODEC.load(CallToolResult, payload)

    assert recorded.side_effects is None
    assert JSON_CODEC.dump(CallToolResult, recorded) == payload


def test_side_effects_recorded_without_compaction_fields_still_load():
    """Side effects an older release recorded, which have no compaction fields, load without any request.

    Not a VCR test: it loads a recorded payload directly, with no model exchange.
    """
    side_effects: dict[str, object] = {'enqueued': [], 'emitted': [], 'execution_id': 'recorded'}
    payload: dict[str, object] = {'result': 'synced', 'kind': 'tool_return', 'side_effects': side_effects}

    recorded = JSON_CODEC.load(CallToolResult, payload)

    assert recorded.side_effects is not None
    assert recorded.side_effects.compaction_requests == ()
    assert recorded.side_effects.compaction_deferred is None
    assert JSON_CODEC.dump(CallToolResult, recorded) == payload


@pytest.mark.parametrize(
    'returned',
    # The second item is deliberately not `UserContent`, which records the result as its raw-content variant.
    ['synced', ToolReturn('synced', content=[cast(Any, {'not': 'user content'})])],
    ids=['plain', 'raw_content'],
)
async def test_temporal_payload_converter_round_trips_side_effects(returned: str | ToolReturn):
    """Temporal serializes an activity's result without its type, and decodes it with the activity's result type."""
    temporal_converter = pytest.importorskip('temporalio.converter')
    from pydantic_ai.durable_exec.temporal import PydanticAIPayloadConverter

    converter = temporal_converter.DataConverter(payload_converter_class=PydanticAIPayloadConverter)
    ctx = RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        tool_call_id='call-1',
        tool_name='sync_files',
        pending_messages=EnqueueGuard('activity', 'workflow'),
        _event_stream_buffer=[],
    )

    async def sync_files() -> str | ToolReturn:
        ctx.enqueue('Sync finished.')
        await ctx.emit(SyncProgress(done=1, total=1))
        return returned

    result = await record_tool_call_result(sync_files())
    effects = tool_call_side_effects(result)
    assert effects is not None
    payloads = await converter.encode([result])

    [decoded] = await converter.decode(payloads, [CallToolResult])

    assert decoded.side_effects is not None
    assert unwrap_tool_call_result(decoded) == returned
    [pending] = decoded.side_effects.enqueued
    assert pending.enqueue_id == effects.enqueued[0].enqueue_id
    assert pending._tool_call == ('call-1', 0)
    assert decoded.side_effects.emitted == [
        SyncProgress(done=1, total=1, tool_call_id='call-1', tool_name='sync_files')
    ]


async def test_sub_agent_inside_a_carried_unit_keeps_its_own_events():
    """Only the unit's own context records: a sub-agent run inside the tool emits into its own stream, as before."""
    journal: dict[tuple[str, int], object] = {}
    sub_agent = Agent(TestModel(), name='sub', deps_type=type(None))

    @sub_agent.tool
    async def report(ctx: RunContext[None]) -> str:
        await ctx.emit(SyncProgress(done=1, total=1))
        return 'reported'

    sub_events: list[AgentStreamEvent] = []

    agent = Agent(TestModel(), name='parent', capabilities=[JournalDurability(journal)])

    @agent.tool_plain
    async def delegate() -> str:
        async with sub_agent.run_stream_events('Report') as stream:
            async for event in stream:
                if not isinstance(event, AgentRunResultEvent):
                    sub_events.append(event)
        return 'delegated'

    async with agent.run_stream_events('Delegate') as stream:
        parent_events = [event async for event in stream]

    assert [event.tool_name for event in sub_events if isinstance(event, SyncProgress)] == ['report']
    assert not any(isinstance(event, SyncProgress) for event in parent_events)
    [tool_payload] = [payload for (name, _), payload in journal.items() if 'call_tool' in name]
    assert JSON_CODEC.load(CallToolResult, tool_payload).side_effects is None


async def test_misattributed_event_is_refused_inside_the_unit():
    """`emit` checks the event against its emitter inside the unit, so a misuse fails the call, not a replay."""
    journal: dict[tuple[str, int], object] = {}
    agent = Agent(TestModel(), name='misuse', deps_type=type(None), capabilities=[JournalDurability(journal)])

    @agent.tool
    async def announce(ctx: RunContext[None]) -> str:
        await ctx.emit(_SyncCheckpoint())
        return 'announced'  # pragma: no cover

    with pytest.raises(UserError, match='Capability events belong to capabilities'):
        await agent.run('Announce')
    assert not any('call_tool' in name for name, _ in journal)


@dataclass(kw_only=True)
class _SyncCheckpoint(CapabilityEvent, namespace='durable_unit_side_effects', name='checkpoint'):
    pass


def test_guard_still_raises_where_no_result_carries_the_message():
    """A unit that doesn't carry side effects, such as one the user opened, keeps refusing them."""
    ctx = RunContext[None](
        deps=None, model=TestModel(), usage=RunUsage(), pending_messages=EnqueueGuard('unit', 'journal')
    )

    with pytest.raises(UserError, match=r'`ctx\.enqueue\(\)` is not supported inside a durable unit'):
        ctx.enqueue('later')
    # Changing a queued message stays refused inside a carrying unit too: it may not be the unit's own.
    with recording_unit_side_effects(), pytest.raises(UserError, match=r'`ctx\.dequeue\(\)` is not supported'):
        ctx.dequeue('some-id')


async def test_late_enqueue_after_the_unit_returned_raises_instead_of_being_dropped():
    """A task the tool body starts without awaiting it can't add to a result that's already recorded."""
    journal: dict[tuple[str, int], object] = {}
    unit_returned = asyncio.Event()
    late_tasks: list[asyncio.Future[None]] = []
    agent = Agent(TestModel(), name='late', deps_type=type(None), capabilities=[JournalDurability(journal)])

    async def enqueue_later(ctx: RunContext[None]) -> None:
        await unit_returned.wait()
        ctx.enqueue('too late')

    @agent.tool
    async def start_background(ctx: RunContext[None]) -> str:
        late_tasks.append(asyncio.ensure_future(enqueue_later(ctx)))
        return 'started'

    result = await agent.run('Start')
    unit_returned.set()

    with pytest.raises(UserError, match=r'`ctx\.enqueue\(\)` is not supported inside a durable unit'):
        await late_tasks[0]
    assert 'too late' not in str(result.all_messages())


async def test_late_emit_on_a_rebuilt_context_raises_instead_of_being_dropped():
    """A rebuilt context, like a Temporal activity's, refuses an event emitted after its unit's result was recorded."""
    serialized = DurableRunContext.serialize_run_context(
        RunContext[None](deps=None, model=TestModel(), usage=RunUsage(), tool_call_id='call-1', tool_name='sync')
    )
    ctx = DurableRunContext.restore(serialized, deps=None, agent=None, engine_spec=JournalDurability.engine_spec)
    unit_returned = asyncio.Event()

    async def emit_later() -> None:
        await unit_returned.wait()
        await ctx.emit(SyncProgress(done=1, total=1))

    with recording_unit_side_effects() as effects:
        late = asyncio.ensure_future(emit_later())
    unit_returned.set()

    with pytest.raises(UserError, match='Emitting events inside a durable unit that runs outside the run'):
        await late
    assert not effects


async def test_parallel_tool_calls_queue_carried_messages_in_call_order_on_first_run_and_replay():
    """Units of parallel tool calls complete in an order a replay doesn't reproduce; their messages queue in call order."""
    journal: dict[tuple[str, int], object] = {}
    second_done = asyncio.Event()

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('first', {}, tool_call_id='call-first'),
                    ToolCallPart('second', {}, tool_call_id='call-second'),
                ]
            )
        return ModelResponse(parts=[TextPart('done')])

    def build() -> Agent[None, str]:
        agent = Agent(
            FunctionModel(model), name='parallel', deps_type=type(None), capabilities=[JournalDurability(journal)]
        )

        @agent.tool
        async def first(ctx: RunContext[None]) -> str:
            # Completes after `second` on the first run; a replay returns both recorded results at once.
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await second_done.wait()
            ctx.enqueue('from first', priority='when_idle')
            return 'first'

        @agent.tool
        async def second(ctx: RunContext[None]) -> str:
            ctx.enqueue('from second', priority='when_idle')
            second_done.set()
            return 'second'

        return agent

    def queued(messages: list[ModelMessage]) -> list[object]:
        return [
            part.content
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, UserPromptPart) and part.content in ('from first', 'from second')
        ]

    first_run = await build().run('Go')
    replayed = await build().run('Go')

    assert queued(first_run.all_messages()) == ['from first', 'from second']
    assert queued(replayed.all_messages()) == queued(first_run.all_messages())


@dataclass
class _AfterCall(AbstractCapability[Any]):
    """Enqueues from the run's own context once the `tool_name` tool call has completed."""

    tool_name: str

    async def after_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Any,
    ) -> Any:
        if call.tool_name == self.tool_name:
            ctx.enqueue(f'after {self.tool_name}', priority='when_idle')
        return result


@pytest.mark.parametrize(
    ('hook_after', 'plain_order', 'durable_order'),
    [
        pytest.param(
            'second',
            ['from second', 'after second', 'from first'],
            ['from first', 'from second', 'after second'],
            id='hook-after-the-call-that-completes-first',
        ),
        pytest.param(
            'first',
            ['from second', 'from first', 'after first'],
            ['from first', 'after first', 'from second'],
            id='hook-after-the-call-that-completes-last',
        ),
    ],
)
async def test_carried_and_hook_messages_queue_in_call_order_on_first_run_and_replay(
    hook_after: str, plain_order: list[str], durable_order: list[str]
):
    """What a hook enqueues after a tool call queues with that call's carried messages, in call order.

    On the first run `second` completes before `first`; a replay completes the units in call order. Both durable
    runs queue each call's messages, the unit's and then the hook's, in the order of the calls in the model
    response. A run without durable execution keeps queueing in the order the calls complete.
    """
    journal: dict[tuple[str, int], object] = {}
    second_done = asyncio.Event()

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('first', {}, tool_call_id='call-first'),
                    ToolCallPart('second', {}, tool_call_id='call-second'),
                ]
            )
        return ModelResponse(parts=[TextPart('done')])

    def build(*durability: JournalDurability) -> Agent[None, str]:
        second_done.clear()
        agent = Agent(
            FunctionModel(model),
            name='parallel_hook',
            deps_type=type(None),
            capabilities=[_AfterCall(hook_after), *durability],
        )

        @agent.tool
        async def first(ctx: RunContext[None]) -> str:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await second_done.wait()
            ctx.enqueue('from first', priority='when_idle')
            return 'first'

        @agent.tool
        async def second(ctx: RunContext[None]) -> str:
            ctx.enqueue('from second', priority='when_idle')
            second_done.set()
            return 'second'

        return agent

    def queued(messages: list[ModelMessage]) -> list[object]:
        return [
            part.content
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, UserPromptPart) and part.content != 'Go'
        ]

    plain = await build().run('Go')
    first_run = await build(JournalDurability(journal)).run('Go')
    replayed = await build(JournalDurability(journal)).run('Go')

    assert queued(plain.all_messages()) == plain_order
    assert queued(first_run.all_messages()) == durable_order
    assert queued(replayed.all_messages()) == durable_order


async def test_enqueue_in_call_order_after_the_run_ended_raises():
    """A message queued in call order, as in a durable run's tool call, can't be queued once the run has ended.

    A `durable=False` tool runs in the durable run's own context, where `ctx.enqueue()` queues in the order of the
    tool calls; that context, kept past the run's end, finds the queue closed.
    """
    kept: list[RunContext[None]] = []

    async def remember(ctx: RunContext[None]) -> str:
        kept.append(ctx)
        return 'remembered'

    agent = Agent(
        TestModel(),
        name='late',
        deps_type=type(None),
        tools=[Tool(remember, durable=False)],
        capabilities=[JournalDurability({})],
    )
    await agent.run('Remember')

    [ctx] = kept
    with pytest.raises(UserError, match='the agent run has ended'):
        ctx.enqueue('late')


async def test_carried_message_for_a_call_not_in_history_is_queued_in_arrival_order():
    """A tool call the history doesn't hold, such as a nested call `CodeMode` makes, has no position to order by.

    A tool that runs outside the durable unit calls another tool through the run's tool manager, as `CodeMode`
    does. Each nested call's unit carries its message, and the run queues them in the order the calls returned.
    """
    journal: dict[tuple[str, int], object] = {}
    said: list[str] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('dispatch', {}, tool_call_id='call-dispatch')])
        return ModelResponse(parts=[TextPart('done')])

    def build() -> Agent[None, str]:
        agent = Agent(
            FunctionModel(model), name='nested', deps_type=type(None), capabilities=[JournalDurability(journal)]
        )

        @agent.tool(durable=False)
        async def dispatch(ctx: RunContext[None]) -> str:
            assert ctx.tool_manager is not None
            for label in ('first', 'second'):
                await ctx.tool_manager.handle_call(
                    ToolCallPart('say', {'label': label}, tool_call_id=f'nested-{label}')
                )
            return 'dispatched'

        @agent.tool
        async def say(ctx: RunContext[None], label: str) -> str:
            said.append(label)
            ctx.enqueue(label)
            return label

        return agent

    def queued(messages: list[ModelMessage]) -> list[object]:
        return [
            part.content
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, UserPromptPart) and part.content != 'Go'
        ]

    first_run = await build().run('Go')
    replayed = await build().run('Go')

    assert said == ['first', 'second']
    assert queued(first_run.all_messages()) == ['first', 'second']
    assert queued(replayed.all_messages()) == ['first', 'second']


async def test_args_validator_enqueue_and_emit_are_recorded_and_replayed():
    """A tool's `args_validator` runs in its own unit, whose recorded result carries what it enqueues and emits."""
    journal: dict[tuple[str, int], object] = {}
    validated: list[int] = []

    async def stream_model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='sync_files', json_args='{"count": 2}', tool_call_id='call-1')}
            return
        yield 'summarized'

    async def check_count(ctx: RunContext[None], count: int) -> None:
        validated.append(count)
        ctx.enqueue(f'Checked {count} files.')
        await ctx.emit(SyncProgress(done=0, total=count))

    def build() -> Agent[None, str]:
        agent = Agent(
            FunctionModel(stream_function=stream_model),
            name='validated',
            deps_type=type(None),
            capabilities=[JournalDurability(journal)],
        )

        @agent.tool(args_validator=check_count)
        async def sync_files(ctx: RunContext[None], count: int) -> str:
            return 'synced'

        return agent

    first_messages, first_events = await _run(build())
    replay_messages, replay_events = await _run(build())

    # The validator ran once; the replay got its message and event from the recorded result.
    assert validated == [2]
    assert _shape(first_messages)[2] == [('tool-return', 'synced'), ('user-prompt', 'Checked 2 files.')]
    assert _shape(replay_messages) == _shape(first_messages)
    assert [event for event in first_events if isinstance(event, SyncProgress)] == [
        SyncProgress(done=0, total=2, tool_call_id='call-1', tool_name='sync_files')
    ]
    assert _event_shape(replay_events) == _event_shape(first_events)


async def test_mcp_process_tool_call_enqueue_is_recorded_and_replayed():
    """An `MCPToolset`'s `process_tool_call=` hook runs inside the MCP call's unit, whose result carries its message."""
    pytest.importorskip('mcp')
    pytest.importorskip('fastmcp.server')
    from fastmcp import FastMCP

    from pydantic_ai.mcp import CallToolFunc, MCPToolset

    journal: dict[tuple[str, int], object] = {}
    hook_runs: list[str] = []
    server = FastMCP(name='in_process')

    @server.tool()
    def sync_files(count: int) -> str:
        return f'synced {count}'

    async def stream_model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='sync_files', json_args='{"count": 2}', tool_call_id='call-1')}
            return
        yield 'summarized'

    async def process_tool_call(
        ctx: RunContext[Any], call_tool: CallToolFunc, name: str, tool_args: dict[str, Any]
    ) -> Any:
        hook_runs.append(name)
        ctx.enqueue('Sync finished. Summarize the diff for the user.')
        return await call_tool(name, tool_args)

    def build() -> Agent[None, str]:
        return Agent(
            FunctionModel(stream_function=stream_model),
            name='mcp_hook',
            deps_type=type(None),
            toolsets=[MCPToolset(server, id='mcp', process_tool_call=process_tool_call)],
            capabilities=[JournalDurability(journal)],
        )

    first_messages, _ = await _run(build())
    replay_messages, _ = await _run(build())

    # The hook ran once; the replay got its message from the recorded result.
    assert hook_runs == ['sync_files']
    assert _shape(first_messages)[2] == [
        ('tool-return', 'synced 2'),
        ('user-prompt', 'Sync finished. Summarize the diff for the user.'),
    ]
    assert _shape(replay_messages) == _shape(first_messages)


class _SystemNote(AbstractCapability[Any]):
    """A durable model-request hook that enqueues a bare `SystemPromptPart`."""

    id = 'system_note'

    @durable_operation('before_model_request')
    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        ctx.enqueue(SystemPromptPart('Follow the house style.'))
        return request_context


class _UserAuthorityNote(_SystemNote):
    authority = 'user'


@pytest.mark.parametrize(
    'capability',
    [
        pytest.param(_UserAuthorityNote(), id='class-authority'),
        pytest.param(_SystemNote().with_authority('user'), id='with-authority'),
    ],
)
async def test_durable_model_request_hook_enqueue_keeps_the_hook_authority(capability: AbstractCapability[Any]):
    """What a durable model-request hook enqueues carries the hook's authority, as in a run without durable execution.

    The hook body runs on the unit's context and records the message unstamped; the container stamps it with
    the hook's ceiling, so it never reaches the model with more authority than the plain run gives it.
    """
    journal: dict[tuple[str, int], object] = {}

    def build(*durability: JournalDurability) -> Agent[None, str]:
        return Agent(
            FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('ok')])),
            name='authority',
            capabilities=[capability, *durability],
        )

    def delivered(messages: list[ModelMessage]) -> list[tuple[str, object]]:
        return [
            (type(part).__name__, part.source)
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, CapabilityPart)
        ]

    with pytest.warns(UserWarning, match='enqueued a bare `SystemPromptPart`'):
        plain = await build().run('Write it')
        first = await build(JournalDurability(journal)).run('Write it')
        replayed = await build(JournalDurability(journal)).run('Write it')

    [(_, source)] = delivered(plain.all_messages())
    assert isinstance(source, CapabilitySource) and source.authority == 'user'
    assert delivered(first.all_messages()) == delivered(plain.all_messages())
    assert delivered(replayed.all_messages()) == delivered(plain.all_messages())


async def test_child_workflow_without_a_carried_usage_records_none() -> None:
    """A custom run context may leave `usage` out, and its child workflow tools still run.

    Not a workflow test: it pins what the child records, which no engine behavior changes.
    """

    async def tool() -> str:
        return 'done'

    result = await record_child_workflow_usage(DurableRunContext(deps=None), wrap_tool_call_result(tool()))

    assert unwrap_tool_call_result(result) == 'done'
    assert tool_call_usage_delta(result) is None


async def test_child_workflow_records_usage_that_is_only_unmeasured_requests() -> None:
    """A delegate model that reports no usage still marks the parent's totals as lower bounds.

    Not a workflow test: it pins what the child records, which no engine behavior changes.
    """
    result = await _child_result_adding(RunUsage(unmeasured_requests=1), None)

    assert tool_call_usage_delta(result) == RunUsage(unmeasured_requests=1)


async def _child_result_adding(usage: RunUsage, error: ModelRetry | None) -> CallToolResult:
    """What a child workflow records for a tool that adds `usage`, then returns or raises `error`."""
    ctx = DurableRunContext(deps=None, usage=RunUsage())

    async def tool() -> str:
        ctx.usage.incr(usage)
        if error is not None:
            raise error
        return 'done'

    return await record_child_workflow_usage(ctx, wrap_tool_call_result(tool()))


_EVERY_USAGE_FIELD = RunUsage(
    requests=1,
    tool_calls=2,
    input_tokens=3,
    cache_write_tokens=4,
    cache_write_1h_tokens=11,
    cache_read_tokens=5,
    output_tokens=6,
    output_reasoning_tokens=7,
    input_audio_tokens=8,
    cache_audio_read_tokens=9,
    output_audio_tokens=10,
    audio_seconds=1.5,
    details={'reasoning_tokens': 7},
    cost=Decimal('0.000123'),
    unmeasured_requests=1,
)


async def test_child_workflow_that_adds_no_usage_records_no_delta() -> None:
    """Its result records as it did before results could carry usage.

    Not a workflow test: a run shows the same totals whether or not an empty delta was recorded.
    """
    result = await _child_result_adding(RunUsage(), None)

    assert 'usage_delta' not in JSON_CODEC.dump(CallToolResult, result)


@pytest.mark.parametrize('error', [None, ModelRetry('Try again.')], ids=['returned', 'retry'])
async def test_child_workflow_usage_delta_round_trips_through_the_recorded_result(error: ModelRetry | None) -> None:
    """Every `RunUsage` field survives the JSON an engine records the child's result as.

    Not a workflow test: the engine tests compare a few counters, and a run doesn't set every field.
    """
    result = await _child_result_adding(_EVERY_USAGE_FIELD, error)

    restored = JSON_CODEC.load(CallToolResult, JSON_CODEC.dump(CallToolResult, result))

    assert tool_call_usage_delta(restored) == _EVERY_USAGE_FIELD


@pytest.mark.parametrize('error', [None, ModelRetry('Try again.')], ids=['returned', 'retry'])
async def test_temporal_payload_converter_round_trips_child_workflow_usage(error: ModelRetry | None) -> None:
    """Temporal serializes a child workflow's result without its type, and decodes it with the declared one.

    Not a workflow test: the engine tests compare a few counters, so this sends every usage field through the converter.
    """
    temporal_converter = pytest.importorskip('temporalio.converter')
    from pydantic_ai.durable_exec.temporal import PydanticAIPayloadConverter

    converter = temporal_converter.DataConverter(payload_converter_class=PydanticAIPayloadConverter)
    payloads = await converter.encode([await _child_result_adding(_EVERY_USAGE_FIELD, error)])

    [decoded] = await converter.decode(payloads, [CallToolResult])

    assert tool_call_usage_delta(decoded) == _EVERY_USAGE_FIELD


async def test_unit_results_decode_with_an_unbuildable_event_class_registered():
    """A registered event class whose schema can't be built doesn't fail decoding unit results (#16264).

    Every unit result carries the event family union, so before the class was left out of it, decoding any tool
    result failed, even one that emitted nothing.
    """

    class FreshCodecDurability(JournalDurability):
        # `JSON_CODEC` keeps the adapters it built first, possibly before the class registered; a codec of its own
        # builds them with the class in the registry.
        engine_spec = replace(JournalDurability.engine_spec, codec=_JsonCodec())

    journal: dict[tuple[str, int], object] = {}
    tool_runs: list[str] = []

    def build() -> Agent[None, str]:
        agent = Agent(
            TestModel(), name='unbuildable', deps_type=type(None), capabilities=[FreshCodecDurability(journal)]
        )

        @agent.tool_plain
        def charge() -> str:
            tool_runs.append('charge')
            return 'charged'

        return agent

    with unbuildable_event_registered(), pytest.warns(UserWarning, match=UNBUILDABLE_EVENT_WARNING):
        first = await build().run('Charge it')
        replayed = await build().run('Charge it')

    assert first.output == snapshot('{"charge":"charged"}')
    assert replayed.output == first.output
    # The replay decoded the recorded tool result rather than running the tool again.
    assert tool_runs == ['charge']


# --- Who an enqueue is attributed to, in a unit's context rebuilt from what the dispatch carried ---
#
# A unit on a worker gets a run context without the run's `capabilities` registry. It attributes what it enqueues by
# what it does carry: the capability its durable operation runs as, or its tool's capability. Without either, it can't
# tell a capability's code from the application's, so it refuses instead of taking it for the application's.

_UNIT_SPEC = DurabilityEngineSpec(
    engine_name='Example', durable_unit_noun='activity', durable_container_noun='workflow'
)


class _Reporter(AbstractCapability[None]):
    id = 'reporter'


def _unit_context(**carried: object) -> RunContext[None]:
    """A unit's run context rebuilt from a serialized one, as a worker rebuilds it, with `carried` added."""
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    dumped = JSON_CODEC.dump(dict[str, Any], DurableRunContext.serialize_run_context(ctx))
    serialized = JSON_CODEC.load(dict[str, Any], dumped)
    return DurableRunContext.restore({**serialized, **carried}, deps=None, agent=None, engine_spec=_UNIT_SPEC)


def _recorded_statements(ctx: RunContext[None]) -> list[StatePart]:
    """What enqueuing an unsourced statement in `ctx` records for the unit's result."""
    with recording_unit_side_effects() as effects:
        ctx.enqueue(StatePart(key='status', content='Ready.'))
    return [
        part
        for pending in effects.enqueued
        for message in pending.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, StatePart)
    ]


def test_a_capability_operations_unit_context_enqueues_a_statement():
    """A durable operation's context names the capability it runs as, as `call_declaration` builds it, so it can state
    a key: the container attributes the statement when it applies the unit's result.

    Not a VCR test: the unit's context is rebuilt directly, with no model exchange. The Temporal workflow test
    `test_durability_activity_enqueues_a_statement_without_a_source` covers this end to end.
    """
    # How `call_declaration` names the capability on the operation's context.
    ctx = replace(_unit_context(), _capability=_Reporter().with_authority('none'))
    [statement] = _recorded_statements(ctx)
    assert (statement.key, statement.content) == ('status', 'Ready.')


def test_an_application_tools_unit_context_needs_a_source_for_a_statement():
    """A tool the dispatch names as no capability's is the application's: as in-process, no capability's authority
    stands behind its statement, so it must say where the value came from.

    Not a VCR test: the unit's context is rebuilt directly, with no model exchange.
    """
    with pytest.raises(UserError, match='has no `source`, and no capability is enqueueing it'):
        _recorded_statements(_unit_context(_tool_capability_id=None))


def test_a_unit_context_that_names_no_caller_refuses_to_attribute_an_enqueue():
    """Neither the capability nor the tool it runs for: what it enqueues isn't taken for the application's.

    Not a VCR test: the unit's context is rebuilt directly, with no model exchange. An engine run reaches this only
    through a payload that leaves the tool out, such as one from an older worker or a custom `serialize_run_context`,
    which a workflow test can't produce through the public API.
    """
    with pytest.raises(UserError, match="what it enqueues can't be attributed"):
        _recorded_statements(_unit_context())


@pytest.mark.parametrize('codec', ['pickle', 'json'])
def test_side_effects_recorded_without_compaction_requests_load_with_none(codec: str) -> None:
    """A payload without `compaction_requests` still loads.

    Not a VCR test: the old payload is built and decoded directly, and no model exchange produces one.
    """
    effects = UnitSideEffects()
    if codec == 'pickle':
        # What a result recorded before the field existed unpickles from: an instance state without it.
        del effects.__dict__['compaction_requests']
        loaded = pickle.loads(pickle.dumps(effects))
    else:
        payload = JSON_CODEC.dump(UnitSideEffects, effects)
        assert 'compaction_requests' not in payload
        loaded = JSON_CODEC.load(UnitSideEffects, payload)
    assert loaded.compaction_requests == ()
    assert not loaded


async def test_applying_a_compaction_request_from_outside_the_response_tool_calls() -> None:
    """A unit for a call the history doesn't hold, such as a nested one, has no call order to merge by.

    Not a VCR test: the unit's result and the run context are built directly, with no model exchange.
    """
    requests = CompactionRequests()
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), _compaction_requests=requests)
    effects = UnitSideEffects(compaction_requests=({'reason': 'manual', 'focus': 'keep'},))
    await apply_unit_side_effects(
        ctx, JSON_CODEC.load(UnitSideEffects, JSON_CODEC.dump(UnitSideEffects, effects)), run_here=set()
    )
    assert requests.requested == RequestedCompaction(reason='manual', focus='keep')


def test_requests_merge_in_call_order_after_the_pending_request_was_read() -> None:
    """An earlier call that finishes after the pending request was read still merges ahead of the later ones.

    Not a VCR test: the requests are made directly, with no model exchange.
    """
    requests = CompactionRequests()
    for focus, position in (('c', 2), ('b', 1)):
        requests.request_in_call_order(RequestedCompaction(reason='manual', focus=focus), (1, position))
    assert requests.requested == RequestedCompaction(reason='manual', focus='b\n\nc')
    requests.request_in_call_order(RequestedCompaction(reason='manual', focus='a'), (1, 0))
    assert requests.requested == RequestedCompaction(reason='manual', focus='a\n\nb\n\nc')


def test_a_unit_that_raises_carries_its_compaction_requests_on_the_error() -> None:
    """The error of a failed unit holds the requests the unit made.

    Not a VCR test: it reads the payload on an error raised directly, with no model exchange. The DBOS test
    `test_dbos_unit_keeps_the_compaction_request_of_a_tool_that_raises` covers this end to end.
    """
    error = ValueError('after requesting')
    with pytest.raises(ValueError):
        with carrying_unit_side_effects() as effects:
            effects.compaction_requests = ({'reason': 'manual', 'focus': 'keep'},)
            raise error
    assert error.__dict__[FAILED_UNIT_SIDE_EFFECTS_KEY]['compaction_requests'] == [
        {'reason': 'manual', 'focus': 'keep'}
    ]


async def test_a_call_that_only_requests_compaction_records_it_with_its_result() -> None:
    """A request is recorded with the call's result when the call has no other side effect.

    Not a VCR test: the call is recorded directly, with no model exchange.
    """

    async def call() -> str:
        effects = recorded_unit_side_effects()
        assert effects is not None
        effects.compaction_requests = ({'reason': 'manual', 'focus': None},)
        return 'ok'

    effects = tool_call_side_effects(await record_tool_call_result(call()))
    assert effects is not None
    assert effects.compaction_requests == ({'reason': 'manual', 'focus': None},)
