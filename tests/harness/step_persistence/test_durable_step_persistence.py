from __future__ import annotations

import uuid
from collections.abc import AsyncIterable, AsyncIterator, Generator
from pathlib import Path

import pytest

from tests.harness.step_persistence._histories import lookup_twice

try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from tests.dbos_utils import launch_dbos
except ImportError:  # pragma: lax no cover
    pytest.skip('dbos not installed', allow_module_level=True)

from pydantic_ai import Agent, AgentStreamEvent, ModelRetry, RunContext
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.planning import InMemoryPlanStore, PlanCreatedEvent, Planning
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    SqliteStepStore,
    StepEvent,
    StepPersistence,
)

pytestmark = [pytest.mark.xdist_group(name='harness-dbos')]


@pytest.fixture
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    config: DBOSConfig = {
        'name': 'durable_step_persistence',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
    }
    instance = launch_dbos(config)
    try:
        yield instance
    finally:
        DBOS.destroy()


_store = InMemoryStepStore()
_persistence: StepPersistence[None] = StepPersistence(store=_store, agent_name='durable')
_agent: Agent[None, str] = Agent(
    TestModel(call_tools='all', custom_output_text='done'),
    name='durable_steps',
    deps_type=type(None),
    capabilities=[_persistence, DBOSDurability[None]()],
)


@_agent.tool
def add(ctx: RunContext[None], a: int, b: int) -> int:
    del ctx
    return a + b


@DBOS.workflow(name='durable_steps')
async def _workflow() -> str:
    return (await _agent.run('add 1 and 2')).output


def test_default_id_is_stable() -> None:
    persistence = StepPersistence()
    assert persistence.id == 'step_persistence'
    assert persistence.compaction_transcript_handle() is None


def test_agent_constructs_with_default_id() -> None:
    Agent(
        TestModel(),
        name='default_step_persistence',
        deps_type=type(None),
        capabilities=[StepPersistence[None](), DBOSDurability[None]()],
    )


async def test_derive_run_id_requires_context_run_id() -> None:
    ctx = RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        prompt=None,
        messages=[],
        run_step=0,
        run_id=None,
    )
    with pytest.raises(RuntimeError, match='agent graph'):
        await StepPersistence[None]().for_run(ctx)

    with pytest.raises(RuntimeError, match='not materialized'):
        await StepPersistence[None]().before_run(ctx)


async def test_store_suppresses_keyed_replays_without_collapsing_snapshot_states() -> None:
    store = InMemoryStepStore()
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('hello')])]
    complete = ContinuableSnapshot(
        run_id='run', step_index=3, messages=messages, state='complete', idempotency_key='3:complete'
    )
    interrupted = ContinuableSnapshot(
        run_id='run', step_index=3, messages=messages, state='interrupted', idempotency_key='3:interrupted'
    )

    await store.save_snapshot(complete)
    await store.save_snapshot(interrupted)
    await store.save_snapshot(complete)
    await store.save_snapshot(interrupted)

    assert await store.list_snapshots(run_id='run', include_interrupted=True) == [complete, interrupted]
    assert await store.latest_snapshot(run_id='run') == complete

    keyed_event = StepEvent(run_id='run', kind='run_started', step_index=0, idempotency_key='event:0')
    await store.append_event(keyed_event)
    await store.append_event(keyed_event)
    await store.append_event(StepEvent(run_id='run', kind='run_started', step_index=0))
    await store.append_event(StepEvent(run_id='run', kind='run_started', step_index=0))
    assert len(await store.list_events(run_id='run')) == 3


async def test_same_step_complete_snapshots_keep_newer_history_and_suppress_replays() -> None:
    store = InMemoryStepStore()
    older_messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('v1')])]
    newer_messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('v1'), UserPromptPart('v2')])]
    older = ContinuableSnapshot(
        run_id='run', step_index=3, messages=older_messages, state='complete', idempotency_key='0:3:complete'
    )
    newer = ContinuableSnapshot(
        run_id='run', step_index=3, messages=newer_messages, state='complete', idempotency_key='1:3:complete'
    )

    await store.save_snapshot(older)
    await store.save_snapshot(newer)
    await store.save_snapshot(older)
    await store.save_snapshot(newer)

    assert await store.list_snapshots(run_id='run') == [older, newer]
    assert await store.latest_snapshot(run_id='run') == newer


async def test_pruned_snapshot_key_remains_suppressed() -> None:
    store = InMemoryStepStore(max_snapshots_per_run=1)
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('hello')])]
    older = ContinuableSnapshot(run_id='run', step_index=1, messages=messages, idempotency_key='0:1:complete')
    newer = ContinuableSnapshot(run_id='run', step_index=2, messages=messages, idempotency_key='1:2:complete')

    await store.save_snapshot(older)
    await store.save_snapshot(newer)
    await store.save_snapshot(older)

    assert await store.latest_snapshot(run_id='run') == newer


async def test_opaque_and_invalid_snapshot_keys_use_retained_record_suppression() -> None:
    store = InMemoryStepStore()
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('hello')])]
    for key in ('opaque', 'not-an-int:complete', '-1:complete'):
        snapshot = ContinuableSnapshot(run_id='run', step_index=1, messages=messages, idempotency_key=key)
        await store.save_snapshot(snapshot)
        await store.save_snapshot(snapshot)

    assert len(await store.list_snapshots(run_id='run')) == 3


async def test_dbos_replay_reuses_run_and_journaled_writes(dbos: DBOS) -> None:
    workflow_id = str(uuid.uuid4())

    with SetWorkflowID(workflow_id):
        assert await _workflow() == 'done'

    runs = await _store.list_runs()
    assert len(runs) == 1
    run_id = runs[0].run_id
    run_started_at = runs[0].started_at
    events = await _store.list_events(run_id=run_id)
    timestamps = [event.timestamp for event in events]
    snapshots = await _store.list_snapshots(run_id=run_id, include_interrupted=True)
    effect = await _store.get_tool_effect(run_id=run_id, tool_call_id='pyd_ai_tool_call_id__add')
    assert effect is not None

    with SetWorkflowID(workflow_id):
        assert await _workflow() == 'done'

    assert [run.run_id for run in await _store.list_runs()] == [run_id]
    replayed_run = await _store.get_run(run_id=run_id)
    assert replayed_run is not None
    assert replayed_run.started_at == run_started_at
    replayed_events = await _store.list_events(run_id=run_id)
    assert [event.timestamp for event in replayed_events] == timestamps
    assert await _store.list_snapshots(run_id=run_id, include_interrupted=True) == snapshots
    assert await _store.get_tool_effect(run_id=run_id, tool_call_id=effect.tool_call_id) == effect
    replayed_effect = await _store.get_tool_effect(run_id=run_id, tool_call_id=effect.tool_call_id)
    assert replayed_effect is not None
    assert replayed_effect.started_at == effect.started_at

    steps = await dbos.list_workflow_steps_async(workflow_id)
    operation_names = {step['function_name'] for step in steps}
    assert 'durable_steps__capability__step_persistence.append_event' in operation_names
    assert 'durable_steps__capability__step_persistence.save_snapshot' in operation_names
    assert 'durable_steps__capability__step_persistence.record_tool_effect' in operation_names
    assert 'durable_steps__capability__step_persistence.finish_tool_effect' in operation_names
    assert 'durable_steps__capability__step_persistence.register_run' in operation_names
    assert 'durable_steps__capability__step_persistence.registration_id' in operation_names


async def test_dbos_planning_events_replay_with_sqlite_step_persistence(dbos: DBOS, tmp_path: Path) -> None:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if len([message for message in messages if isinstance(message, ModelRequest)]) == 1:
            yield {
                0: DeltaToolCall(
                    name='write_plan',
                    json_args='{"items":[{"id":"a","content":"Survey"},{"id":"b","content":"Draft"}]}',
                    tool_call_id='write_plan',
                )
            }
        else:
            yield 'done'

    handled: list[PlanCreatedEvent] = []

    async def handler(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            if isinstance(event, PlanCreatedEvent):
                handled.append(event)

    store = SqliteStepStore(database=str(tmp_path / 'steps.sqlite'))
    agent = Agent(
        FunctionModel(stream_function=stream),
        name='planning_step_persistence',
        deps_type=type(None),
        capabilities=[
            Planning[None](store=InMemoryPlanStore()),
            StepPersistence[None](store=store),
            DBOSDurability[None](event_stream_handler=handler),
        ],
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('write a plan')).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await run_workflow() == 'done'
    assert [event.item.content for event in handled] == ['Survey', 'Draft']
    runs = await store.list_runs()
    assert len(runs) == 1
    snapshots = await store.list_snapshots(run_id=runs[0].run_id)
    steps = await dbos.list_workflow_steps_async(workflow_id)
    fork = await dbos.fork_workflow_async(workflow_id, steps[-1]['function_id'])
    assert await fork.get_result() == 'done'
    assert await store.list_runs() == runs
    assert await store.list_snapshots(run_id=runs[0].run_id) == snapshots


async def test_dbos_replay_keeps_a_retried_tool_call_failed(dbos: DBOS) -> None:
    """A fork replays the journaled writes, so the retried call stays `failed` and nothing is written twice."""

    store = InMemoryStepStore()
    agent = Agent(
        FunctionModel(lookup_twice),
        name='retried_tool_step_persistence',
        deps_type=type(None),
        capabilities=[StepPersistence[None](store=store), DBOSDurability[None]()],
    )

    @agent.tool_plain
    def lookup(q: str) -> str:
        if q == 'x':
            raise ModelRetry('try another query')
        return 'found'

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('look it up')).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await run_workflow() == 'done'
    (run,) = await store.list_runs()
    effect = await store.get_tool_effect(run_id=run.run_id, tool_call_id='call-1')
    assert effect is not None
    assert (effect.status, effect.effect_summary) == ('failed', "ToolRetryError('try another query')")
    events = await store.list_events(run_id=run.run_id)
    assert [event.kind for event in events if event.tool_call_id == 'call-1'] == [
        'tool_call_started',
        'tool_call_failed',
    ]

    steps = await dbos.list_workflow_steps_async(workflow_id)
    fork = await dbos.fork_workflow_async(workflow_id, steps[-1]['function_id'])
    assert await fork.get_result() == 'done'

    assert await store.list_unresolved_tool_effects(run_id=run.run_id) == []
    assert await store.get_tool_effect(run_id=run.run_id, tool_call_id='call-1') == effect
    assert await store.list_events(run_id=run.run_id) == events


@pytest.mark.moves_cache_prefix(
    reason='mutates the first user request in place so the forked run can be distinguished from the later checkpoint'
)
async def test_dbos_fork_does_not_copy_messages_from_a_later_checkpoint(dbos: DBOS, tmp_path: Path) -> None:
    """A DBOS fork replaying an earlier step must not reuse refs from the original run's later checkpoint."""
    store = SqliteStepStore(database=str(tmp_path / 'steps.sqlite'), media_store=None)
    agent = Agent(
        FunctionModel(lookup_twice),
        name='fork_incremental_step_persistence',
        deps_type=type(None),
        capabilities=[StepPersistence[None](store=store, run_id='shared-run'), DBOSDurability[None]()],
    )
    forking = False

    @agent.tool
    def lookup(ctx: RunContext[None], q: str) -> str:
        if q == 'y':
            if forking:
                raise RuntimeError('fork diverged')
            first = ctx.messages[0]
            assert isinstance(first, ModelRequest) and isinstance(first.parts[0], UserPromptPart)
            first.parts[0].content = 'later-secret'
        return q

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('start')).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await run_workflow() == 'done'
    steps = await dbos.list_workflow_steps_async(workflow_id)
    save_steps = [step for step in steps if step['function_name'].endswith('.save_snapshot')]
    assert len(save_steps) >= 2

    forking = True
    # Fork right after the first saved checkpoint (`'start'`), while the store caches the later `'later-secret'` save.
    fork = await dbos.fork_workflow_async(workflow_id, save_steps[0]['function_id'] + 1)
    with pytest.raises(RuntimeError, match='fork diverged'):
        await fork.get_result()

    interrupted = [
        s for s in await store.list_snapshots(run_id='shared-run', include_interrupted=True) if s.state == 'interrupted'
    ]
    assert len(interrupted) == 1
    first = interrupted[0].messages[0]
    assert isinstance(first, ModelRequest) and isinstance(first.parts[0], UserPromptPart)
    assert first.parts[0].content == 'start'
