"""Earlier checkpoints are opt-in and survive a real process kill without unwind hooks."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from pathlib import Path

import anyio
import pytest

from pydantic_ai import Agent, AgentRunResult, CallToolsNode, RunContext
from pydantic_ai.capabilities import Hooks, ProcessHistory
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    SnapshotSavedEvent,
    SqliteStepStore,
    StepEvent,
    StepPersistence,
    ToolEffectRecord,
)
from pydantic_ai_harness.step_persistence.recovery import inspect_recovery


@pytest.mark.parametrize('stream', [False, True])
async def test_input_checkpoint_on_first_model_failure(stream: bool) -> None:
    store = InMemoryStepStore()
    notices: list[SnapshotSavedEvent] = []
    hooks = Hooks()

    @hooks.on.event(SnapshotSavedEvent)
    async def saved(ctx: RunContext[None], event: SnapshotSavedEvent) -> None:
        # Receipt is observable only after the store can read the checkpoint.
        assert await store.latest_snapshot(run_id=event.persistence_run_id, include_interrupted=True) is not None
        notices.append(event)

    async def fail_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise ValueError('provider failed')
        yield ''  # pragma: no cover

    agent = Agent(
        FunctionModel(stream_function=fail_stream),
        capabilities=[StepPersistence(store=store, capture_frontier=True), hooks],
    )
    with pytest.raises(ValueError, match='provider failed'):
        if stream:
            async with agent.run_stream('preserve this prompt', run_id='first') as result:
                await result.get_output()  # pragma: no cover
        else:
            await agent.run('preserve this prompt', run_id='first')
    snapshot = await store.latest_snapshot(run_id='first')
    assert snapshot is not None
    assert any(
        isinstance(p, UserPromptPart) and p.content == 'preserve this prompt'
        for m in snapshot.messages
        for p in m.parts
    )
    assert notices


async def test_same_length_after_run_rewrite_gets_final_checkpoint(tmp_path: Path) -> None:
    hooks = Hooks()

    @hooks.on.after_run
    async def rewrite(ctx: RunContext[None], *, result: AgentRunResult[str]) -> AgentRunResult[str]:
        response = result.all_messages()[-1]
        assert isinstance(response, ModelResponse)
        response.parts = [TextPart('rewritten final response')]
        return result

    memory = SqliteStepStore(database=tmp_path / 'steps.db')
    agent = Agent(
        TestModel(custom_output_text='before'),
        capabilities=[StepPersistence(store=memory, capture_frontier=True), hooks],
    )
    result = await agent.run('hello', run_id='rewrite')
    snapshot = await memory.latest_snapshot(run_id='rewrite')
    assert snapshot is not None
    assert snapshot.messages == result.all_messages()


@pytest.mark.subprocess(reason='hard-kills a process mid-run to check what it leaves persisted')
async def test_hard_kill_leaves_model_frontier_and_unknown_effects(tmp_path: Path) -> None:
    database = tmp_path / 'steps.db'
    script = """
import asyncio, sys
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.step_persistence import StepPersistence, SqliteStepStore
agent = Agent(TestModel(call_tools=['wait']), capabilities=[StepPersistence(
    store=SqliteStepStore(database=sys.argv[1]), capture_frontier=True)])
@agent.tool_plain
async def wait() -> str:
    print('tool entered', flush=True)
    await asyncio.Event().wait()
    return 'unreachable'
asyncio.run(agent.run('go', run_id='killed', conversation_id='conversation'))
"""
    with anyio.fail_after(20):
        async with await anyio.open_process(
            [sys.executable, '-c', script, str(database)], stdout=subprocess.PIPE, stderr=subprocess.PIPE
        ) as process:
            assert process.stdout is not None
            output = await process.stdout.receive()
            assert b'tool entered' in output
            process.kill()
            assert await process.wait() != 0
    store = SqliteStepStore(database=database)
    snapshot = await store.latest_snapshot(run_id='killed', include_interrupted=True)
    assert snapshot is not None and snapshot.state == 'interrupted'
    assert any(isinstance(p, ToolCallPart) for m in snapshot.messages for p in m.parts)
    effects = await store.list_unresolved_tool_effects(run_id='killed')
    assert len(effects) == 1 and effects[0].tool_name == 'wait'
    assert not any(e.kind == 'run_failed' for e in await store.list_events(run_id='killed'))


async def test_recovery_inspection_reports_facts_not_replay_permission() -> None:
    store = InMemoryStepStore()
    empty = await inspect_recovery(store=store, run_id='absent')
    assert empty.latest is None and empty.settled is None
    assert empty.unresolved == ()
    await store.save_snapshot(ContinuableSnapshot(run_id='r', step_index=1, messages=[]))
    await store.save_snapshot(ContinuableSnapshot(run_id='r', step_index=2, messages=[], state='interrupted'))
    await store.record_tool_effect(ToolEffectRecord(run_id='r', tool_name='write', tool_call_id='w', status='started'))
    await store.append_event(StepEvent(run_id='r', step_index=2, kind='tool_call_completed', tool_name='read'))
    await store.append_event(StepEvent(run_id='r', step_index=2, kind='tool_call_failed', tool_name='push'))
    await store.append_event(StepEvent(run_id='r', step_index=2, kind='run_failed'))
    inspected = await inspect_recovery(store=store, run_id='r')
    assert inspected.latest is not None and inspected.latest.state == 'interrupted'
    assert inspected.settled is not None and inspected.settled.step_index == 1
    assert inspected.unresolved[0].tool_name == 'write'
    assert inspected.completed_tools == ('read',)
    assert inspected.failed_tools == ('push',)


@pytest.mark.parametrize('backend', ['memory', 'sqlite'])
async def test_frontier_saves_each_history_once(backend: str, tmp_path: Path) -> None:
    store = InMemoryStepStore() if backend == 'memory' else SqliteStepStore(database=tmp_path / 'steps.db')
    agent = Agent(TestModel(call_tools=['ping']), capabilities=[StepPersistence(store=store, capture_frontier=True)])

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    result = await agent.run('go', run_id='once')
    snapshots = await store.list_snapshots(run_id='once', include_interrupted=True)
    # Prompt, tool-call frontier, tool returns with the next request, final response: one save each.
    assert [(s.state, len(s.messages)) for s in snapshots] == [
        ('complete', 1),
        ('interrupted', 2),
        ('complete', 3),
        ('complete', 4),
    ]
    assert snapshots[-1].messages == result.all_messages()


def _redact_tool_returns(messages: list[ModelMessage]) -> list[ModelMessage]:
    rewritten: list[ModelMessage] = []
    for message in messages:
        if isinstance(message, ModelRequest):
            parts = [
                replace(part, content='[redacted]') if isinstance(part, ToolReturnPart) else part
                for part in message.parts
            ]
            rewritten.append(replace(message, parts=parts))
        else:
            rewritten.append(message)
    return rewritten


async def test_frontier_saves_when_process_history_rewrites_tool_return() -> None:
    store = InMemoryStepStore()
    in_flight_returns: list[object] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(m, ModelResponse) for m in messages):
            return ModelResponse(parts=[ToolCallPart('fetch', {}, tool_call_id='fetch-1')])
        snap = await store.latest_snapshot(run_id='redact')
        assert snap is not None
        assert isinstance(snap.messages[-1], ModelRequest)
        part = snap.messages[-1].parts[-1]
        assert isinstance(part, ToolReturnPart)
        in_flight_returns.append(part.content)
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model),
        capabilities=[ProcessHistory(_redact_tool_returns), StepPersistence(store=store, capture_frontier=True)],
    )

    @agent.tool_plain
    def fetch() -> str:
        return 'raw-secret'

    await agent.run('go', run_id='redact')
    assert in_flight_returns == ['[redacted]']
    snapshots = await store.list_snapshots(run_id='redact', include_interrupted=True)
    assert [(s.state, len(s.messages)) for s in snapshots] == [
        ('complete', 1),
        ('interrupted', 2),
        ('complete', 3),
        ('complete', 3),
        ('complete', 4),
    ]


async def test_on_run_error_skips_identical_snapshot() -> None:
    # With capture_frontier=True, before_model_request already saved the prompt; on_run_error must not repeat it.
    store = InMemoryStepStore()
    notices: list[SnapshotSavedEvent] = []
    hooks = Hooks()

    @hooks.on.event(SnapshotSavedEvent)
    async def on_saved(ctx: RunContext[None], event: SnapshotSavedEvent) -> None:
        notices.append(event)

    async def fail_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        assert len(await store.list_snapshots(run_id='err-frontier', include_interrupted=True)) == 1
        raise RuntimeError('provider failed')
        yield ''  # pragma: no cover

    agent = Agent(
        FunctionModel(stream_function=fail_stream),
        capabilities=[StepPersistence(store=store, capture_frontier=True), hooks],
    )
    frontier_buffer: Sequence[object] = ()
    with pytest.raises(RuntimeError, match='provider failed'):
        async with agent.iter('prompt', run_id='err-frontier') as frontier_run:
            frontier_buffer = frontier_run.ctx.state.event_stream_buffer
            async for _ in frontier_run:
                pass
    assert len(await store.list_snapshots(run_id='err-frontier', include_interrupted=True)) == 1
    assert len(notices) == 1
    assert not any(isinstance(e, SnapshotSavedEvent) for e in frontier_buffer)
    assert any(e.kind == 'run_failed' for e in await store.list_events(run_id='err-frontier'))

    # With capture_frontier=False, an error after a settled save with unchanged history must not repeat it either.
    fail_hooks = Hooks()

    @fail_hooks.on.after_node_run
    async def fail_after_tools(
        ctx: RunContext[None], *, node: AgentNode[None], result: NodeResult[None]
    ) -> NodeResult[None]:
        if isinstance(node, CallToolsNode):
            assert len(await store.list_snapshots(run_id='err-default', include_interrupted=True)) == 1
            raise RuntimeError('post-boundary failed')
        return result

    agent_default = Agent(
        TestModel(custom_output_text='ok'),
        capabilities=[fail_hooks, StepPersistence(store=store)],
    )
    default_buffer: Sequence[object] = ()
    with pytest.raises(RuntimeError, match='post-boundary failed'):
        async with agent_default.iter('prompt', run_id='err-default') as default_run:
            default_buffer = default_run.ctx.state.event_stream_buffer
            async for _ in default_run:
                pass
    assert len(await store.list_snapshots(run_id='err-default', include_interrupted=True)) == 1
    assert sum(isinstance(e, SnapshotSavedEvent) for e in default_buffer) == 1
    assert any(e.kind == 'run_failed' for e in await store.list_events(run_id='err-default'))


async def test_on_run_error_saves_changed_history() -> None:
    store = InMemoryStepStore()

    async def fail_on_second(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not any(isinstance(m, ModelResponse) for m in messages):
            return ModelResponse(parts=[ToolCallPart('fetch', {}, tool_call_id='fetch-1')])
        raise RuntimeError('second request failed')

    agent = Agent(
        FunctionModel(fail_on_second),
        capabilities=[ProcessHistory(_redact_tool_returns), StepPersistence(store=store)],
    )

    @agent.tool_plain
    def fetch() -> str:
        return 'raw-secret'

    event_buffer: Sequence[object] = ()
    with pytest.raises(RuntimeError, match='second request failed'):
        async with agent.iter('go', run_id='err-changed') as run:
            event_buffer = run.ctx.state.event_stream_buffer
            async for _ in run:
                pass
    snapshots = await store.list_snapshots(run_id='err-changed', include_interrupted=True)
    assert len(snapshots) == 2
    assert sum(isinstance(e, SnapshotSavedEvent) for e in event_buffer) == 2
    last_request = snapshots[-1].messages[-1]
    assert isinstance(last_request, ModelRequest)
    last_part = last_request.parts[-1]
    assert isinstance(last_part, ToolReturnPart)
    assert last_part.content == '[redacted]'
    assert any(e.kind == 'run_failed' for e in await store.list_events(run_id='err-changed'))
