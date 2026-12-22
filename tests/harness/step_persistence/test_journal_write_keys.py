"""`StepPersistence` under a journaling engine: a recovery counts the run's writes again over the journal."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.step_persistence import InMemoryStepStore, StepPersistence
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability


async def test_recovery_after_a_tool_unit_keys_new_writes_after_the_journaled_ones() -> None:
    journal: dict[tuple[str, int], object] = {}
    journaled_before_crash: list[int] = []
    tool_runs: list[str] = []
    crash = True
    store = InMemoryStepStore()
    # One instance for both attempts, as a worker's agent would hold: the recovery must not continue the first
    # attempt's sequences or compare against its last snapshot.
    persistence = StepPersistence[None](store=store)

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered = sum(isinstance(message, ModelResponse) for message in messages)
        if answered == 0:
            return ModelResponse(parts=[ToolCallPart('look', {}, tool_call_id='look-1')])
        if crash:
            journaled_before_crash.append(len(journal))
            raise RuntimeError('worker crashed')
        return ModelResponse(parts=[TextPart('done')])

    def build() -> Agent[None, str]:
        agent = Agent(
            FunctionModel(model),
            name='step_persistence_journal_write_keys',
            deps_type=type(None),
            capabilities=[persistence, JournalDurability(journal)],
        )

        @agent.tool_plain
        def look() -> str:
            tool_runs.append('look')
            return 'seen'

        return agent

    # The worker crashes on the request after the `look` unit.
    with pytest.raises(RuntimeError, match='worker crashed'):
        await build().run('Look it up', run_id='run-1')
    assert tool_runs == ['look']
    # Lose what the error path journaled, as a worker killed at the crash would: the recovery runs it again.
    [cut] = journaled_before_crash
    for key in list(journal)[cut:]:
        del journal[key]
    event_keys_before_recovery = {event.idempotency_key for event in await store.list_events(run_id='run-1')}
    snapshots_before_recovery = await store.list_snapshots(run_id='run-1', include_interrupted=True)
    # The settled save after `look`, and the error path's save of the request it failed on.
    assert [snapshot.idempotency_key for snapshot in snapshots_before_recovery] == ['0:1:complete', '1:1:complete']

    crash = False
    result = await build().run('Look it up', run_id='run-1')

    assert result.output == 'done'
    # The recovery took `look` and the writes around it from the journal and counted them again, so the writes it
    # made itself carry the next sequence numbers, the ones the first attempt's lost error path also used.
    assert tool_runs == ['look']
    recovered_events = [
        event.idempotency_key
        for event in await store.list_events(run_id='run-1')
        if event.idempotency_key not in event_keys_before_recovery
    ]
    assert recovered_events == ['6:2:model_request_completed:', '7:0:run_completed:']
    snapshots = await store.list_snapshots(run_id='run-1', include_interrupted=True)
    [recovered_snapshot] = snapshots[len(snapshots_before_recovery) :]
    # Rebuilding the last snapshot too, `after_run` found the final history already saved and wrote nothing more.
    assert recovered_snapshot.idempotency_key == '1:2:complete'
    assert recovered_snapshot.messages == result.all_messages()
    assert await store.list_unresolved_tool_effects(run_id='run-1') == []
