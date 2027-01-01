"""`StepPersistence` under a journaling engine: a recovery rebuilds the run over the journal.

It saves the at-failure history it rebuilt, and counts the run's writes again, so the writes it makes itself are keyed
after the journaled ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.step_persistence import InMemoryStepStore, StepPersistence
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability


@dataclass
class _CrashAfterLook:
    """An agent's attempts over one journal, the first of which crashes on the request after its `look` unit."""

    name: str
    persistence: StepPersistence[None]
    recovered_response: ModelResponse
    """What the model answers the request after `look` with once the worker no longer crashes."""
    journal: dict[tuple[str, int], object] = field(default_factory=dict[tuple[str, int], object])
    tool_runs: list[str] = field(default_factory=list[str])
    crash: bool = True
    journaled_before_crash: list[int] = field(default_factory=list[int])

    def model(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered = sum(isinstance(message, ModelResponse) for message in messages)
        if answered == 0:
            return ModelResponse(parts=[ToolCallPart('look', {}, tool_call_id='look-1')])
        if self.crash:
            self.journaled_before_crash.append(len(self.journal))
            raise RuntimeError('worker crashed')
        return self.recovered_response

    def build(self) -> Agent[None, str]:
        agent = Agent(
            FunctionModel(self.model),
            name=self.name,
            deps_type=type(None),
            capabilities=[self.persistence, JournalDurability(self.journal)],
        )

        @agent.tool_plain
        def look() -> str:
            self.tool_runs.append('look')
            return 'seen'

        return agent

    def lose_the_error_path(self) -> None:
        """Lose what the error path journaled, as a worker killed at the crash would: the recovery runs it again."""
        [cut] = self.journaled_before_crash
        for key in list(self.journal)[cut:]:
            del self.journal[key]
        self.crash = False


async def test_recovery_after_a_tool_unit_saves_the_live_history_it_failed_with() -> None:
    store = InMemoryStepStore()
    # One instance for both attempts, as a worker's agent would hold: the recovery must not see the first attempt's
    # live history.
    worker = _CrashAfterLook(
        name='step_persistence_journal',
        persistence=StepPersistence[None](store=store),
        recovered_response=ModelResponse(parts=[ToolCallPart('write', {}, tool_call_id='write-1')]),
    )

    def build() -> Agent[None, str]:
        agent = worker.build()

        @agent.tool_plain
        def write() -> str:
            worker.tool_runs.append('write')
            raise RuntimeError('disk full')

        return agent

    # The worker crashes on the request after the `look` unit.
    with pytest.raises(RuntimeError, match='worker crashed'):
        await build().run('Fix the bug', run_id='run-1')
    assert worker.tool_runs == ['look']
    worker.lose_the_error_path()

    with pytest.raises(RuntimeError, match='disk full'):
        await build().run('Fix the bug', run_id='run-1')

    # The recovery took `look` from the journal, and the error path saved the live history the recovery rebuilt
    # over that unit: up to the `write` call, which got no result, and the interrupted request the unwind appended.
    assert worker.tool_runs == ['look', 'write']
    snapshots = await store.list_snapshots(run_id='run-1', include_interrupted=True)
    assert [snapshot.state for snapshot in snapshots] == ['complete', 'complete', 'interrupted']
    interrupted = snapshots[-1].messages
    assert [type(message) for message in interrupted] == [
        ModelRequest,
        ModelResponse,
        ModelRequest,
        ModelResponse,
        ModelRequest,
    ]
    look_return = interrupted[2].parts[-1]
    assert isinstance(look_return, ToolReturnPart)
    assert look_return.content == 'seen'
    assert interrupted[3].parts == [ToolCallPart('write', {}, tool_call_id='write-1')]
    pending = interrupted[-1]
    assert isinstance(pending, ModelRequest)
    assert pending.parts == []
    assert pending.state == 'interrupted'


async def test_recovery_after_a_tool_unit_keys_new_writes_after_the_journaled_ones() -> None:
    store = InMemoryStepStore()
    # One instance for both attempts, as a worker's agent would hold: the recovery must not continue the first
    # attempt's sequences or compare against its last snapshot.
    worker = _CrashAfterLook(
        name='step_persistence_journal_write_keys',
        persistence=StepPersistence[None](store=store),
        recovered_response=ModelResponse(parts=[TextPart('done')]),
    )

    # The worker crashes on the request after the `look` unit.
    with pytest.raises(RuntimeError, match='worker crashed'):
        await worker.build().run('Look it up', run_id='run-1')
    assert worker.tool_runs == ['look']
    worker.lose_the_error_path()
    event_keys_before_recovery = {event.idempotency_key for event in await store.list_events(run_id='run-1')}
    snapshots_before_recovery = await store.list_snapshots(run_id='run-1', include_interrupted=True)
    # The settled save after `look`, and the error path's save of the request it failed on.
    assert [snapshot.idempotency_key for snapshot in snapshots_before_recovery] == ['0:1:complete', '1:1:complete']

    result = await worker.build().run('Look it up', run_id='run-1')

    assert result.output == 'done'
    # The recovery took `look` and the writes around it from the journal and counted them again, so the writes it
    # made itself carry the next sequence numbers, the ones the first attempt's lost error path also used.
    assert worker.tool_runs == ['look']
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
