"""`StepPersistence` under a journaling engine: a recovery saves the at-failure history it rebuilt over the journal."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.step_persistence import InMemoryStepStore, StepPersistence
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability


async def test_recovery_after_a_tool_unit_saves_the_live_history_it_failed_with() -> None:
    journal: dict[tuple[str, int], object] = {}
    journaled_before_crash: list[int] = []
    tool_runs: list[str] = []
    crash = True
    store = InMemoryStepStore()
    # One instance for both attempts, as a worker's agent would hold: the recovery must not see the first attempt's
    # live history.
    persistence = StepPersistence[None](store=store)

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered = sum(isinstance(message, ModelResponse) for message in messages)
        if answered == 0:
            return ModelResponse(parts=[ToolCallPart('look', {}, tool_call_id='look-1')])
        if crash:
            journaled_before_crash.append(len(journal))
            raise RuntimeError('worker crashed')
        return ModelResponse(parts=[ToolCallPart('write', {}, tool_call_id='write-1')])

    def build() -> Agent[None, str]:
        agent = Agent(
            FunctionModel(model),
            name='step_persistence_journal',
            deps_type=type(None),
            capabilities=[persistence, JournalDurability(journal)],
        )

        @agent.tool_plain
        def look() -> str:
            tool_runs.append('look')
            return 'seen'

        @agent.tool_plain
        def write() -> str:
            tool_runs.append('write')
            raise RuntimeError('disk full')

        return agent

    # The worker crashes on the request after the `look` unit.
    with pytest.raises(RuntimeError, match='worker crashed'):
        await build().run('Fix the bug', run_id='run-1')
    assert tool_runs == ['look']
    # Lose what the error path journaled, as a worker killed at the crash would: the recovery runs it again.
    [cut] = journaled_before_crash
    for key in list(journal)[cut:]:
        del journal[key]

    crash = False
    with pytest.raises(RuntimeError, match='disk full'):
        await build().run('Fix the bug', run_id='run-1')

    # The recovery took `look` from the journal, and the error path saved the live history the recovery rebuilt
    # over that unit: up to the `write` call, which got no result, and the interrupted request the unwind appended.
    assert tool_runs == ['look', 'write']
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
