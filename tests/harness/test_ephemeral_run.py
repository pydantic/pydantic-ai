"""Integration tests for `Agent.run_ephemeral()` with Harness capabilities.

Verifies that ephemeral side turns leave `StepPersistence`, `WorkLog`, `Coder`,
`LocalWorkspace`, and compaction capabilities unpolluted, and enforce read-only
tool policies against real workspace files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pydantic_ai import (
    Agent,
    EphemeralTurnSummaryPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.compaction import SummarizingCompaction
from pydantic_ai_harness.step_persistence import (
    InMemoryStepStore,
    StepPersistence,
    continue_run,
    fork_run,
)
from pydantic_ai_harness.work_log import InMemoryWorkLogStore, WorkLog, WorkspaceWorkLogStore
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN


async def test_step_persistence_ignores_ephemeral_turns_and_nested_runs():
    """`StepPersistence` writes zero runs, events, snapshots, or tool effects for ephemeral turns."""
    step_store = InMemoryStepStore()
    nested_agent = Agent(
        TestModel(custom_output_text='nested-ok'),
        capabilities=[StepPersistence(store=step_store, agent_name='nested', capture_frontier=True)],
    )

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(t.name == 'call_nested' for t in info.function_tools) and len(messages) == 3:
            return ModelResponse(parts=[ToolCallPart('call_nested', {}, tool_call_id='tc-nested')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[StepPersistence(store=step_store, agent_name='main', capture_frontier=True)],
    )

    @agent.tool
    async def call_nested(ctx: RunContext[Any]) -> str:
        res = await nested_agent.run('sub check')
        return res.output

    # Durable turn 1
    turn1 = await agent.run(
        'Initial task',
        conversation_id='conv-1',
        model=TestModel(call_tools=[], custom_output_text='turn1-done'),
    )
    runs_before = await step_store.list_runs()
    assert len(runs_before) == 1
    main_store_run_id = runs_before[0].run_id
    events_before = await step_store.list_events(run_id=main_store_run_id)
    snap_before = await step_store.latest_snapshot(run_id=main_store_run_id)
    assert snap_before is not None

    # Ephemeral side turn with tools='none'
    side_no_tools = await agent.run_ephemeral('Quick clarification', conversation=turn1.conversation)
    assert side_no_tools.output == 'done'

    # Ephemeral side turn with tools='all' triggering a tool AND nested sub-agent with StepPersistence
    side_with_tools = await agent.run_ephemeral('Nested check', conversation=turn1.conversation, tools='all')
    assert side_with_tools.output == 'done'

    # Failing ephemeral turn also writes nothing to StepPersistence
    def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError('side failure')

    with pytest.raises(RuntimeError, match='side failure'):
        await agent.run_ephemeral('Will fail', conversation=turn1.conversation, model=FunctionModel(boom))

    # StepPersistence frontiers, runs, events, continue_run, and fork_run are completely untouched.
    assert await step_store.list_runs() == runs_before
    assert await step_store.list_events(run_id=main_store_run_id) == events_before
    assert await step_store.latest_snapshot(run_id=main_store_run_id) == snap_before
    assert await continue_run(step_store, run_id=main_store_run_id) == snap_before.messages
    assert await fork_run(step_store, run_id=main_store_run_id) == snap_before.messages


async def test_work_log_ignores_ephemeral_turns(tmp_path: Path):
    """`WorkLog` writes no entries during ephemeral turns and works on a read-only workspace."""
    mem_store = InMemoryWorkLogStore()
    agent = Agent(
        TestModel(call_tools=[], custom_output_text='ok'),
        capabilities=[LocalWorkspace(tmp_path), WorkLog(mem_store)],
    )

    turn1 = await agent.run('Durable turn', conversation_id='conv-wl')
    entries_before = await mem_store.read('conv-wl')
    assert len(entries_before) == 1

    side = await agent.run_ephemeral('Side check', conversation=turn1.conversation, tools='all')
    assert side.output == 'ok'
    assert await mem_store.read('conv-wl') == entries_before
    assert await mem_store.read(side.conversation_id) == []

    # WorkspaceWorkLogStore also does not attempt to write into a ReadOnlyWorkspace under `tools='read_only'`.
    ws_agent = Agent(
        TestModel(call_tools=[], custom_output_text='ws-ok'),
        capabilities=[LocalWorkspace(tmp_path), WorkLog(WorkspaceWorkLogStore())],
    )
    side_ro = await ws_agent.run_ephemeral('Read-only side check', tools='read_only')
    assert side_ro.output == 'ws-ok'
    assert not (tmp_path / '.pydantic-ai-harness').exists()


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_coder_ephemeral_read_only_reads_files_and_blocks_writes_and_shell(tmp_path: Path):
    """On a `Coder` agent, `tools='read_only'` exposes read-only file tools, blocks writes/shell/delegation, and keeps history/persistence clean."""
    target = tmp_path / 'config.py'
    target.write_text('class Settings:\n    extra = "forbid"\n')

    step_store = InMemoryStepStore()
    seen_tool_names: list[list[str]] = []

    def coder_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_names = [t.name for t in info.function_tools]
        seen_tool_names.append(tool_names)
        if 'read_file' in tool_names and len(messages) == 3:
            return ModelResponse(parts=[ToolCallPart('read_file', {'path': 'config.py'}, tool_call_id='rf1')])
        return ModelResponse(parts=[TextPart('ConfigDict extra="forbid" rejects unknown keys.')])

    agent = Agent(
        FunctionModel(coder_model),
        capabilities=[
            LocalWorkspace(tmp_path),
            Coder(repo_context=False),
            StepPersistence(store=step_store, capture_frontier=True),
        ],
    )

    # Turn 1 (durable)
    turn1 = await agent.run(
        'Start work',
        conversation_id='conv-coder',
        model=TestModel(call_tools=[], custom_output_text='started'),
    )
    runs_after_turn1 = await step_store.list_runs()
    assert len(runs_after_turn1) == 1

    # Ephemeral turn with `tools='read_only'` reads config.py, cannot see write_file / edit_file / shell / delegate_task.
    side = await agent.run_ephemeral(
        'What does extra="forbid" do in config.py?',
        conversation=turn1.conversation,
        tools='read_only',
    )
    assert side.output == 'ConfigDict extra="forbid" rejects unknown keys.'
    assert len(seen_tool_names) == 2
    exposed = set(seen_tool_names[0])
    assert {'read_file', 'list_files', 'grep'}.issubset(exposed)
    assert exposed.isdisjoint({'write_file', 'edit_file', 'create_directory', 'shell', 'delegate_task'})

    # Ephemeral exchange includes the read_file tool call + result reading config.py, while durable history has none.
    ephemeral_msgs = side.ephemeral_messages()
    assert len(ephemeral_msgs) == 4
    assert 'extra = "forbid"' in str(ephemeral_msgs[2])
    assert side.all_messages() == turn1.all_messages()
    assert await step_store.list_runs() == runs_after_turn1

    # Ephemeral turn with default `tools='none'` exposes zero tools on Coder.
    seen_tool_names.clear()
    side_none = await agent.run_ephemeral('Quick question', conversation=turn1.conversation)
    assert seen_tool_names == [[]]
    assert side_none.all_messages() == turn1.all_messages()
    assert await step_store.list_runs() == runs_after_turn1


async def test_ephemeral_record_summary_with_summarizing_compaction():
    """A recorded host note enters compaction as framed data, while raw side-turn messages never do."""
    summarizer_inputs: list[str] = []

    def summarizer_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        summarizer_inputs.append(str(messages))
        return ModelResponse(parts=[TextPart('Compact summary.')])

    agent = Agent(
        TestModel(call_tools=[], custom_output_text='Answer.'),
        capabilities=[
            SummarizingCompaction(
                model=FunctionModel(summarizer_model),
                max_messages=2,
                keep_messages=1,
                keep_user_messages=False,
            )
        ],
    )

    turn1 = await agent.run('Main task prompt')

    # Discarded side turn does not appear in the next compaction triggered on the main conversation.
    side_discarded = await agent.run_ephemeral('Secret side question', conversation=turn1.conversation)
    summarizer_inputs.clear()
    await agent.run('Next main turn', conversation=side_discarded.conversation)
    assert len(summarizer_inputs) == 1
    assert 'Main task prompt' in summarizer_inputs[0]
    assert 'Secret side question' not in summarizer_inputs[0]

    # Recorded host note DOES enter compaction as framed data, while the raw side question does not.
    side_noted = await agent.run_ephemeral(
        'Noted side question',
        conversation=turn1.conversation,
        record_summary='Schema forbids unknown fields.',
    )
    assert isinstance(side_noted.all_messages()[-1], ModelRequest)
    assert isinstance(side_noted.all_messages()[-1].parts[0], EphemeralTurnSummaryPart)

    summarizer_inputs.clear()
    await agent.run('Next main turn after note', conversation=side_noted.conversation)
    assert len(summarizer_inputs) == 1
    assert 'Schema forbids unknown fields.' in summarizer_inputs[0]
    assert 'Noted side question' not in summarizer_inputs[0]
