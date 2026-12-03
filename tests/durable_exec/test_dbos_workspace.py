"""Workspaces under `DBOSDurability`, against a real DBOS runtime (sqlite).

Not VCR tests: the behavior under test is where each workspace call runs (a DBOS step, or directly
inside one) and what a forked re-execution replays, which only the DBOS system database can show.
The shared scenarios live in `workspace_scenarios.py`; this module runs them in a DBOS workflow and
adds what only DBOS has.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator
from typing import Any

import anyio
import pytest
from inline_snapshot import snapshot

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    Tool,
    ToolCallPart,
    ToolOutput,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.capabilities import SetToolMetadata
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from ..workspace_fakes import InMemoryProvider
from .workspace_scenarios import SCENARIOS, Check, ScenarioFailed, cases, scenario_agents

try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('DBOS is not installed', allow_module_level=True)


pytestmark = pytest.mark.xdist_group(name='dbos')


@pytest.fixture(scope='module')
async def dbos(tmp_path_factory: pytest.TempPathFactory) -> AsyncGenerator[DBOS]:
    # An async module-scoped fixture keeps one event loop for the module: DBOS binds its async
    # machinery to the loop it is launched under, and a per-test loop would leave it on a closed one.
    dbos_sqlite_file = tmp_path_factory.mktemp('dbos') / 'dbostest.sqlite'
    dbos_config: DBOSConfig = {
        'name': 'pydantic_dbos_workspace_tests',
        'system_database_url': f'sqlite:///{dbos_sqlite_file}',
        'enable_otlp': False,
    }
    dbos = DBOS(config=dbos_config)
    DBOS.launch()
    try:
        yield dbos
    finally:
        DBOS.destroy()


# Function tools run inline in the workflow, so only a step may reach the environment.
provider = InMemoryProvider(in_unit=lambda: DBOS.step_id is not None)
agents = scenario_agents(DBOSDurability, prefix='dbos_', provider=provider)


@DBOS.workflow()
async def scenario_workflow(name: str, arg: str | None) -> Any:
    workflow_id = DBOS.workflow_id
    assert workflow_id is not None
    return await SCENARIOS[name](agents, arg, workflow_id)


async def run_scenario(name: str, arg: str | None) -> Any:
    try:
        return await scenario_workflow(name, arg)
    except Exception as error:
        raise ScenarioFailed(type(error).__name__, str(error)) from error


@pytest.mark.parametrize('check', cases())
async def test_workspace_scenario(dbos: DBOS, check: Check) -> None:
    provider.reset()
    await check(run_scenario, agents)


async def test_dbos_workspace_calls_are_steps_and_a_fork_replays_them(dbos: DBOS) -> None:
    provider.reset()
    workflow_id = f'workspace-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id):
        output = await scenario_workflow('fresh', None)
    assert provider.log == ['create:env-1']
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert [step['function_name'] for step in steps] == snapshot(
        [
            'dbos_fresh__capability__workspace.call',
            'dbos_fresh__capability__workspace.call',
            'dbos_fresh__model.request',
            'dbos_fresh__capability__workspace.call',
            'dbos_fresh__capability__workspace.call',
            'dbos_fresh__capability__workspace.call',
            'dbos_fresh__capability__workspace.call',
            'dbos_fresh__model.request',
            'dbos_fresh__capability__workspace.call',
            'dbos_fresh__capability__workspace.call',
        ]
    )

    # Re-execute the workflow function from its last step, the way recovery does: every earlier
    # step replays its recorded output, `ensure` included, so the rebuilt workspace attaches to the
    # environment the original run created instead of creating another.
    handle = await DBOS.fork_workflow_async(workflow_id, len(steps))
    assert await handle.get_result() == output
    assert provider.log == ['create:env-1', 'attach:env-1']
    assert list(provider.environments) == ['env-1']


class _ProcessCrash(BaseException):
    """Stands in for the process dying: DBOS leaves the workflow `PENDING` for recovery."""


right_done: anyio.Event
crash_left: bool


async def left(ctx: RunContext[None]) -> str:
    global crash_left
    await ctx.workspace.write_text('left.txt', 'left')
    # Only returns if `right` runs while `left` is still running.
    with anyio.fail_after(5):
        await right_done.wait()
    content = await ctx.workspace.read_text('left.txt')
    if crash_left:
        crash_left = False
        raise _ProcessCrash
    return content


async def right(ctx: RunContext[None]) -> str:
    await ctx.workspace.write_text('right.txt', 'right')
    content = await ctx.workspace.read_text('right.txt')
    right_done.set()
    return content


plain_calls: list[str] = []


async def plain(ctx: RunContext[None]) -> str:
    plain_calls.append('plain')
    return await ctx.workspace.read_text('left.txt')


child_workflow: dict[str, Any] = {'child_workflow': {}}
parallel_agent = Agent(
    TestModel(call_tools=['left', 'right', 'plain']),
    name='dbos_parallel',
    output_type=ToolOutput(bool),
    tools=[Tool(left, metadata={'dbos': child_workflow}), right, Tool(plain, metadata={'dbos': child_workflow})],
    capabilities=[
        provider.capability(),
        SetToolMetadata(tools=['right'], dbos=child_workflow),
        SetToolMetadata(tools=['plain'], dbos={}),
        DBOSDurability(),
    ],
)


@DBOS.workflow()
async def parallel_workflow() -> list[Any]:
    result = await parallel_agent.run('Use the tools.')
    return [
        part.content for message in result.all_messages() for part in message.parts if part.part_kind == 'tool-return'
    ]


async def test_dbos_child_workflow_tools_run_in_parallel_with_a_workspace(dbos: DBOS) -> None:
    global right_done, crash_left
    right_done, crash_left = anyio.Event(), True
    plain_calls.clear()
    provider.reset()
    workflow_id = f'parallel-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await parallel_workflow()
    # `SetToolMetadata` overrides `plain`'s own metadata, so it runs in the parent workflow, after the others.
    assert plain_calls == []

    # Recovery replays each tool's own recorded workspace results, not what the environment holds now.
    provider.environments['env-1']['/remote/left.txt'] = b'changed'
    workflows = await DBOS.list_workflows_async(workflow_id_prefix=workflow_id)
    for workflow in workflows:
        if workflow.workflow_id != workflow_id and workflow.status == 'PENDING':
            await DBOS.resume_workflow_async(workflow.workflow_id)
    handle = await DBOS.resume_workflow_async(workflow_id)
    assert await handle.get_result() == snapshot(['left', 'right', 'changed', 'Final result processed.'])
    assert provider.log == snapshot(['create:env-1', 'attach:env-1', 'attach:env-1', 'attach:env-1'])
    # Each child workflow is named by its run and tool call.
    steps = {
        w.workflow_id.removeprefix(f'{workflow_id}-{workflow_id}:1-1-0-').removeprefix(workflow_id): [
            step['function_name'] for step in await dbos.list_workflow_steps_async(w.workflow_id)
        ]
        for w in workflows
    }
    assert steps == snapshot(
        {
            '': [
                'dbos_parallel__capability__workspace.call',
                'dbos_parallel__model.request',
                'dbos_parallel__function_toolset__<agent>.call_tool__child_workflow',
                'DBOS.getResult',
                'dbos_parallel__function_toolset__<agent>.call_tool__child_workflow',
                'DBOS.getResult',
                'dbos_parallel__capability__workspace.call',
                'dbos_parallel__model.request',
            ],
            'pyd_ai_tool_call_id__left': [
                'dbos_parallel__capability__workspace.call',
                'dbos_parallel__capability__workspace.call',
                'dbos_parallel__capability__workspace.call',
            ],
            'pyd_ai_tool_call_id__right': [
                'dbos_parallel__capability__workspace.call',
                'dbos_parallel__capability__workspace.call',
                'dbos_parallel__capability__workspace.call',
            ],
        }
    )


_ephemeral_tool_calls: list[tuple[bool, str | None]] = []
_ephemeral_model_calls: int = 0
_ephemeral_attempts: list[tuple[str, str, str, str, str, str, str]] = []
_ephemeral_crash_once: bool = False


def _ephemeral_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    global _ephemeral_model_calls
    _ephemeral_model_calls += 1
    last = messages[-1]
    if isinstance(last, ModelRequest):
        for part in last.parts:
            if isinstance(part, ToolReturnPart):
                prefix = 'durable' if part.tool_call_id == 'c-durable' else 'side'
                return ModelResponse(parts=[TextPart(f'{prefix}:{part.content}')])
        if isinstance(last.parts[0], UserPromptPart):
            if last.parts[0].content == 'Durable turn':
                return ModelResponse(parts=[ToolCallPart('read_item', {}, tool_call_id='c-durable')])
            if last.parts[0].content == 'Side check':
                assert [t.name for t in info.function_tools] == ['read_item']
                return ModelResponse(parts=[ToolCallPart('read_item', {}, tool_call_id='c-side')])
            if last.parts[0].content == 'Standalone check':
                assert (info.model_settings or {}).get('tool_choice') == 'none'
                return ModelResponse(parts=[TextPart('standalone-ok')])
    return ModelResponse(parts=[TextPart('unexpected')])  # pragma: no cover


async def _dbos_read_item(ctx: RunContext[None]) -> str:
    _ephemeral_tool_calls.append((ctx.ephemeral, ctx.ephemeral_grounding_conversation_id))
    return f'{ctx.ephemeral}:{ctx.ephemeral_grounding_conversation_id}'


def _dbos_write_item() -> str:
    return 'wrote'  # pragma: no cover


_dbos_ephemeral_agent: Agent[None, str] = Agent(
    FunctionModel(_ephemeral_model_fn),
    name='dbos_ephemeral',
    deps_type=type(None),
    tools=[
        Tool(_dbos_read_item, name='read_item', metadata={'dbos': {'child_workflow': {}}}),
        Tool(_dbos_write_item, name='write_item'),
    ],
    capabilities=[DBOSDurability()],
)


@DBOS.workflow()
async def _ephemeral_dbos_workflow() -> tuple[str, str, str, str, str, str, str]:
    global _ephemeral_crash_once
    turn1 = await _dbos_ephemeral_agent.run('Durable turn')
    side_grounded = await _dbos_ephemeral_agent.run_ephemeral(
        'Side check',
        conversation=turn1.conversation,
        tools=['read_item'],
        record_summary=True,
    )
    assert len(side_grounded.new_messages()) == 1
    assert side_grounded.conversation.conversation_id == turn1.conversation.conversation_id

    side_standalone = await _dbos_ephemeral_agent.run_ephemeral(
        'Standalone check', record_summary=lambda _: 'Host note'
    )
    assert len(side_standalone.new_messages()) == 1
    note = side_standalone.new_messages()[0]
    assert note.timestamp is not None

    summary = (
        turn1.output,
        side_grounded.output,
        turn1.conversation.conversation_id,
        side_standalone.run_id,
        side_standalone.side_conversation_id,
        side_standalone.conversation.conversation_id,
        note.timestamp.isoformat(),
    )
    _ephemeral_attempts.append(summary)
    if _ephemeral_crash_once:
        _ephemeral_crash_once = False
        raise _ProcessCrash

    return summary


@pytest.mark.moves_cache_prefix(reason="tests `tools=['read_item']` narrowing tools on a grounded ephemeral turn")
async def test_dbos_durability_run_ephemeral_propagates_context_and_replays(dbos: DBOS) -> None:
    """`run_ephemeral()` under `DBOSDurability` propagates `ctx.ephemeral` and replays deterministically on recovery."""
    global _ephemeral_crash_once, _ephemeral_model_calls
    _ephemeral_tool_calls.clear()
    _ephemeral_attempts.clear()
    _ephemeral_model_calls = 0
    _ephemeral_crash_once = True

    workflow_id = f'ephemeral-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await _ephemeral_dbos_workflow()

    # Both turns executed once before the simulated process crash, with expected `ephemeral` + grounding ID.
    assert _ephemeral_model_calls == 5
    assert len(_ephemeral_tool_calls) == 2
    assert _ephemeral_tool_calls[0] == (False, None)
    assert _ephemeral_tool_calls[1][0] is True
    grounding_cid = _ephemeral_tool_calls[1][1]
    assert grounding_cid is not None

    # Resuming replays the recorded DBOS steps without re-running model or tool steps, yielding identical IDs/timestamps.
    handle = await DBOS.resume_workflow_async(workflow_id)
    result = await handle.get_result()
    assert _ephemeral_model_calls == 5
    assert len(_ephemeral_tool_calls) == 2
    assert len(_ephemeral_attempts) == 2
    assert _ephemeral_attempts[1] == _ephemeral_attempts[0] == result
    durable_out, side_out, turn1_cid, run_id, side_cid, durable_cid, note_ts = result
    assert turn1_cid == grounding_cid
    assert durable_out == 'durable:False:None'
    assert side_out == f'side:True:{turn1_cid}'
    assert side_cid != durable_cid
    assert run_id and note_ts
