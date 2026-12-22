"""Usage a durable unit's context records reaches the run exactly once, on the first run and on replay (#16262, #19219).

A unit that delegates with `usage=ctx.usage` spends the delegate's requests and tokens inside the unit. The
unit records what its own context added and the container applies that record unless the body already wrote
to the run's live `RunUsage`. These tests run against real DBOS on SQLite; the models are `FunctionModel`s,
so no provider request is made and the recorded steps and totals are what is pinned.
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from collections.abc import AsyncGenerator
from typing import Any

import pytest

# Skips only when `dbos` itself is missing, so an import below that a supported `dbos` version lacks fails loudly.
pytest.importorskip('dbos')

from dbos import DBOS, DBOSConfig, SetWorkflowID

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, durable_operation
from pydantic_ai.durable_exec.dbos import DBOSDurability
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets import DynamicToolset, FunctionToolset
from pydantic_ai.usage import RequestUsage, RunUsage, UsageLimits
from tests._inline_snapshot import snapshot


@pytest.fixture(scope='module')
async def dbos(tmp_path_factory: pytest.TempPathFactory) -> AsyncGenerator[DBOS]:
    dbos_sqlite_file = tmp_path_factory.mktemp('dbos') / 'unit_usage.sqlite'
    config: DBOSConfig = {
        'name': 'pydantic_dbos_unit_usage_tests',
        'system_database_url': f'sqlite:///{dbos_sqlite_file}',
    }
    instance = DBOS(config=config)
    DBOS.launch()
    try:
        yield instance
    finally:
        DBOS.destroy()


def _show(usage: RunUsage) -> str:
    return f'req={usage.requests} in={usage.input_tokens} out={usage.output_tokens} tools={usage.tool_calls}'


async def _fork_from_last_step(workflow_id: str) -> str:
    steps = await DBOS.list_workflow_steps_async(workflow_id)
    fork = await DBOS.fork_workflow_async(workflow_id, steps[-1]['function_id'])
    return await fork.get_result()


# --- Parallel capability operations (#19219) ---

_ops_entered = 0
_ops_release = asyncio.Event()


async def _overlapping_delegate_model(messages: list[Any], info: AgentInfo) -> ModelResponse:
    global _ops_entered
    _ops_entered += 1
    if _ops_entered == 3:
        _ops_release.set()
    await _ops_release.wait()
    return ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=100))


_ops_delegate = Agent(FunctionModel(_overlapping_delegate_model), name='ops_delegate')


class _AskThree(AbstractCapability[None]):
    id = 'ask_three_unit_usage'

    async def before_run(self, ctx: RunContext[None]) -> None:
        await asyncio.gather(self.ask(ctx), self.ask(ctx), self.ask(ctx))

    @durable_operation('ask')
    async def ask(self, ctx: RunContext[None]) -> None:
        await _ops_delegate.run('go', usage=ctx.usage)


def _lead_model(messages: list[Any], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(input_tokens=1))


_parallel_ops_agent = Agent(
    FunctionModel(_lead_model),
    name='parallel_ops_lead',
    deps_type=type(None),
    capabilities=[_AskThree(), DBOSDurability()],
)


@DBOS.workflow()
async def _parallel_ops_workflow() -> str:
    return _show((await _parallel_ops_agent.run('go')).usage)


async def test_dbos_parallel_durable_operations_replay_the_first_run_total(dbos: DBOS) -> None:
    """Three overlapping operations' usage replays exactly, fork after fork (#19219).

    The delegate model holds every operation inside its run until all three are in, so their usage lands
    on one shared `RunUsage` at the same time on the first run. Each fork then replays the operations from
    their recorded results; on the code before the fix the total varied between forks.
    """
    global _ops_entered
    _ops_entered = 0
    _ops_release.clear()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        handle = await DBOS.start_workflow_async(_parallel_ops_workflow)
        first = await handle.get_result()
    assert first == snapshot('req=4 in=301 out=0 tools=0')
    for _ in range(8):
        assert await _fork_from_last_step(workflow_id) == first


# --- A dynamic-toolset tool that delegates (#16262) ---


def _delegate_model(messages: list[Any], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=100, output_tokens=10))


_dynamic_delegate = Agent(FunctionModel(_delegate_model), name='dynamic_delegate')


def _dynamic_lead_model(messages: list[Any], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1 and any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
        return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(input_tokens=1))
    return ModelResponse(parts=[ToolCallPart('ask', {}, tool_call_id='ask-1')], usage=RequestUsage(input_tokens=1))


def _dynamic_agent(name: str) -> Agent[None, str]:
    tools = FunctionToolset[None](id='delegate_tools')

    @tools.tool
    async def ask(ctx: RunContext[None]) -> str:
        return (await _dynamic_delegate.run('go', usage=ctx.usage)).output

    return Agent(
        FunctionModel(_dynamic_lead_model),
        name=name,
        deps_type=type(None),
        toolsets=[DynamicToolset(lambda ctx: tools, id='dyn_delegate')],
        capabilities=[DBOSDurability()],
    )


_dynamic_agent_instance = _dynamic_agent('dynamic_delegate_lead')


@DBOS.workflow()
async def _dynamic_delegate_workflow() -> str:
    return _show((await _dynamic_agent_instance.run('go')).usage)


async def test_dbos_dynamic_tool_delegate_usage_survives_replay(dbos: DBOS) -> None:
    """A dynamic-toolset tool's delegate usage reaches the run on the first run and on replay (#16262).

    Before the fix the tool ran as a unit whose recorded result carried no usage, so a fork replaying it
    counted only the lead's own request.
    """
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        handle = await DBOS.start_workflow_async(_dynamic_delegate_workflow)
        first = await handle.get_result()
    assert first == snapshot('req=3 in=102 out=10 tools=1')
    for _ in range(4):
        assert await _fork_from_last_step(workflow_id) == first


class _ProcessCrash(BaseException):
    """Leaves the workflow pending, as a dead process does."""


_dynamic_crash_armed = threading.Event()


@DBOS.workflow()
async def _dynamic_crash_workflow() -> str:
    outcome = _show((await _dynamic_agent_instance.run('go')).usage)
    if _dynamic_crash_armed.is_set():
        _dynamic_crash_armed.clear()
        raise _ProcessCrash
    return outcome


async def test_dbos_unit_usage_recorded_before_the_patch_replays_as_it_ran(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workflow recorded before the unit-usage patch recovers without applying recorded usage.

    Faking `DBOS.patch_async` to answer `False` stands in for code that never asked the marker: the first
    run counts the delegate live, and recovery — which finds no marker step where the patched code probes
    for one — takes the old path and loses it, through exactly the steps recorded. A workflow started with
    the patch recovers through its marker and keeps the total.
    """

    async def before_the_patch(patch_name: str) -> bool:
        return False

    async def start_and_crash() -> str:
        workflow_id = str(uuid.uuid4())
        _dynamic_crash_armed.set()
        with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
            await _dynamic_crash_workflow()
        return workflow_id

    monkeypatch.setattr(DBOS, 'patch_async', before_the_patch)
    unpatched_id = await start_and_crash()
    monkeypatch.undo()
    patched_id = await start_and_crash()
    unpatched_steps = [s['function_name'] for s in await dbos.list_workflow_steps_async(unpatched_id)]

    unpatched = await (await DBOS.resume_workflow_async(unpatched_id)).get_result()
    patched = await (await DBOS.resume_workflow_async(patched_id)).get_result()

    assert unpatched == snapshot('req=2 in=2 out=0 tools=1')
    assert patched == snapshot('req=3 in=102 out=10 tools=1')
    assert [s['function_name'] for s in await dbos.list_workflow_steps_async(unpatched_id)] == unpatched_steps


# --- Overlapping units where one writes `ctx.usage` by hand ---

_overlap: dict[str, Any] = {}


def _fresh_overlap() -> None:
    _overlap.update(b_in=asyncio.Event(), wrote=asyncio.Event(), b_done=asyncio.Event(), done=set())


async def _b_body() -> None:
    if 'b' in _overlap['done']:
        return
    _overlap['done'].add('b')
    _overlap['b_in'].set()
    await _overlap['wrote'].wait()
    _overlap['b_done'].set()


async def _a_body(ctx: RunContext[None]) -> None:
    first = 'a' not in _overlap['done']
    _overlap['done'].add('a')
    if first:
        await _overlap['b_in'].wait()
    ctx.usage.incr(RunUsage(requests=1, input_tokens=1000))
    _overlap['wrote'].set()
    if first:
        await _overlap['b_done'].wait()


class _OverlapOps(AbstractCapability[None]):
    id = 'overlap_ops_unit_usage'

    async def before_run(self, ctx: RunContext[None]) -> None:
        await asyncio.gather(self.op(ctx, 'b'), self.op(ctx, 'a'))

    @durable_operation('op')
    async def op(self, ctx: RunContext[None], which: str) -> None:
        await (_b_body() if which == 'b' else _a_body(ctx))


_overlap_ops_agent = Agent(
    FunctionModel(_lead_model),
    name='overlap_ops_lead',
    deps_type=type(None),
    capabilities=[_OverlapOps(), DBOSDurability()],
)


def _both_lead_model(messages: list[Any], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1 and any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
        return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(input_tokens=1))
    return ModelResponse(
        parts=[ToolCallPart('b', {}, tool_call_id='b'), ToolCallPart('a', {}, tool_call_id='a')],
        usage=RequestUsage(input_tokens=1),
    )


def _overlap_tools(names: str) -> FunctionToolset[None]:
    ts = FunctionToolset[None]()

    async def b(ctx: RunContext[None]) -> str:
        await _b_body()
        return 'b'

    async def a(ctx: RunContext[None]) -> str:
        await _a_body(ctx)
        return 'a'

    for name in names:
        ts.add_function({'a': a, 'b': b}[name], takes_ctx=True)
    return ts


_both_tools_agent = Agent(
    FunctionModel(_both_lead_model),
    name='overlap_both_lead',
    deps_type=type(None),
    toolsets=[DynamicToolset(lambda ctx: _overlap_tools('ab'), id='overlap_dyn')],
    capabilities=[DBOSDurability()],
)
_mixed_tools_agent = Agent(
    FunctionModel(_both_lead_model),
    name='overlap_mixed_lead',
    deps_type=type(None),
    toolsets=[DynamicToolset(lambda ctx: _overlap_tools('b'), id='overlap_dyn_b'), _overlap_tools('a')],
    capabilities=[DBOSDurability()],
)


@DBOS.workflow()
async def _overlap_workflow(which: str) -> str:
    agent = {'ops': _overlap_ops_agent, 'both': _both_tools_agent, 'mixed': _mixed_tools_agent}[which]
    return _show((await agent.run('go')).usage)


async def _start_overlap(which: str) -> tuple[str, str]:
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        handle = await DBOS.start_workflow_async(_overlap_workflow, which)
        first = await handle.get_result()
    return workflow_id, first


async def _unit_step_ids(workflow_id: str) -> list[int]:
    steps = await DBOS.list_workflow_steps_async(workflow_id)
    return [
        s['function_id']
        for s in steps
        if 'call_tool' in s['function_name'] or '__op' in s['function_name'] or s['function_name'].endswith('op')
    ]


async def test_dbos_plain_tool_hand_write_beside_dynamic_tool_counts_once_on_replay(dbos: DBOS) -> None:
    """Guard: a plain function tool's hand write beside a dynamic-toolset tool counts once on a full replay.

    The plain tool runs inline in the workflow and writes `ctx.usage` by hand while the dynamic tool's unit
    runs. The unit records only what its own context recorded, so the hand write is not replayed with it.
    This passes on the code before the fix and fails if tool units claim the unattributed change.
    """
    _fresh_overlap()
    workflow_id, first = await _start_overlap('mixed')
    assert first == snapshot('req=3 in=1002 out=0 tools=2')
    for _ in range(3):
        assert await _fork_from_last_step(workflow_id) == first


async def test_dbos_dynamic_tools_recovered_after_only_one_finished_count_once(dbos: DBOS) -> None:
    """Guard: two dynamic-toolset tools recovered after only the other finished count the hand write once.

    One tool replayed from its record applies only what its own context recorded; the other reruns live and
    writes by hand again. This passes on the code before the fix and fails if tool units claim the
    unattributed change.
    """
    _fresh_overlap()
    workflow_id, first = await _start_overlap('both')
    assert first == snapshot('req=3 in=1002 out=0 tools=2')
    units = await _unit_step_ids(workflow_id)
    assert len(units) == 2
    for _ in range(3):
        fork = await DBOS.fork_workflow_async(workflow_id, units[1])
        assert await fork.get_result() == first


class _WriterWaiterOps(AbstractCapability[None]):
    id = 'writer_waiter_ops_unit_usage'

    async def before_run(self, ctx: RunContext[None]) -> None:
        await asyncio.gather(self.op(ctx, 'waiter'), self.op(ctx, 'writer'))

    @durable_operation('op')
    async def op(self, ctx: RunContext[None], which: str) -> None:
        if which == 'writer':
            ctx.usage.incr(RunUsage(requests=1, input_tokens=1000))
            return
        # Poll the shared usage until the writer's write lands: still running when it does.
        while ctx.usage.input_tokens < 1000:  # real-wait: on a partial replay the writer's step replays
            # from its record without running its body, so no event fires when its usage applies
            await asyncio.sleep(0)


_writer_waiter_agent = Agent(
    FunctionModel(_lead_model),
    name='writer_waiter_lead',
    deps_type=type(None),
    capabilities=[_WriterWaiterOps(), DBOSDurability()],
)


@DBOS.workflow()
async def _writer_waiter_workflow() -> str:
    return _show((await _writer_waiter_agent.run('go')).usage)


async def test_dbos_partial_recovery_then_full_replay_matches_the_first_run(dbos: DBOS) -> None:
    """A fork that replays the writer while the waiter reruns, forked again, lands on the first run's total.

    The writer operation writes `ctx.usage` by hand and finishes first, claiming its write; the waiter
    operation is still running on the shared usage when the writer's record is applied on the partial
    fork. That application must be credited to the waiter\'s own record, or the waiter claims the
    writer\'s 1000 tokens again and a later full replay counts them twice. The intermediate fork's
    total is the same either way; only the fork from it tells.
    """
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        handle = await DBOS.start_workflow_async(_writer_waiter_workflow)
        first = await handle.get_result()
    assert first == snapshot('req=2 in=1001 out=0 tools=0')
    units = await _unit_step_ids(workflow_id)
    assert len(units) == 2
    # units[0] is the waiter's step, dispatched first: fork there so the waiter reruns live while the
    # writer's recorded result replays and applies under it.
    partial = await DBOS.fork_workflow_async(workflow_id, units[0])
    assert await partial.get_result() == first
    for _ in range(3):
        assert await _fork_from_last_step(partial.workflow_id) == first


# --- Child-workflow usage over a limit (#19218) ---

_child_limit_crash_armed = threading.Event()


def _child_limit_delegate_model(messages: list[Any], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=100))


_child_limit_delegate = Agent(FunctionModel(_child_limit_delegate_model), name='child_limit_delegate')


def _child_limit_lead_model(messages: list[Any], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[
            ToolCallPart('in_child', {}, tool_call_id='child-1'),
            ToolCallPart('in_parent', {}, tool_call_id='parent-1'),
            ToolCallPart('finish', {}, tool_call_id='finish-1'),
        ],
        usage=RequestUsage(input_tokens=1),
    )


def _build_child_limit_agent() -> Agent[None, str]:
    from pydantic_ai import ToolOutput

    def finish() -> str:
        return 'done'

    tools = FunctionToolset[None](id='child_limit_tools')

    @tools.tool(metadata={'dbos': {'child_workflow': {}}})
    async def in_child(ctx: RunContext[None]) -> str:
        return (await _child_limit_delegate.run('go', usage=ctx.usage)).output

    @tools.tool
    async def in_parent(ctx: RunContext[None]) -> str:
        return (await _child_limit_delegate.run('go', usage=ctx.usage)).output

    return Agent(
        FunctionModel(_child_limit_lead_model),
        name='child_limit_lead',
        deps_type=type(None),
        toolsets=[tools],
        output_type=ToolOutput(finish, name='finish'),
        capabilities=[DBOSDurability()],
    )


_child_limit_agent = _build_child_limit_agent()
_CHILD_LIMITS = UsageLimits(input_tokens_limit=150)


@DBOS.workflow()
async def _child_limit_workflow() -> str:
    outcome = _show((await _child_limit_agent.run('go', usage_limits=_CHILD_LIMITS)).usage)
    if _child_limit_crash_armed.is_set():
        _child_limit_crash_armed.clear()
        raise _ProcessCrash
    return outcome


async def _start_child_limit_and_crash() -> str:
    workflow_id = str(uuid.uuid4())
    _child_limit_crash_armed.set()
    with SetWorkflowID(workflow_id):
        with pytest.raises(_ProcessCrash):
            await _child_limit_workflow()
    return workflow_id


async def test_dbos_child_workflow_over_the_limit_recovers_without_raising(dbos: DBOS) -> None:
    """A run a child workflow carries over its input limit recovers without raising (#19218).

    The first execution completes over the limit (101 merged from the child, then a plain tool's delegate
    taking it to 201, both under no merge-time check before the patch's second half shipped — the merge
    checked and raised on recovery). With the check moved to the next model request, recovery replays
    the recorded results and completes, as a plain run over its limit on its last steps does.
    """
    workflow_id = await _start_child_limit_and_crash()
    recovered = await (await DBOS.resume_workflow_async(workflow_id)).get_result()
    assert recovered == snapshot('req=3 in=201 out=0 tools=2')


async def test_dbos_child_workflow_over_the_limit_before_the_patch_still_checks_at_the_merge(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the unit-usage patch, the limits are still checked as a child's recorded usage merges (#19218).

    Faking only this patch's answer stands in for code that never asked it: the child-workflow patch
    records its own marker and the usage still merges, but the merge checks the limits it carried the
    run over and raises there, instead of leaving the check to the next model request.
    """
    from pydantic_ai.exceptions import UsageLimitExceeded

    real_patch_async = DBOS.patch_async

    async def before_the_unit_usage_patch(patch_name: str) -> bool:
        if patch_name == 'pydantic_ai:unit_usage':
            return False
        return await real_patch_async(patch_name)

    monkeypatch.setattr(DBOS, 'patch_async', before_the_unit_usage_patch)
    with SetWorkflowID(str(uuid.uuid4())), pytest.raises(UsageLimitExceeded, match='input_tokens_limit'):
        await _child_limit_workflow()


# --- Regression guards from review (manager scripts, 2026-12-21) ---


class _AskOneOp(AbstractCapability[None]):
    id = 'ask_one_unit_usage'

    async def before_run(self, ctx: RunContext[None]) -> None:
        await self.ask(ctx)

    @durable_operation('ask')
    async def ask(self, ctx: RunContext[None]) -> None:
        await _dynamic_delegate.run('go', usage=ctx.usage)


_pre_patch_op_agent = Agent(
    FunctionModel(_lead_model),
    name='pre_patch_op_lead',
    deps_type=type(None),
    capabilities=[_AskOneOp(), DBOSDurability()],
)
_pre_patch_crash_armed = threading.Event()


@DBOS.workflow()
async def _pre_patch_op_workflow() -> str:
    outcome = _show((await _pre_patch_op_agent.run('go')).usage)
    if _pre_patch_crash_armed.is_set():
        _pre_patch_crash_armed.clear()
        raise _ProcessCrash
    return outcome


async def test_dbos_capability_operation_recorded_before_the_patch_keeps_its_usage_on_recovery(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A capability operation's usage recorded before the patch still applies on recovery, as on main.

    Faking only this patch's answer records a history with no marker step for it; recovery takes the
    unpatched path — record the delta when nothing changed on the shared usage while the unit ran —
    and lands on the first run's total instead of dropping the delegate's usage.
    """
    real_patch_async = DBOS.patch_async

    async def before_the_unit_usage_patch(patch_name: str) -> bool:
        if patch_name == 'pydantic_ai:unit_usage':
            return False
        return await real_patch_async(patch_name)

    monkeypatch.setattr(DBOS, 'patch_async', before_the_unit_usage_patch)
    workflow_id = str(uuid.uuid4())
    _pre_patch_crash_armed.set()
    with SetWorkflowID(workflow_id):
        with pytest.raises(_ProcessCrash):
            await _pre_patch_op_workflow()
    monkeypatch.undo()
    recovered = await (await DBOS.resume_workflow_async(workflow_id)).get_result()
    assert recovered == snapshot('req=2 in=101 out=10 tools=0')


def _nested_lead_model(messages: list[Any], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1 and any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
        return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(input_tokens=1))
    return ModelResponse(
        parts=[ToolCallPart('ask', {'n': i}, tool_call_id=f'c{i}') for i in range(3)],
        usage=RequestUsage(input_tokens=1),
    )


_nested_ran: list[int] = []


def _build_nested_agent(workspace_dir: Any) -> Agent[None, str]:
    from pydantic_ai.capabilities import LocalWorkspace

    tools = FunctionToolset[None](id='nested_dyn')

    @tools.tool
    async def ask(ctx: RunContext[None], n: int) -> str:
        _nested_ran.append(n)
        return (await _dynamic_delegate.run('go', usage=ctx.usage)).output

    return Agent(
        FunctionModel(_nested_lead_model),
        name='nested_lead',
        deps_type=type(None),
        toolsets=[DynamicToolset(lambda ctx: tools, id='nested_dyn_ts')],
        capabilities=[LocalWorkspace(workspace_dir), DBOSDurability()],
    )


_nested_agent: Agent[None, str] | None = None


@DBOS.workflow()
async def _nested_workflow() -> str:
    assert _nested_agent is not None
    return _show((await _nested_agent.run('go')).usage)


async def test_dbos_nested_units_replay_the_inner_delegate_usage(dbos: DBOS, tmp_path: Any) -> None:
    """With a workspace attached, each call's unit wraps the dynamic toolset's step; replay keeps the delegates.

    DBOS runs each tool call as a unit of its own around the dynamic toolset's step. Only the inner unit
    records the delegate's usage, so the outer unit's record must carry it or a replay of the outer unit
    drops it. Before the fix a fork replaying the calls counted only the lead's own requests.
    """
    global _nested_agent
    _nested_ran.clear()
    _nested_agent = _build_nested_agent(tmp_path)
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        handle = await DBOS.start_workflow_async(_nested_workflow)
        first = await handle.get_result()
    assert first == snapshot('req=5 in=302 out=30 tools=3')
    for _ in range(4):
        assert await _fork_from_last_step(workflow_id) == first


def _outer_lead_model(messages: list[Any], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1 and any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
        return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(input_tokens=1))
    return ModelResponse(
        parts=[ToolCallPart('outer', {}, tool_call_id=f'o{i}') for i in range(2)],
        usage=RequestUsage(input_tokens=1),
    )


def _build_outer_agent(workspace_dir: Any, inner: Agent[Any, str]) -> Agent[None, str]:
    from pydantic_ai.capabilities import LocalWorkspace

    tools = FunctionToolset[None](id='outer_tools')

    @tools.tool
    async def outer(ctx: RunContext[None]) -> str:
        return (await inner.run('go', usage=ctx.usage)).output

    return Agent(
        FunctionModel(_outer_lead_model),
        name='outer_lead',
        deps_type=type(None),
        toolsets=[tools],
        capabilities=[LocalWorkspace(workspace_dir), DBOSDurability()],
    )


_outer_agent: Agent[None, str] | None = None


@DBOS.workflow()
async def _outer_workflow() -> str:
    assert _outer_agent is not None
    return _show((await _outer_agent.run('go')).usage)


async def _run_outer_fork_checks(workflow_id: str, first: str) -> None:
    steps = await DBOS.list_workflow_steps_async(workflow_id)
    for _ in range(3):
        assert await _fork_from_last_step(workflow_id) == first
    outer_steps = [s['function_id'] for s in steps if s['function_name'].endswith('concurrent_unit')]
    assert outer_steps
    # Fork at an outer unit: it reruns while its inner step replays from the record.
    fork = await DBOS.fork_workflow_async(workflow_id, outer_steps[0])
    assert await fork.get_result() == first


async def test_dbos_mcp_tool_inside_a_dispatched_unit_replays_its_usage(dbos: DBOS, tmp_path: Any) -> None:
    """An MCP tool call inside a dispatched outer unit keeps its usage on replay (#16262, nested units).

    The outer plain tool is dispatched as a unit of its own around a nested run whose MCP tool call is
    the inner unit; only the inner records, so the outer's record must carry it.
    """
    pytest.importorskip('fastmcp')
    from fastmcp.client.transports import FastMCPTransport

    from pydantic_ai.mcp import MCPToolset
    from tests.mcp_server import mcp as test_mcp_server

    def mcp_model(messages: list[Any], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1 and any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            return ModelResponse(parts=[TextPart('warm')], usage=RequestUsage(input_tokens=10))
        return ModelResponse(
            parts=[ToolCallPart('celsius_to_fahrenheit', {'celsius': 21.0}, tool_call_id='m1')],
            usage=RequestUsage(input_tokens=10),
        )

    inner = Agent(
        FunctionModel(mcp_model),
        name='mcp_inner',
        toolsets=[MCPToolset(FastMCPTransport(test_mcp_server), id='mcp_inner_ts')],
        capabilities=[DBOSDurability()],
    )
    global _outer_agent
    _outer_agent = _build_outer_agent(tmp_path, inner)
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        handle = await DBOS.start_workflow_async(_outer_workflow)
        first = await handle.get_result()
    await _run_outer_fork_checks(workflow_id, first)


async def test_dbos_capability_operation_inside_a_dispatched_unit_replays_its_usage(dbos: DBOS, tmp_path: Any) -> None:
    """A capability operation inside a dispatched outer unit keeps its usage on replay (#16262, nested units)."""
    inner = Agent(
        FunctionModel(_lead_model),
        name='op_inner',
        deps_type=type(None),
        capabilities=[_AskOneOp(), DBOSDurability()],
    )
    global _outer_agent
    _outer_agent = _build_outer_agent(tmp_path, inner)
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        handle = await DBOS.start_workflow_async(_outer_workflow)
        first = await handle.get_result()
    await _run_outer_fork_checks(workflow_id, first)
