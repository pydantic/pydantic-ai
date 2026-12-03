"""`AbstractAgent.run_ephemeral()` under `DBOSDurability` (sqlite): child-workflow context and recovery replay.

Not VCR tests: the behavior under test is `RunContext.ephemeral` and `ephemeral_grounding_conversation_id`
crossing a DBOS child-workflow boundary and deterministic step replay on workflow recovery.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator

import pytest

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    Tool,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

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
        'name': 'pydantic_dbos_ephemeral',
        'system_database_url': f'sqlite:///{dbos_sqlite_file}',
        'enable_otlp': False,
    }
    dbos = DBOS(config=dbos_config)
    DBOS.launch()
    try:
        yield dbos
    finally:
        DBOS.destroy()


class _ProcessCrash(BaseException):
    """Stands in for the process dying: DBOS leaves the workflow `PENDING` for recovery."""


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
