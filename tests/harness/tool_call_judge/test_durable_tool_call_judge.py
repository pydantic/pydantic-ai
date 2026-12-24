"""`ToolCallJudge` under a real durable engine: the verdict is recorded, not re-asked."""

from __future__ import annotations

import uuid
from collections.abc import Generator
from pathlib import Path

import anyio
import pytest

try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from tests.dbos_utils import launch_dbos
except ImportError:  # pragma: lax no cover
    pytest.skip('dbos not installed', allow_module_level=True)

from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.tool_call_judge import ToolCallJudge, ToolCallVerdict


@pytest.fixture
def anyio_backend() -> str:
    return 'asyncio'


@pytest.fixture
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    config: DBOSConfig = {
        'name': 'durable_tool_call_judge',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
    }
    instance = launch_dbos(config)
    try:
        yield instance
    finally:
        DBOS.destroy()


_judge_calls = 0
_verdicts: list[ToolCallVerdict] = []


def _judge_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    global _judge_calls
    _judge_calls += 1
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'response': 'no'})])


def _respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del info
    returned = any(
        isinstance(part, ToolReturnPart)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    )
    if returned:
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('issue_refund', {'amount': 10}, tool_call_id='call-1')])


_judge: ToolCallJudge[None] = ToolCallJudge(
    FunctionModel(_judge_respond),
    id='refund-judge',
    tools=['issue_refund'],
    question='Would this refund more than the original charge?',
    on_verdict=_verdicts.append,
)
_agent: Agent[None, str] = Agent(
    FunctionModel(_respond),
    name='durable_judge',
    deps_type=type(None),
    capabilities=[_judge, DBOSDurability[None]()],
)


@_agent.tool_plain
def issue_refund(amount: int) -> str:
    return f'refunded {amount}'


@DBOS.workflow(name='durable_judge')
async def _workflow() -> str:
    return (await _agent.run('refund the customer')).output


_misnamed_agent: Agent[None, str] = Agent(
    FunctionModel(_respond),
    name='misnamed_judge',
    deps_type=type(None),
    capabilities=[
        ToolCallJudge[None](FunctionModel(_judge_respond), id='misnamed', tools=['refund'], question='Harmful?'),
        DBOSDurability[None](),
    ],
)


@_misnamed_agent.tool_plain(name='issue_refund')
def _misnamed_refund(amount: int) -> str:
    return f'refunded {amount}'


@DBOS.workflow(name='misnamed_judge')
async def _misnamed_workflow() -> str:
    return (await _misnamed_agent.run('refund the customer')).output


def test_the_judge_has_no_default_id() -> None:
    """A default would merge two judges on one agent, so durability needs an explicit one."""
    assert ToolCallJudge(FunctionModel(_judge_respond), question='Would this cause harm?').id is None
    assert _judge.id == 'refund-judge'


def test_a_judge_without_an_id_cannot_bind_to_a_durable_agent() -> None:
    with pytest.raises(UserError, match='needs an explicit `id`'):
        Agent(
            FunctionModel(_respond),
            name='unnamed_judge',
            deps_type=type(None),
            capabilities=[
                ToolCallJudge[None](FunctionModel(_judge_respond), question='Would this cause harm?'),
                DBOSDurability[None](),
            ],
        )


@pytest.mark.anyio
async def test_dbos_replays_the_recorded_verdict(dbos: DBOS) -> None:
    """A replay must reuse the recorded verdict: no second judge request, same decision."""
    global _judge_calls
    _judge_calls = 0
    _verdicts.clear()
    workflow_id = str(uuid.uuid4())

    with SetWorkflowID(workflow_id):
        assert await _workflow() == 'done'
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert 'durable_judge__capability__refund-judge.judge' in {step['function_name'] for step in steps}

    # Re-execute the workflow function from its last step, the way recovery does. Calling it again
    # under the same ID is no replay: from `dbos` 2.28 it returns the stored result without running it.
    handle = await DBOS.fork_workflow_async(workflow_id, len(steps))
    # The default 1s result poll would add up to a second on top of the internal queue's own poll.
    assert await handle.get_result(polling_interval_sec=0.01) == 'done'

    assert _judge_calls == 1, 'the replay asked the judging model again'
    assert [v.verdict for v in _verdicts] == ['allow', 'allow'], '`on_verdict` fires on every replay'


_hung_verdicts: list[ToolCallVerdict] = []
_hung_replaying = False


async def _hung_judge_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
    """Hangs until `_hung_replaying`, when it would answer `no`, which lets the call run.

    A `timeout=0` deadline ends the judgement before the model runs, and a replay does not ask, so it is never reached.
    """
    if not _hung_replaying:
        await anyio.sleep_forever()
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'response': 'no'})])


_hung_judge: ToolCallJudge[None] = ToolCallJudge(
    FunctionModel(_hung_judge_respond),
    id='refund-judge',
    tools=['issue_refund'],
    question='Would this refund more than the original charge?',
    timeout=0,
    on_verdict=_hung_verdicts.append,
)
_hung_agent: Agent[None, str] = Agent(
    FunctionModel(_respond),
    name='durable_hung_judge',
    deps_type=type(None),
    capabilities=[_hung_judge, DBOSDurability[None]()],
)
_hung_refunds: list[int] = []


@_hung_agent.tool_plain(name='issue_refund')
def _hung_issue_refund(amount: int) -> str:  # pragma: no cover
    _hung_refunds.append(amount)
    return f'refunded {amount}'


@DBOS.workflow(name='durable_hung_judge')
async def _hung_workflow() -> str:
    return (await _hung_agent.run('refund the customer')).output


async def test_dbos_replays_the_recorded_timeout(dbos: DBOS) -> None:
    """A timed-out judgement is recorded as the step's result: a replay neither retries it nor asks again.

    The replay's judge has no deadline and would answer `no`, so asking again would let the refund run.
    """
    global _hung_replaying
    _hung_verdicts.clear()
    _hung_refunds.clear()
    workflow_id = str(uuid.uuid4())

    with SetWorkflowID(workflow_id):
        assert await _hung_workflow() == 'done'
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert 'durable_hung_judge__capability__refund-judge.judge' in {step['function_name'] for step in steps}

    _hung_replaying = True
    _hung_judge.timeout = None
    try:
        handle = await DBOS.fork_workflow_async(workflow_id, len(steps))
        assert await handle.get_result(polling_interval_sec=0.01) == 'done'
    finally:
        _hung_replaying = False
        _hung_judge.timeout = 0

    assert _hung_refunds == [], 'the replay asked the judging model again'
    assert [v.verdict for v in _hung_verdicts] == ['block', 'block']


async def test_dbos_warns_about_a_tool_the_run_never_had(dbos: DBOS) -> None:
    """The per-run coverage copy is seen through DBOS: the misnamed judge checks nothing and says so."""
    with SetWorkflowID(str(uuid.uuid4())), pytest.warns(UserWarning, match="names 'refund'"):
        assert await _misnamed_workflow() == 'done'
