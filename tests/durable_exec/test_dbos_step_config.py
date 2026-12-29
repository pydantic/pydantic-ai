"""The DBOS step options a `StepConfig` passes through: `should_retry`, `timeout_seconds` and `preemptible`.

Not VCR tests: the behavior under test is how DBOS runs, retries and cancels a step, which only a launched DBOS
(sqlite) can show.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

import anyio
import pytest

from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.exceptions import ModelHTTPError, ModelRateLimitError, UserError
from pydantic_ai.models.function import AgentInfo, FunctionModel
from tests._timeouts import READINESS_WAIT_TIMEOUT

pytest.importorskip('dbos')

from dbos import DBOS, DBOSConfig, SetWorkflowID
from dbos._error import DBOSAwaitedWorkflowCancelledError, DBOSMaxStepRetriesExceeded, DBOSStepTimeoutError

from pydantic_ai.durable_exec.dbos import DBOSDurability, StepConfig
from tests.dbos_utils import launch_dbos

try:
    from fastmcp.client.transports import FastMCPTransport

    from pydantic_ai.mcp import MCPToolset
    from tests.mcp_server import mcp as test_mcp_server
except ImportError:  # pragma: lax no cover
    pytest.skip('mcp not installed', allow_module_level=True)

pytestmark = pytest.mark.xdist_group(name='dbos')


@pytest.fixture(scope='module')
async def dbos(tmp_path_factory: pytest.TempPathFactory) -> AsyncGenerator[DBOS]:
    # An async module-scoped fixture keeps one event loop for the module: DBOS binds its async
    # machinery to the loop it is launched under, and a per-test loop would leave it on a closed one.
    dbos_sqlite_file = tmp_path_factory.mktemp('dbos') / 'dbostest.sqlite'
    dbos_config: DBOSConfig = {
        'name': 'pydantic_dbos_step_config',
        'system_database_url': f'sqlite:///{dbos_sqlite_file}',
        'enable_otlp': False,
    }
    dbos = launch_dbos(dbos_config)
    try:
        yield dbos
    finally:
        DBOS.destroy()


def _failing_model(*errors: Exception | None) -> tuple[FunctionModel, list[float]]:
    """A model that raises `errors` in turn, then answers, recording when each attempt started."""
    attempts: list[float] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        attempts.append(time.monotonic())
        if len(attempts) <= len(errors) and (error := errors[len(attempts) - 1]) is not None:
            raise error
        return ModelResponse(parts=[TextPart('answered')])

    return FunctionModel(respond), attempts


def _rate_limited(retry_after: float | None) -> ModelHTTPError:
    return ModelHTTPError.for_category(
        ModelRateLimitError, status_code=429, model_name='test-model', retry_after=retry_after
    )


@dataclass
class _ShouldRetryCase:
    errors: Sequence[Exception]
    """What the model raises on its first attempts, before it answers."""
    allow: bool
    """What the step config's `should_retry` returns."""
    is_async: bool
    raises: type[BaseException] | None
    """What the run fails with, or `None` when it answers."""
    attempts: int
    predicate_calls: int | None
    """How often `should_retry` is called, or `None` where it may be asked about one error more than once."""
    waited_retry_after: bool
    timeout_seconds: float | None = None
    """The step config's `timeout_seconds`, if it sets one."""


@pytest.mark.parametrize(
    'case',
    [
        pytest.param(
            _ShouldRetryCase(
                [RuntimeError('connection lost')],
                allow=False,
                is_async=False,
                raises=RuntimeError,
                attempts=1,
                predicate_calls=1,
                waited_retry_after=False,
            ),
            id='declined-step-retry',
        ),
        pytest.param(
            _ShouldRetryCase(
                [_rate_limited(0.01)],
                allow=False,
                is_async=True,
                raises=ModelRateLimitError,
                attempts=1,
                # The model step declines the wait, then DBOS's retry loop asks about the same error.
                predicate_calls=None,
                waited_retry_after=False,
            ),
            id='declined-retry-after-async',
        ),
        pytest.param(
            _ShouldRetryCase(
                [RuntimeError('connection lost')] * 3,
                allow=True,
                is_async=False,
                raises=DBOSMaxStepRetriesExceeded,
                attempts=3,
                predicate_calls=3,
                waited_retry_after=False,
            ),
            id='allowed-step-retry',
        ),
        pytest.param(
            _ShouldRetryCase(
                [_rate_limited(0.01)],
                allow=True,
                is_async=True,
                raises=None,
                attempts=2,
                predicate_calls=1,
                waited_retry_after=True,
            ),
            id='allowed-retry-after-async',
        ),
        pytest.param(
            # `timeout_seconds` makes DBOS run the step body in a task of its own, which the `retry_after`
            # handoff between the step and workflow code has to survive.
            _ShouldRetryCase(
                [_rate_limited(0.01)],
                allow=True,
                is_async=True,
                raises=None,
                attempts=2,
                predicate_calls=1,
                waited_retry_after=True,
                timeout_seconds=30,
            ),
            id='allowed-retry-after-in-step-task',
        ),
        pytest.param(
            _ShouldRetryCase(
                [UserError('misconfigured')],
                allow=True,
                is_async=False,
                raises=UserError,
                attempts=1,
                predicate_calls=0,
                waited_retry_after=False,
            ),
            id='non-retryable-error',
        ),
    ],
)
async def test_dbos_durability_step_config_should_retry(dbos: DBOS, case: _ShouldRetryCase) -> None:
    """A `should_retry` in the step config decides whether DBOS retries a model step, and whether a model error's
    `retry_after` is waited out; an error a retry can't fix is never retried, whatever it says."""
    predicate_calls: list[BaseException] = []

    def should_retry(error: BaseException) -> bool:
        predicate_calls.append(error)
        return case.allow

    async def should_retry_async(error: BaseException) -> bool:
        return should_retry(error)

    predicate: Callable[[BaseException], bool | Awaitable[bool]] = should_retry_async if case.is_async else should_retry
    config = StepConfig(retries_allowed=True, max_attempts=3, interval_seconds=0.01, should_retry=predicate)
    if case.timeout_seconds is not None:
        config['timeout_seconds'] = case.timeout_seconds

    model, attempts = _failing_model(*case.errors)
    agent = Agent(
        model,
        name=f'durability_should_retry_{uuid.uuid4().hex[:8]}',
        capabilities=[DBOSDurability(model_step_config=config)],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('Hello DBOS')).output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        if case.raises is None:
            assert await run_durable_agent() == 'answered'
        else:
            with pytest.raises(case.raises):
                await run_durable_agent()

    assert len(attempts) == case.attempts
    if case.predicate_calls is None:
        assert predicate_calls
        assert all(error is predicate_calls[0] for error in predicate_calls)
    else:
        assert len(predicate_calls) == case.predicate_calls
    step_names = [step['function_name'] for step in await dbos.list_workflow_steps_async(wfid)]
    assert ('DBOS.sleep' in step_names) == case.waited_retry_after


async def test_dbos_durability_step_config_timeout_seconds(dbos: DBOS) -> None:
    """`timeout_seconds` in the step config reaches DBOS, which cancels a model step that runs too long."""

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await anyio.Event().wait()  # Never set: only the step's timeout ends the wait.
        raise AssertionError('the step should have timed out')  # pragma: no cover

    agent = Agent(
        FunctionModel(respond),
        name='durability_step_timeout',
        # A real timeout on DBOS's own clock, as only DBOS raising `DBOSStepTimeoutError` shows the option reached it.
        capabilities=[DBOSDurability(model_step_config=StepConfig(timeout_seconds=0.05))],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('Hello DBOS')).output

    with SetWorkflowID(str(uuid.uuid4())), pytest.raises(DBOSStepTimeoutError):
        await run_durable_agent()


async def test_dbos_durability_step_config_preemptible(dbos: DBOS, monkeypatch: pytest.MonkeyPatch) -> None:
    """`preemptible` in the step config reaches DBOS, which cancels a running model step when its workflow is."""
    # DBOS polls for the cancellation of a preemptible step's workflow every second; don't wait that out.
    monkeypatch.setattr('dbos._core._PREEMPTIBLE_POLL_INTERVAL_SEC', 0.01)
    started = anyio.Event()
    stopped = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        started.set()
        try:
            await anyio.Event().wait()  # Never set: only preempting the step ends the wait.
        finally:
            stopped.set()
        raise AssertionError('the step should have been preempted')  # pragma: no cover

    agent = Agent(
        FunctionModel(respond),
        name='durability_step_preemptible',
        capabilities=[DBOSDurability(model_step_config=StepConfig(preemptible=True))],
    )

    @DBOS.workflow()
    async def run_durable_agent() -> str:
        return (await agent.run('Hello DBOS')).output

    wfid = str(uuid.uuid4())
    with SetWorkflowID(wfid):
        handle = await DBOS.start_workflow_async(run_durable_agent)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await started.wait()
    await DBOS.cancel_workflow_async(wfid)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await stopped.wait()
    with pytest.raises(DBOSAwaitedWorkflowCancelledError):
        await handle.get_result()


@pytest.mark.parametrize(
    'step_config',
    [
        pytest.param(StepConfig(timeout_seconds=30), id='timeout_seconds'),
        pytest.param(StepConfig(preemptible=True), id='preemptible'),
    ],
)
async def test_dbos_durability_mcp_step_config_in_step_task(
    dbos: DBOS, step_config: StepConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `timeout_seconds` or `preemptible`, DBOS runs a step's body in a task of its own, so the MCP step that
    connects the run's toolset enters it in another task than the workflow code that leaves it at the end of the run.
    The tool call in between still works, and leaving the toolset still closes its session."""
    mcp = MCPToolset(
        FastMCPTransport(test_mcp_server),
        id='mcp',
        init_timeout=READINESS_WAIT_TIMEOUT,
    )
    # DBOS polls for the cancellation of a preemptible step's workflow every second; don't wait that out.
    monkeypatch.setattr('dbos._core._PREEMPTIBLE_POLL_INTERVAL_SEC', 0.01)
    tasks: dict[str, asyncio.Task[Any] | None] = {}
    original_enter, original_exit = mcp.__aenter__, mcp.__aexit__

    async def recording_enter() -> MCPToolset[Any]:
        tasks['enter'] = asyncio.current_task()
        return await original_enter()

    async def recording_exit(*args: Any) -> bool | None:
        tasks['exit'] = asyncio.current_task()
        return await original_exit(*args)

    monkeypatch.setattr(mcp, '__aenter__', recording_enter)
    monkeypatch.setattr(mcp, '__aexit__', recording_exit)

    def call_then_answer(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('celsius_to_fahrenheit', {'celsius': 0}, tool_call_id='call-1')])

    agent = Agent(
        FunctionModel(call_then_answer),
        name=f'durability_mcp_supervised_{uuid.uuid4().hex[:8]}',
        toolsets=[mcp],
        capabilities=[DBOSDurability(mcp_step_config=step_config)],
    )

    @DBOS.workflow()
    async def run_agent() -> str:
        return (await agent.run('Convert zero Celsius to Fahrenheit.')).output

    with SetWorkflowID(str(uuid.uuid4())):
        assert await run_agent() == 'done'

    assert tasks['enter'] is not tasks['exit']
    assert not mcp.is_running
