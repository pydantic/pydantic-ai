"""How each durable engine runs a `BackgroundTools` background tool, and keeps one running across a mid-run approval.

A pinning table: each cell, in the engine's own support table (`ENGINE_SUPPORT_MODULES`), records what the engine
does today, and its test fails once that changes, so the cell changes with it. One scripted model and one set of tools run under every engine, in that engine's own test harness.
"""

from __future__ import annotations

import re
import sys
import uuid
import warnings
from collections.abc import AsyncIterator, Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import ClassVar

import anyio
import pytest

from pydantic_ai import Agent, FunctionToolset, Tool
from pydantic_ai.capabilities import AbstractCapability, HandleDeferredToolCalls
from pydantic_ai.durable_exec.conformance import EngineRun, Support
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, RunContext
from pydantic_ai_harness import BackgroundTools
from tests.capability_cases import (
    ENGINE_SUPPORT_MODULES,
    PENDING_ENGINES,
    SCENARIOS,
    UNTESTED_ISSUE,
    Engine,
    Scenario,
    engine_table,
)
from tests.harness._temporal import ignore_source_reads_left_open

from ...conftest import try_import

# Each engine's SDK is imported before its test helpers, so a missing SDK is an `ImportError` here, not the
# module-level skip some of those helpers raise.
with try_import() as temporal_imports:
    from temporalio import workflow
    from temporalio.client import Client
    from temporalio.common import RetryPolicy
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Worker
    from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions
    from temporalio.workflow import ActivityConfig

    from pydantic_ai.durable_exec.temporal import PydanticAIPlugin, PydanticAIWorkflow, TemporalDurability
    from tests.temporal_utils import temporal_dev_server_cache_dir

    @workflow.defn
    class BackgroundToolsWorkflow(PydanticAIWorkflow):
        agent: ClassVar[Agent[None, str]]

        @workflow.run
        async def run(self) -> str:
            return (await self.agent.run('go')).output


with try_import() as dbos_imports:
    from dbos import DBOS, DBOSConfig

    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from tests.dbos_utils import launch_dbos

with try_import() as prefect_imports:
    from prefect import flow

    from pydantic_ai.durable_exec.prefect import PrefectDurability

with try_import() as aws_lambda_imports:
    import aws_durable_execution_sdk_python  # noqa: F401  # pyright: ignore[reportUnusedImport]

    from pydantic_ai_harness.aws_lambda import AWSLambdaDurability, run_durable

    from ..aws_lambda.conftest import FakeDurableContext

with try_import() as absurd_imports:
    import absurd_sdk

    from pydantic_ai_harness.absurd import AbsurdDurability

    from ..absurd._task import running_task_context

    # The engine's fixtures, imported so pytest finds them outside their own directory: `absurd` and what it needs.
    from ..absurd.conftest import absurd, async_conn, db_dsn, queue_name  # noqa: F401  # pyright: ignore[reportUnusedImport]

with try_import() as pgtask_imports:
    import pgtask  # noqa: F401  # pyright: ignore[reportUnusedImport]

    from pydantic_ai_harness.pgtask import PGTaskDurability

    from ..pgtask._task import PGTaskDatabase, run_in_task

    # The engine's fixtures, imported so pytest finds them outside their own directory: `pgtask_db` and what it needs.
    from ..pgtask.conftest import pgtask_db, pgtask_dsn  # noqa: F401  # pyright: ignore[reportUnusedImport]

with try_import() as azure_imports:
    from durabletask.client import OrchestrationFailedError
    from durabletask.task import FailureDetails

    from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability

    # The engine's fixture, imported so pytest finds it outside its own directory.
    from ..azure_durable_task.conftest import durable_worker  # noqa: F401  # pyright: ignore[reportUnusedImport]
    from ..azure_durable_task.worker import InMemoryWorker, completed, registered_agent, schedule_agent

with try_import() as render_imports:
    from render.workflows import Workflows

    from pydantic_ai_harness import RenderWorkflows

    from ..render.conftest import RecordingTaskContext, run_agent_in_task


BACKGROUND = 'background result'
"""What the model says when the result arrived as a follow-up message: the bar of every scenario."""
FOREGROUND = 'inline result'
"""What the model says when the call returned its result inline, as a normal tool return: the answer the `limited`
cells' `ran_in_foreground` check expects."""

RESULT = 'research result'
SUMMARY = 'summary result'
WAITING = 'waiting'


@dataclass
class _Gate:
    """Holds `research` until the approval is asked for, so a background call is still running across the wait, or
    until the model has answered once after calling it, so `summarize` finishes first."""

    open: bool
    event: anyio.Event | None = None

    async def wait(self) -> None:
        if not self.open:
            # Created on first use, on the event loop of the engine that runs the tool.
            self.event = self.event or anyio.Event()
            await self.event.wait()

    def release(self) -> None:
        self.open = True
        if self.event is not None:
            self.event.set()


def _returns(messages: Sequence[ModelMessage], tool_name: str) -> list[ToolReturnPart]:
    return [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == tool_name
    ]


def _model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call `research`, with `summarize` if the agent has it, then `delete` if it has that, then say how the results
    arrived."""
    tools = {tool.name for tool in info.function_tools}
    if not _returns(messages, 'research'):
        calls = [ToolCallPart('research', {}, tool_call_id='research-call')]
        if 'summarize' in tools:
            calls.append(ToolCallPart('summarize', {}, tool_call_id='summarize-call'))
        return ModelResponse(parts=calls)
    if 'delete' in tools and not _returns(messages, 'delete'):
        return ModelResponse(parts=[ToolCallPart('delete', {}, tool_call_id='delete-call')])
    # In history order, so `summarize` returning ahead of `research` doesn't read as foreground.
    inline = [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name in ('research', 'summarize')
    ]
    if inline[:1] == [RESULT] and ('summarize' not in tools or SUMMARY in inline):
        return ModelResponse(parts=[TextPart(FOREGROUND)])
    seen = ''.join(str(part) for message in messages for part in message.parts)
    if RESULT in seen and ('summarize' not in tools or SUMMARY in seen):
        in_order = 'summarize' not in tools or seen.index(RESULT) < seen.index(SUMMARY)
        return ModelResponse(parts=[TextPart(BACKGROUND if in_order else 'results out of call order')])
    # The call is still running: ending the response lets its result start the next one.
    return ModelResponse(parts=[TextPart(WAITING)])


def _agent(durability: AbstractCapability[None], scenario: Scenario, name: str, gate: _Gate) -> Agent[None, str]:
    async def research() -> str:
        await gate.wait()
        return RESULT

    async def summarize() -> str:
        return SUMMARY

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Async, so the gate is released on the event loop that waits on it, not on a worker thread.
        response = _model(messages, info)
        if response.text == WAITING:
            # `summarize` has had the model's whole request to finish while `research` was held.
            gate.release()
        return response

    def delete() -> str:
        return 'deleted'

    async def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults:
        """Answer in place, so an engine that supports the wait records the answer and goes on without suspending."""
        gate.release()
        return requests.build_results(approve_all=True)

    approval = scenario == 'BackgroundTools.survives_approval_wait'
    background = [research, *([summarize] if scenario == 'BackgroundTools.reports_in_call_order' else [])]
    return Agent(
        FunctionModel(model),
        name=name,
        deps_type=type(None),
        toolsets=[
            FunctionToolset(background, id='research', metadata={'background': True}),
            *([FunctionToolset([Tool(delete, requires_approval=True)], id='gated')] if approval else []),
        ],
        capabilities=[
            BackgroundTools(),
            durability,
            *([HandleDeferredToolCalls[None](ask, timeout=timedelta(minutes=1))] if approval else []),
        ],
    )


def _cells(engine: Engine) -> Mapping[str, Support]:
    """The engine's support table, imported once its SDK is known to be installed."""
    return engine_table(engine).support


def _cell(scenario: Scenario, engine: Engine) -> Support:
    """The cell under test. One the table doesn't list is `supported` under an engine that runs `DurableEngineSuite`,
    and untested, so skipped, under one still pending."""
    if (cell := _cells(engine).get(scenario)) is not None:
        return cell
    if engine in PENDING_ENGINES:
        pytest.skip(f'#{UNTESTED_ISSUE}: {engine} has no cell for {scenario}')
    return Support('supported')


def _foreground(engine: Engine) -> bool:
    return _cell('BackgroundTools.runs_in_background', engine).level == 'limited'


def _gate_for(scenario: Scenario, engine: Engine) -> _Gate:
    # A foreground engine runs `research` before the model answers again, so the gate can't wait for that.
    # Nor can Azure's in-memory worker, which runs one activity at a time: a held call would block the whole
    # orchestration, so its test runs `summarize` first by reordering the worker's queue instead.
    held = scenario != 'BackgroundTools.runs_in_background'
    return _Gate(open=not held or _foreground(engine) or engine == 'azure_durable_task')


@contextmanager
def _foreground_warning_allowed(engine: Engine) -> Generator[None]:
    """Allow, without requiring, a warning that a sequential run runs a background tool in the foreground."""
    with warnings.catch_warnings():
        if _foreground(engine):
            warnings.filterwarnings('ignore', message=r".*runs '.*' in the foreground", category=UserWarning)
        yield


def _user_error(error: Exception) -> str | None:
    """The message of the `UserError` the run raised, or `None` for any other error, which the test lets propagate."""
    return str(error) if isinstance(error, UserError) else None


def _assert_cell(scenario: Scenario, engine: Engine, cell: Support, observed: str) -> None:
    if cell.level == 'supported':
        assert observed == BACKGROUND
    elif cell.level == 'limited':
        assert cell.check is not None
        cell.check(EngineRun('', observed))
    elif cell.level == 'refused':
        assert cell.match is not None and re.search(cell.match, observed), observed
    # No engine's `BackgroundTools` scenario cell is `broken` now, but a later cell may be.
    else:  # pragma: lax no cover
        assert cell.match is not None
        assert re.search(cell.match, observed), (
            f'{scenario} no longer breaks the way #{cell.issue} describes under {engine}: update its cell in '
            f'`{ENGINE_SUPPORT_MODULES[engine]}` ({observed})'
        )


Run = Callable[[Agent[None, str], _Gate], Awaitable[str]]
"""Runs the agent in the engine's harness and returns its output. It gets the gate to release before shutting down."""


@dataclass
class _Trial:
    """One engine run of a scenario: the agent, the gate it holds, and what the run observed."""

    agent: Agent[None, str]
    gate: _Gate
    observed: str | None = None


@contextmanager
def _trial(
    scenario: Scenario,
    engine: Engine,
    durability: Callable[[], AbstractCapability[None]],
    unwrap: Callable[[Exception], str | None] = _user_error,
) -> Generator[_Trial]:
    """Build the run, take an engine's refusal as what it observed, and check the cell once the run is over."""
    cell = _cell(scenario, engine)
    gate = _gate_for(scenario, engine)
    trial = _Trial(_agent(durability(), scenario, f'bg_{engine}_{uuid.uuid4().hex[:8]}', gate), gate)
    try:
        with _foreground_warning_allowed(engine):
            yield trial
    except Exception as error:
        if (message := unwrap(error)) is None:
            raise
        trial.observed = message
    finally:
        # A tool still holding the gate would keep its engine's worker from shutting down.
        gate.release()
    assert trial.observed is not None
    _assert_cell(scenario, engine, cell, trial.observed)


async def _check(
    scenario: Scenario,
    engine: Engine,
    run: Run,
    durability: Callable[[], AbstractCapability[None]],
    unwrap: Callable[[Exception], str | None] = _user_error,
) -> None:
    with _trial(scenario, engine, durability, unwrap) as trial:
        trial.observed = await run(trial.agent, trial.gate)


def _check_sync(
    scenario: Scenario,
    engine: Engine,
    run: Callable[[Agent[None, str]], str],
    durability: Callable[[], AbstractCapability[None]],
    unwrap: Callable[[Exception], str | None] = _user_error,
) -> None:
    """`_check` for an engine whose test harness drives the run from a synchronous handler, on a loop of its own."""
    with _trial(scenario, engine, durability, unwrap) as trial:
        trial.observed = run(trial.agent)


BACKGROUND_TOOLS_SCENARIOS: tuple[Scenario, ...] = tuple(
    scenario for scenario in SCENARIOS if scenario.startswith('BackgroundTools.')
)
"""This module's scenarios; the D1 suites run the others."""

parametrize_scenarios = pytest.mark.parametrize(
    'scenario', BACKGROUND_TOOLS_SCENARIOS, ids=lambda scenario: scenario.split('.')[1]
)


def test_an_unlisted_cell_skips_under_a_pending_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pending engine's table lists every cell measured so far, so one it doesn't list is untested and skips; under an
    engine with a suite it is `supported`. A table check, so no request to record."""

    def no_cells(engine: Engine) -> Mapping[str, Support]:
        return {}

    monkeypatch.setattr(sys.modules[__name__], '_cells', no_cells)
    with pytest.raises(pytest.skip.Exception, match='#12291: render has no cell'):
        _cell('BackgroundTools.runs_in_background', 'render')
    assert _cell('BackgroundTools.runs_in_background', 'dbos') == Support('supported')


@dataclass
class _NoDurability(AbstractCapability[None]):
    """Stands in for an engine where only the error handling is under test."""


@pytest.mark.skipif(
    not (temporal_imports() and aws_lambda_imports()), reason='temporalio or the AWS durable SDK not installed'
)
async def test_an_unexpected_error_propagates() -> None:
    """An error that isn't the engine's refusal fails the test instead of becoming the observed outcome.

    Its runs raise before any request, so there's none to record.
    """

    async def run(agent: Agent[None, str], gate: _Gate) -> str:
        raise RuntimeError('unrelated')

    def run_sync(agent: Agent[None, str]) -> str:
        raise RuntimeError('unrelated')

    with pytest.raises(RuntimeError, match='unrelated'):
        await _check('BackgroundTools.runs_in_background', 'temporal', run, _NoDurability)
    with pytest.raises(RuntimeError, match='unrelated'):
        _check_sync('BackgroundTools.runs_in_background', 'aws_lambda', run_sync, _NoDurability)


@pytest.mark.skipif(not azure_imports(), reason='durabletask not installed')
def test_engine_unwraps_ignore_other_errors() -> None:
    """Only the engine's wrapped `UserError` counts as a refusal; a table check, so no request to record."""

    def failed(error_type: str) -> OrchestrationFailedError:
        return OrchestrationFailedError('failed', FailureDetails('the reason', error_type, stack_trace=None))

    assert _azure_user_error(failed('pydantic_ai.exceptions.UserError')) == 'the reason'
    assert _azure_user_error(failed('builtins.RuntimeError')) is None
    assert _azure_user_error(RuntimeError()) is None


@pytest.fixture(scope='module')
async def temporal_env() -> AsyncIterator[WorkflowEnvironment]:
    async with await WorkflowEnvironment.start_local(  # pyright: ignore[reportUnknownMemberType]
        dev_server_extra_args=['--dynamic-config-value', 'frontend.enableServerVersionCheck=false'],
        download_dest_dir=temporal_dev_server_cache_dir(),
    ) as env:
        yield env


@pytest.mark.temporal
@pytest.mark.xdist_group(name='harness-temporal-background-tools-durable-engines')
@ignore_source_reads_left_open
@pytest.mark.skipif(not temporal_imports(), reason='temporalio not installed')
@parametrize_scenarios
async def test_temporal(scenario: Scenario, temporal_env: WorkflowEnvironment) -> None:
    async def run(agent: Agent[None, str], gate: _Gate) -> str:
        BackgroundToolsWorkflow.agent = agent
        BackgroundToolsWorkflow.__pydantic_ai_agents__ = [agent]
        client = await Client.connect(
            temporal_env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()]
        )
        queue = f'background-tools-{uuid.uuid4().hex}'
        runner = SandboxedWorkflowRunner(
            restrictions=SandboxRestrictions.default.with_passthrough_modules(
                __name__, 'annotated_types', 'coverage', 'pydantic_graph'
            )
        )
        # `debug_mode` for the reason `test_temporal.py` gives: no deadlock detector on a slow first activation.
        async with Worker(
            client, task_queue=queue, workflows=[BackgroundToolsWorkflow], workflow_runner=runner, debug_mode=True
        ):
            try:
                return await client.execute_workflow(BackgroundToolsWorkflow.run, id=queue, task_queue=queue)
            finally:
                # An activity still holding the gate would keep the worker from shutting down.
                gate.release()

    activity_config = ActivityConfig(
        start_to_close_timeout=timedelta(seconds=30), retry_policy=RetryPolicy(maximum_attempts=1)
    )
    await _check(
        scenario,
        'temporal',
        run,
        lambda: TemporalDurability[None](activity_config=activity_config),
    )


@pytest.mark.xdist_group(name='harness-dbos')
@pytest.mark.skipif(not dbos_imports(), reason='dbos not installed')
@parametrize_scenarios
async def test_dbos(scenario: Scenario, tmp_path: Path) -> None:
    async def run(agent: Agent[None, str], gate: _Gate) -> str:
        @DBOS.workflow(name=f'{agent.name}_workflow')
        async def workflow() -> str:
            return (await agent.run('go')).output

        launch_dbos(DBOSConfig(name='background_tools', system_database_url=f'sqlite:///{tmp_path / "db.sqlite"}'))
        try:
            return await workflow()
        finally:
            DBOS.destroy()

    await _check(scenario, 'dbos', run, DBOSDurability[None])


@pytest.mark.xdist_group(name='prefect')
@pytest.mark.skipif(not prefect_imports(), reason='prefect not installed')
@parametrize_scenarios
async def test_prefect(scenario: Scenario, prefect_test_server: None) -> None:
    async def run(agent: Agent[None, str], gate: _Gate) -> str:
        @flow
        async def run_flow() -> str:
            return (await agent.run('go')).output

        return await run_flow()

    await _check(scenario, 'prefect', run, PrefectDurability[None])


@pytest.mark.skipif(not aws_lambda_imports(), reason='aws-durable-execution-sdk-python not installed')
@parametrize_scenarios
def test_aws_lambda(scenario: Scenario) -> None:
    _check_sync(
        scenario,
        'aws_lambda',
        lambda agent: run_durable(lambda: agent.run('go'), context=FakeDurableContext()).output,
        AWSLambdaDurability[None],
    )


@pytest.mark.skipif(not absurd_imports(), reason='absurd-sdk not installed')
@parametrize_scenarios
async def test_absurd(scenario: Scenario, absurd: absurd_sdk.AsyncAbsurd) -> None:
    async def run(agent: Agent[None, str], gate: _Gate) -> str:
        async with running_task_context(absurd):
            return (await agent.run('go')).output

    await _check(scenario, 'absurd', run, AbsurdDurability[None])


@pytest.mark.skipif(not pgtask_imports(), reason='pgtask not installed')
@parametrize_scenarios
async def test_pgtask(scenario: Scenario, pgtask_db: PGTaskDatabase) -> None:
    async def run(agent: Agent[None, str], gate: _Gate) -> str:
        outcomes: list[str | UserError] = []

        async def body(attempt: int) -> None:
            # Caught here, so it reaches the test as itself rather than as the failed task's state.
            try:
                outcomes.append((await agent.run('go')).output)
            except UserError as error:
                outcomes.append(error)

        await run_in_task(pgtask_db, body)
        [outcome] = outcomes
        if isinstance(outcome, UserError):
            raise outcome
        return outcome

    await _check(scenario, 'pgtask', run, PGTaskDurability[None])


@pytest.mark.skipif(not azure_imports(), reason='durabletask not installed')
@parametrize_scenarios
def test_azure_durable_task(scenario: Scenario, durable_worker: InMemoryWorker) -> None:
    def run(agent: Agent[None, str]) -> str:
        with registered_agent(durable_worker, agent):
            results: list[AgentRunResult[str]] = []
            instance_id = schedule_agent(durable_worker, agent, 'go', deps=None, results=results)
            if scenario == 'BackgroundTools.reports_in_call_order':
                # The worker runs one activity at a time, in the order they were scheduled: move `research` behind
                # the model's next request, so `summarize` finishes first and `research` is still running then.
                queued = durable_worker.activity_queue
                while [name.endswith('.call_tool') for _, name, _, _ in list(queued)[:2]] != [True, True]:
                    assert durable_worker.step()
                queued.append(queued.popleft())
            completed(durable_worker, instance_id)
            return results[0].output

    _check_sync(scenario, 'azure_durable_task', run, AzureDurableTaskDurability, unwrap=_azure_user_error)


def _azure_user_error(error: Exception) -> str | None:
    """The `UserError` that failed the orchestration, which the client sees as an `OrchestrationFailedError`."""
    if isinstance(error, OrchestrationFailedError) and error.failure_details.is_caused_by(UserError):
        return error.failure_details.message
    return None


@pytest.mark.skipif(not render_imports(), reason='render not installed')
@parametrize_scenarios
async def test_render(scenario: Scenario) -> None:
    runtime = RenderWorkflows[None](Workflows())

    async def run(agent: Agent[None, str], gate: _Gate) -> str:
        return await run_agent_in_task(agent, runtime, RecordingTaskContext())

    await _check(scenario, 'render', run, lambda: runtime)
