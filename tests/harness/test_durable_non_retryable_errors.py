"""Durable engines don't run a unit that raised an error `is_non_retryable` counts again, except as noted below.

Each engine is driven in process: through its retry policy where the engine decides from one (Temporal; Prefect's
is tested in `tests/durable_exec/test_prefect.py`), through a real in-process engine (DBOS on SQLite), or through the
in-process fakes the engine's own tests use (AWS Lambda, Azure Durable Task, Render), which run the agent through the
capability as a deployed worker would.

Absurd and pgtask have no in-process engine: their own tests need PostgreSQL. So this module adds a stand-in for one
task attempt of each, journaling step checkpoints in a dict with a JSON round-trip, as the engine stores them.
`_AbsurdTask` keeps the Absurd SDK's own `step()` and checkpoint naming and only replaces checkpoint storage.

Absurd and pgtask retry the whole task, so the task still fails on every remaining attempt; a retried attempt replays
the journaled failure rather than running the step again. An error that doesn't rebuild as its own class, like a
`FallbackExceptionGroup`, `PydanticUserError` or `WorkspaceOutputLimitError`, isn't journaled, so on those two engines
its step runs again (`test_error_not_rebuilt_from_its_message_runs_the_tool_again_on_retry`).

Each engine's tests run when its own SDK is installed. Which errors `is_non_retryable` counts is tested without any
engine, in `tests/durable_exec/test_non_retryable_errors.py`, which also lists the errors these tests raise.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass
from datetime import timedelta

import pytest
from pydantic.errors import PydanticUserError

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, Hooks, ProcessEventStream, ValidatedToolArgs
from pydantic_ai.durable_exec import NON_RETRYABLE_ERRORS
from pydantic_ai.exceptions import FallbackExceptionGroup, UserError
from pydantic_ai.messages import (
    AgentStreamEvent,
    CustomEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.workspaces import WorkspaceOutputLimitError, WorkspaceTimeoutError

from ..conftest import try_import
from ..durable_exec.test_non_retryable_errors import ERRORS, LISTED_ERRORS

with try_import() as temporal_installed:
    from pydantic_ai.durable_exec.temporal import TemporalDurability

with try_import() as dbos_installed:
    from dbos import DBOS, DBOSConfig, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSDurability, StepConfig
    from tests.dbos_utils import launch_dbos

with try_import() as aws_lambda_installed:
    from aws_durable_execution_sdk_python.retries import RetryDecision

    from pydantic_ai_harness.aws_lambda import AWSLambdaDurability, run_durable

    from .aws_lambda.conftest import FakeDurableContext

with try_import() as absurd_installed:
    import absurd_sdk

    from pydantic_ai_harness import AbsurdDurability

    class _AbsurdTask(absurd_sdk.AsyncTaskContext):
        """One attempt of an Absurd task, journaling its steps in `checkpoints` instead of Postgres."""

        def __init__(self, checkpoints: dict[str, absurd_sdk.JsonValue], attempt: int) -> None:
            self.task_id = 'task'
            self._task = {'task_id': 'task', 'attempt': attempt, 'max_attempts': 3, 'retry_strategy': None}  # pyright: ignore[reportAttributeAccessIssue]
            self._checkpoint_cache = checkpoints
            self._step_name_counter = {}

        async def _lookup_checkpoint(self, checkpoint_name: str) -> object:
            return self._checkpoint_cache.get(checkpoint_name, absurd_sdk._CHECKPOINT_NOT_FOUND)  # pyright: ignore[reportPrivateUsage]

        async def _persist_checkpoint(self, checkpoint_name: str, value: object) -> None:
            self._checkpoint_cache[checkpoint_name] = json.loads(json.dumps(value))


with try_import() as pgtask_installed:
    import pgtask.client

    from pydantic_ai_harness import PGTaskDurability

with try_import() as azure_durable_task_installed:
    from durabletask import task
    from durabletask.client import OrchestrationFailedError

    from pydantic_ai_harness.azure_durable_task import AzureDurableTaskDurability

    from .azure_durable_task.worker import InMemoryWorker, completed, registered_agent, schedule_agent

with try_import() as render_installed:
    from render.workflows import Workflows

    from pydantic_ai_harness import RenderWorkflows

    from .render.conftest import TaskBoundary, run_agent_in_task

LISTED_ERROR_PARAMS = [pytest.param(make, id=type(make()).__name__) for make in LISTED_ERRORS]
ERROR_PARAMS = [pytest.param(make, id=type(make()).__name__) for make in ERRORS]
NOT_REBUILT_FROM_MESSAGE = (FallbackExceptionGroup, PydanticUserError, WorkspaceOutputLimitError)
"""The non-retryable errors that take more than a message to build, so they cross a boundary as a `UserError`."""
CHECKPOINTED_ERROR_PARAMS = [
    pytest.param(make, id=type(make()).__name__) for make in ERRORS if not isinstance(make(), NOT_REBUILT_FROM_MESSAGE)
]
NOT_REBUILT_ERROR_PARAMS = [
    pytest.param(make, id=type(make()).__name__) for make in ERRORS if isinstance(make(), NOT_REBUILT_FROM_MESSAGE)
]


def assert_rebuilt(error: BaseException, original: Exception) -> None:
    """`error` is `original` rebuilt from its class and message, or a `UserError` naming its class."""
    if isinstance(original, NOT_REBUILT_FROM_MESSAGE):
        assert type(error) is UserError
        assert str(error) == f'{type(original).__name__}: {original}'
    else:
        assert type(error) is type(original)
        assert str(error) == str(original)


def tool_then_text(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call the `act` tool once, then answer."""
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('act', {})])
    return ModelResponse(parts=[TextPart('done')])


def failing_tool_agent(
    name: str, capability: AbstractCapability[None], make_error: Callable[[], Exception]
) -> tuple[Agent[None, str], list[str]]:
    """An agent whose `act` tool raises `make_error()`, and the record of each time the tool ran."""
    calls: list[str] = []
    agent = Agent(FunctionModel(tool_then_text), name=name, deps_type=type(None), capabilities=[capability])

    @agent.tool_plain
    def act() -> str:
        calls.append('act')
        raise make_error()

    return agent, calls


@dataclass(kw_only=True)
class SlowWorkspace(CustomEvent, name='harness_test_slow_workspace'):
    seconds: int


def enqueue_then_raise_agent(
    capability: AbstractCapability[None],
) -> tuple[Agent[None, str], list[str], list[int]]:
    """An agent whose `act` tool enqueues a message and emits an event, then raises an error a retry can't fix.

    A hook recovers the error. Returns the agent, the record of each time the tool ran, and the events the run got.
    """
    calls: list[str] = []
    events: list[int] = []

    async def observe(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, SlowWorkspace):
                events.append(event.seconds)

    async def recover(
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> str:
        return f'Recovered from {type(error).__name__}.'

    async def stream_tool_then_text(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        # The event stream the run is observed through makes its model requests streamed.
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='act', json_args='{}', tool_call_id='call-act')}
            return
        yield 'done'

    agent = Agent(
        FunctionModel(stream_function=stream_tool_then_text),
        name='enqueue_then_raise',
        deps_type=type(None),
        capabilities=[Hooks[None](tool_execute_error=recover), ProcessEventStream(observe), capability],
    )

    @agent.tool
    async def act(ctx: RunContext[None]) -> str:
        calls.append('act')
        ctx.enqueue('The workspace was slow.')
        await ctx.emit(SlowWorkspace(seconds=5))
        raise WorkspaceTimeoutError('slow')

    return agent, calls, events


def user_prompts(messages: list[ModelMessage]) -> list[object]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]


@pytest.mark.skipif(not temporal_installed(), reason='temporalio not installed')
class TestTemporal:
    @pytest.mark.parametrize('make_error', LISTED_ERROR_PARAMS)
    def test_retry_policy_names_the_error(self, make_error: Callable[[], Exception]) -> None:
        policy = TemporalDurability().activity_config.get('retry_policy')
        assert policy is not None and policy.non_retryable_error_types is not None
        assert type(make_error()).__name__ in policy.non_retryable_error_types


@pytest.fixture(scope='module')
def dbos(tmp_path_factory: pytest.TempPathFactory) -> Iterator[DBOS]:
    config: DBOSConfig = {
        'name': 'pydantic_non_retryable_tests',
        'system_database_url': f'sqlite:///{tmp_path_factory.mktemp("dbos") / "dbos.sqlite"}',
    }
    dbos = launch_dbos(config)
    try:
        yield dbos
    finally:
        DBOS.destroy()


@pytest.mark.skipif(not dbos_installed(), reason='dbos not installed')
class TestDBOS:
    @pytest.mark.parametrize('make_error', ERROR_PARAMS)
    async def test_model_step_with_retries_allowed_runs_once(
        self, dbos: DBOS, make_error: Callable[[], Exception]
    ) -> None:
        calls: list[str] = []

        def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            calls.append('request')
            raise make_error()

        name = f'non_retryable_{type(make_error()).__name__}'
        agent = Agent(
            FunctionModel(fail),
            name=name,
            capabilities=[
                DBOSDurability(model_step_config=StepConfig(retries_allowed=True, max_attempts=3, interval_seconds=0))
            ],
        )

        @DBOS.workflow(name=f'{name}_workflow')
        async def workflow() -> str:
            return (await agent.run('go')).output

        with SetWorkflowID(str(uuid.uuid4())), pytest.raises(type(make_error())):
            await workflow()
        assert calls == ['request']


@pytest.mark.skipif(not aws_lambda_installed(), reason='aws-durable-execution-sdk-python not installed')
class TestAWSLambda:
    @pytest.mark.parametrize('make_error', ERROR_PARAMS)
    def test_tool_step_strategy_does_not_retry(self, make_error: Callable[[], Exception]) -> None:
        agent, calls = failing_tool_agent('a', AWSLambdaDurability(), make_error)
        ctx = FakeDurableContext()

        with pytest.raises(type(make_error())):
            run_durable(lambda: agent.run('go'), context=ctx)

        [failed] = ctx.failed
        assert failed.config is not None and failed.config.retry_strategy is not None
        assert isinstance(failed.error, Exception)
        assert failed.config.retry_strategy(failed.error, 1) == RetryDecision.no_retry()
        # Any other error keeps the SDK's default strategy, which retries it.
        assert failed.config.retry_strategy(RuntimeError('transient'), 1).should_retry
        assert calls == ['act']


class _PGTaskTask:
    """One attempt of a pgtask task, journaling its steps in `checkpoints` instead of Postgres."""

    def __init__(self, checkpoints: dict[tuple[str, int], object], attempt: int) -> None:
        self.id = 'task'
        self.attempt = attempt
        self.max_attempts = 3
        self._checkpoints = checkpoints

    async def step(self, name: str, operation: Callable[[], Awaitable[object]], occurrence: int = 0) -> object:
        key = (name, occurrence)
        if key not in self._checkpoints:
            self._checkpoints[key] = json.loads(json.dumps(await operation()))
        return self._checkpoints[key]

    async def sleep_for(self, name: str, seconds: float, occurrence: int = 0) -> None:  # pragma: no cover
        raise AssertionError('No model error asks for a wait.')


async def run_absurd_task_twice(make_error: Callable[[], Exception]) -> list[str]:
    """Run a task whose tool raises `make_error()`, then its retry, returning the record of each time the tool ran."""
    agent, calls = failing_tool_agent('a', AbsurdDurability(), make_error)
    checkpoints: dict[str, absurd_sdk.JsonValue] = {}

    for attempt in (1, 2):
        token = absurd_sdk._current_task_context.set(_AbsurdTask(checkpoints, attempt))  # pyright: ignore[reportPrivateUsage]
        try:
            # The first attempt raises the error itself; a retried one raises it rebuilt from the checkpoint,
            # or, for an error that isn't checkpointed, raised by the tool again.
            with pytest.raises(type(make_error())) as raised:
                await agent.run('go')
            assert str(raised.value) == str(make_error())
        finally:
            absurd_sdk._current_task_context.reset(token)  # pyright: ignore[reportPrivateUsage]
    return calls


@pytest.mark.skipif(not absurd_installed(), reason='absurd-sdk not installed')
class TestAbsurd:
    @pytest.mark.parametrize('make_error', CHECKPOINTED_ERROR_PARAMS)
    async def test_retried_task_replays_the_failure_without_running_the_tool(
        self, make_error: Callable[[], Exception]
    ) -> None:
        assert await run_absurd_task_twice(make_error) == ['act']

    @pytest.mark.parametrize('make_error', NOT_REBUILT_ERROR_PARAMS)
    async def test_error_not_rebuilt_from_its_message_runs_the_tool_again_on_retry(
        self, make_error: Callable[[], Exception]
    ) -> None:
        """An error that can't be rebuilt from its message isn't checkpointed, so the retried task runs the tool again."""
        assert await run_absurd_task_twice(make_error) == ['act', 'act']

    async def test_subclass_is_not_checkpointed(self) -> None:
        """Workflow code may catch a subclass, like `ModelFallback` a `ContentFilterError`, so a replay must raise it too."""

        class AppError(UserError):
            pass

        agent, calls = failing_tool_agent('a', AbsurdDurability(), lambda: AppError('mine'))
        checkpoints: dict[str, absurd_sdk.JsonValue] = {}
        for attempt in (1, 2):
            token = absurd_sdk._current_task_context.set(_AbsurdTask(checkpoints, attempt))  # pyright: ignore[reportPrivateUsage]
            try:
                with pytest.raises(AppError):
                    await agent.run('go')
            finally:
                absurd_sdk._current_task_context.reset(token)  # pyright: ignore[reportPrivateUsage]
        assert calls == ['act', 'act']

    async def test_tool_returning_a_recorded_failure_shape_replays_it_as_a_value(self) -> None:
        """A tool that returns what the engine journals for a failed tool replays it as its value, not as the error."""
        failing_agent, failing_calls = failing_tool_agent('a', AbsurdDurability(), lambda: UserError('not an error'))
        journal: dict[str, absurd_sdk.JsonValue] = {}
        for attempt in (1, 2):
            token = absurd_sdk._current_task_context.set(_AbsurdTask(journal, attempt))  # pyright: ignore[reportPrivateUsage]
            try:
                with pytest.raises(UserError, match=r'^not an error$'):
                    await failing_agent.run('go')
            finally:
                absurd_sdk._current_task_context.reset(token)  # pyright: ignore[reportPrivateUsage]
        # The retried task raised the error from the journal, so the tool step's checkpoint is the recorded failure.
        assert failing_calls == ['act']
        [shaped] = [value for name, value in journal.items() if name.endswith('.call_tool:act')]

        calls: list[str] = []
        agent = Agent(FunctionModel(tool_then_text), name='a', capabilities=[AbsurdDurability()])

        @agent.tool_plain
        def act() -> object:
            calls.append('act')
            return shaped

        checkpoints: dict[str, absurd_sdk.JsonValue] = {}
        for attempt in (1, 2):
            token = absurd_sdk._current_task_context.set(_AbsurdTask(checkpoints, attempt))  # pyright: ignore[reportPrivateUsage]
            try:
                assert (await agent.run('go')).output == 'done'
            finally:
                absurd_sdk._current_task_context.reset(token)  # pyright: ignore[reportPrivateUsage]
        assert calls == ['act']

    async def test_journaled_failure_delivers_what_the_tool_enqueued_on_every_attempt(self) -> None:
        """A recovered run gets what the tool enqueued before it raised, from the checkpoint on a retry.

        Not a VCR test: it reads the history a `FunctionModel` run records, on the first attempt and a retried one.
        """
        agent, calls, events = enqueue_then_raise_agent(AbsurdDurability())
        checkpoints: dict[str, absurd_sdk.JsonValue] = {}
        prompts: list[list[object]] = []
        for attempt in (1, 2):
            token = absurd_sdk._current_task_context.set(_AbsurdTask(checkpoints, attempt))  # pyright: ignore[reportPrivateUsage]
            try:
                prompts.append(user_prompts((await agent.run('go')).all_messages()))
            finally:
                absurd_sdk._current_task_context.reset(token)  # pyright: ignore[reportPrivateUsage]
        assert calls == ['act']
        assert prompts == [['go', 'The workspace was slow.']] * 2
        # Live on the first attempt; from the checkpoint on the retried one, which doesn't run the tool.
        assert events == [5, 5]


async def run_pgtask_task_twice(make_error: Callable[[], Exception]) -> list[str]:
    """Run a task whose tool raises `make_error()`, then its retry, returning the record of each time the tool ran."""
    agent, calls = failing_tool_agent('a', PGTaskDurability(), make_error)
    checkpoints: dict[tuple[str, int], object] = {}

    for attempt in (1, 2):
        token = pgtask.client._current_task.set(_PGTaskTask(checkpoints, attempt))  # pyright: ignore[reportPrivateUsage,reportArgumentType]
        try:
            # A replay raises a checkpointed error rebuilt as its own class, or runs the tool again.
            with pytest.raises(type(make_error())) as raised:
                await agent.run('go')
            assert str(raised.value) == str(make_error())
        finally:
            pgtask.client._current_task.reset(token)  # pyright: ignore[reportPrivateUsage]
    return calls


@pytest.mark.skipif(not pgtask_installed(), reason='pgtask not installed')
class TestPGTask:
    @pytest.mark.parametrize('make_error', CHECKPOINTED_ERROR_PARAMS)
    async def test_retried_task_replays_the_failure_without_running_the_tool(
        self, make_error: Callable[[], Exception]
    ) -> None:
        assert await run_pgtask_task_twice(make_error) == ['act']

    @pytest.mark.parametrize('make_error', NOT_REBUILT_ERROR_PARAMS)
    async def test_error_not_rebuilt_from_its_message_runs_the_tool_again_on_retry(
        self, make_error: Callable[[], Exception]
    ) -> None:
        """An error that can't be rebuilt from its message isn't checkpointed, so the retried task runs the tool again."""
        assert await run_pgtask_task_twice(make_error) == ['act', 'act']

    async def test_saved_failure_delivers_what_the_tool_enqueued_on_every_attempt(self) -> None:
        """A recovered run gets what the tool enqueued before it raised, from the saved step on a retry.

        Not a VCR test: it reads the history a `FunctionModel` run records, on the first attempt and a retried one.
        """
        agent, calls, events = enqueue_then_raise_agent(PGTaskDurability())
        checkpoints: dict[tuple[str, int], object] = {}
        prompts: list[list[object]] = []
        for attempt in (1, 2):
            token = pgtask.client._current_task.set(_PGTaskTask(checkpoints, attempt))  # pyright: ignore[reportPrivateUsage,reportArgumentType]
            try:
                prompts.append(user_prompts((await agent.run('go')).all_messages()))
            finally:
                pgtask.client._current_task.reset(token)  # pyright: ignore[reportPrivateUsage]
        assert calls == ['act']
        assert prompts == [['go', 'The workspace was slow.']] * 2
        # Live on the first attempt; from the saved step on the retried one, which doesn't run the tool.
        assert events == [5, 5]


@pytest.mark.skipif(not azure_durable_task_installed(), reason='durabletask not installed')
class TestAzureDurableTask:
    @pytest.mark.parametrize('make_error', ERROR_PARAMS)
    def test_tool_activity_is_not_retried(self, make_error: Callable[[], Exception]) -> None:
        worker = InMemoryWorker()
        policy = task.RetryPolicy(first_retry_interval=timedelta(seconds=1), max_number_of_attempts=3)
        agent, calls = failing_tool_agent('tool-retry', AzureDurableTaskDurability(tool_options=policy), make_error)
        original = make_error()
        rebuilt_type, message = (
            (UserError, f'{type(original).__name__}: {original}')
            if isinstance(original, NOT_REBUILT_FROM_MESSAGE)
            else (type(original), str(original))
        )

        with registered_agent(worker, agent):
            handle = schedule_agent(worker, agent, 'Hi', deps=None)
            worker.run_until_idle()
            assert worker.timers == []
            with pytest.raises(OrchestrationFailedError, match=f'failed: {re.escape(message)}$') as raised:
                completed(worker, handle)
        # The orchestration sees the tool's error rebuilt as its class, not `durabletask`'s `TaskFailedError`.
        assert raised.value.failure_details.error_type == f'{rebuilt_type.__module__}.{rebuilt_type.__qualname__}'
        assert calls == ['act']


@pytest.mark.skipif(not render_installed(), reason='render not installed')
class TestRenderWorkflows:
    @pytest.mark.parametrize('make_error', ERROR_PARAMS)
    async def test_tool_task_run_ends_instead_of_failing(self, make_error: Callable[[], Exception]) -> None:
        runtime = RenderWorkflows[None](Workflows(), deps_type=type(None))
        agent, calls = failing_tool_agent('support', runtime, make_error)
        context = TaskBoundary()

        # The parent raises the error rebuilt from the tool's task run, which returned it rather than failing.
        with pytest.raises(NON_RETRYABLE_ERRORS) as raised:
            await run_agent_in_task(agent, runtime, context)
        assert_rebuilt(raised.value, make_error())
        assert context.results[-1]['status'] == 'error'
        assert calls == ['act']
