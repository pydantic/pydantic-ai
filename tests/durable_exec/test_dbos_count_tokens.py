"""The token count `UsageLimits(count_tokens_before_request=True)` asks for, under `DBOSDurability` (sqlite).

Not VCR tests: the behavior under test is which steps a workflow records and what a forked re-execution replays,
which only the DBOS system database can show.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator

import pytest

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.durable_exec import ModelCountTokensId
from pydantic_ai.exceptions import ModelHTTPError, ModelRateLimitError
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage, UsageLimits

try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID
    from dbos._error import DBOSMaxStepRetriesExceeded

    from pydantic_ai.durable_exec.dbos import DBOSDurability, StepConfig, _operation_backend
    from tests.dbos_utils import launch_dbos
except ImportError:  # pragma: lax no cover
    pytest.skip('DBOS is not installed', allow_module_level=True)

pytestmark = pytest.mark.xdist_group(name='dbos')


@pytest.fixture(scope='module')
async def dbos(tmp_path_factory: pytest.TempPathFactory) -> AsyncGenerator[DBOS]:
    # An async module-scoped fixture keeps one event loop for the module: DBOS binds its async
    # machinery to the loop it is launched under, and a per-test loop would leave it on a closed one.
    dbos_sqlite_file = tmp_path_factory.mktemp('dbos') / 'dbostest.sqlite'
    dbos_config: DBOSConfig = {
        'name': 'pydantic_dbos_count_tokens',
        'system_database_url': f'sqlite:///{dbos_sqlite_file}',
        'enable_otlp': False,
    }
    dbos = launch_dbos(dbos_config)
    try:
        yield dbos
    finally:
        DBOS.destroy()


async def test_dbos_count_tokens_is_a_recorded_step_that_replays(dbos: DBOS) -> None:
    """The count is a step ahead of the request, and a replay returns it, with the key it wrote, without counting again.

    Forking from past the last step re-executes the workflow function against every recorded step, the way recovery
    does. The key stands in for `AnthropicModel`'s record of a stale-thinking retry, which later counts read.
    """
    calls: list[tuple[str, int | None]] = []

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(('request', DBOS.step_id))
        return ModelResponse(parts=[TextPart('ok')])

    class CountingModel(FunctionModel):
        async def count_tokens(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> RequestUsage:
            calls.append(('count_tokens', DBOS.step_id))
            request = next(message for message in reversed(messages) if isinstance(message, ModelRequest))
            request.metadata = {'__pydantic_ai__': {'counted': True}}
            return RequestUsage(input_tokens=5)

    agent = Agent(CountingModel(reply), name='dbos_count_tokens', capabilities=[DBOSDurability[object]()])

    @DBOS.workflow()
    async def run_workflow() -> list[dict[str, object] | None]:
        limits = UsageLimits(input_tokens_limit=100, count_tokens_before_request=True)
        result = await agent.run('hi', usage_limits=limits)
        return [message.metadata for message in result.all_messages() if isinstance(message, ModelRequest)]

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await run_workflow() == [{'__pydantic_ai__': {'counted': True}}]
    assert calls == [('count_tokens', 1), ('request', 2)]
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert [step['function_name'] for step in steps] == [
        'dbos_count_tokens__model.count_tokens',
        'dbos_count_tokens__model.request',
    ]

    calls.clear()
    fork = await dbos.fork_workflow_async(workflow_id, max(step['function_id'] for step in steps) + 1)
    assert await fork.get_result() == [{'__pydantic_ai__': {'counted': True}}]
    assert calls == []


class _RateLimitedCountModel(FunctionModel):
    """A model whose first `failures` token counts fail with a 429 that asks for a `retry_after` wait."""

    def __init__(self, failures: int, retry_after: float | None = 3) -> None:
        super().__init__(lambda messages, info: ModelResponse(parts=[TextPart('ok')]))
        self.failures = failures
        self.retry_after = retry_after
        self.counts = 0

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        self.counts += 1
        if self.counts <= self.failures:
            raise ModelHTTPError.for_category(
                ModelRateLimitError, status_code=429, model_name='test', retry_after=self.retry_after
            )
        return RequestUsage(input_tokens=5)


async def test_dbos_count_tokens_retry_waits_the_model_errors_retry_after(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a VCR test: what is under test is the durable wait a workflow asks DBOS for, which is shortened to not wait."""
    model = _RateLimitedCountModel(failures=1)
    config = StepConfig(retries_allowed=True, max_attempts=3, interval_seconds=0.01)
    agent = Agent(model, name='dbos_count_retry_after', capabilities=[DBOSDurability[object](model_step_config=config)])
    waits: list[float] = []
    sleep = DBOS.sleep_async

    async def record_wait(seconds: float) -> None:
        waits.append(seconds)
        await sleep(0.01)

    monkeypatch.setattr(DBOS, 'sleep_async', record_wait)

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('hi', usage_limits=UsageLimits(count_tokens_before_request=True))).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await run_workflow() == 'ok'

    assert (model.counts, waits) == (2, [3.0])
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert [step['function_name'] for step in steps] == [
        'dbos_count_retry_after__model.count_tokens',
        'DBOS.sleep',
        'dbos_count_retry_after__model.count_tokens',
        'dbos_count_retry_after__model.request',
    ]

    fork = await dbos.fork_workflow_async(workflow_id, max(step['function_id'] for step in steps) + 1)
    assert await fork.get_result() == 'ok'
    assert model.counts == 2


@pytest.mark.parametrize(
    ('retry_after', 'expected_waits', 'expected_errors'),
    [pytest.param(3, [3.0, 3.0], 1, id='retry-after'), pytest.param(None, [], 3, id='no-retry-after')],
)
async def test_dbos_count_tokens_out_of_attempts(
    dbos: DBOS,
    monkeypatch: pytest.MonkeyPatch,
    retry_after: float | None,
    expected_waits: list[float],
    expected_errors: int,
) -> None:
    """Not a VCR test: what is under test is what DBOS raises once a count step has used up its attempts."""
    model = _RateLimitedCountModel(failures=3, retry_after=retry_after)
    config = StepConfig(retries_allowed=True, max_attempts=3, interval_seconds=0.001)
    agent = Agent(
        model,
        name=f'dbos_count_out_of_attempts_{retry_after}',
        capabilities=[DBOSDurability[object](model_step_config=config)],
    )
    waits: list[float] = []

    async def record_wait(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(DBOS, 'sleep_async', record_wait)

    @DBOS.workflow(name=f'dbos_count_out_of_attempts_{retry_after}')
    async def run_workflow() -> str:
        return (await agent.run('hi', usage_limits=UsageLimits(count_tokens_before_request=True))).output

    with SetWorkflowID(str(uuid.uuid4())), pytest.raises(DBOSMaxStepRetriesExceeded) as raised:
        await run_workflow()

    assert (model.counts, waits, len(raised.value.errors)) == (3, expected_waits, expected_errors)


@pytest.mark.parametrize('failures', [pytest.param(1, id='count-recovered'), pytest.param(3, id='count-exhausted')])
async def test_dbos_count_tokens_journal_without_a_wait_replays(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch, failures: int
) -> None:
    """Not a VCR test: what is under test is a fork replaying the DBOS journal of an agent that never waited a count."""
    # The private tuple is patched, in both directions, as the only way for one process to hold an agent that
    # waits counts and one that records the journal of an agent that doesn't.
    config = StepConfig(retries_allowed=True, max_attempts=3, interval_seconds=0.001)
    model = _RateLimitedCountModel(failures)
    name = f'dbos_count_replay_{failures}'
    waiting = _operation_backend._MODEL_OPERATION_IDS  # pyright: ignore[reportPrivateUsage]

    def build_agent(operation_ids: tuple[type, ...]) -> Agent[object, str]:
        monkeypatch.setattr(_operation_backend, '_MODEL_OPERATION_IDS', operation_ids)
        return Agent(model, name=name, capabilities=[DBOSDurability[object](model_step_config=config)])

    before = build_agent(tuple(id_ for id_ in waiting if id_ is not ModelCountTokensId))
    after = build_agent((*waiting, ModelCountTokensId))
    current = before

    @DBOS.workflow(name=name)
    async def run_workflow() -> str:
        try:
            return (await current.run('hi', usage_limits=UsageLimits(count_tokens_before_request=True))).output
        except Exception as error:
            return type(error).__name__

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        output = await run_workflow()
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert not any(step['function_name'] == 'DBOS.sleep' for step in steps)
    counts = model.counts

    current = after
    fork = await dbos.fork_workflow_async(workflow_id, max(step['function_id'] for step in steps) + 1)
    assert await fork.get_result() == output
    assert model.counts == counts
