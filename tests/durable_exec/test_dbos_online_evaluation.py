"""`OnlineEvaluation` under `DBOSDurability`, against a real DBOS runtime (sqlite).

Not VCR tests: the behavior under test is which dispatch steps a workflow records and what a forked
re-execution replays, which only the DBOS system database can show.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator, Iterator

import logfire
import pytest
from logfire.testing import CaptureLogfire

from pydantic_ai import Agent
from pydantic_ai.capabilities.instrumentation import Instrumentation
from pydantic_ai.exceptions import UsageLimitExceeded, UserError
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import UsageLimits

try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID, StepInfo

    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from tests.dbos_utils import launch_dbos
except ImportError:  # pragma: lax no cover
    pytest.skip('DBOS is not installed', allow_module_level=True)

try:
    from pydantic_evals.online import OnlineEvaluator, wait_for_evaluations
    from pydantic_evals.online_capability import OnlineEvaluation

    from .online_evaluation_helpers import Answer, QuoteInputs, RecordRun, evaluated, failing_sample_rate, seen
except ImportError:  # pragma: lax no cover
    pytest.skip('pydantic_evals not installed', allow_module_level=True)


pytestmark = pytest.mark.xdist_group(name='dbos')


def dispatch_steps(steps: list[StepInfo]) -> list[str]:
    return sorted(step['function_name'] for step in steps if step['function_name'].endswith('.dispatch'))


@pytest.fixture(autouse=True, scope='module')
def setup_logfire_instrumentation() -> Iterator[None]:
    # Recording the evaluators' span tree needs a configured tracer provider.
    logfire.configure(metrics=False)
    yield


@pytest.fixture(scope='module')
async def dbos(tmp_path_factory: pytest.TempPathFactory) -> AsyncGenerator[DBOS]:
    # An async module-scoped fixture keeps one event loop for the module: DBOS binds its async
    # machinery to the loop it is launched under, and a per-test loop would leave it on a closed one.
    dbos_sqlite_file = tmp_path_factory.mktemp('dbos') / 'dbostest.sqlite'
    dbos_config: DBOSConfig = {
        'name': 'pydantic_dbos_online_eval',
        'system_database_url': f'sqlite:///{dbos_sqlite_file}',
        # DBOS steps record spans, which the evaluators' span tree shows.
        'enable_otlp': True,
    }
    dbos = launch_dbos(dbos_config)
    try:
        yield dbos
    finally:
        DBOS.destroy()


@pytest.fixture(autouse=True)
def clear_evaluated() -> None:
    evaluated.clear()


async def test_dbos_online_evaluation_dispatches_once_on_replay(dbos: DBOS) -> None:
    """Replaying the workflow returns the recorded dispatch step, so the run's evaluators don't run again.

    Forking from past the last step re-executes the workflow function against every recorded step,
    the way recovery does. Before the dispatch was a step, each replay ran the evaluators again.
    """
    agent = Agent(
        TestModel(),
        name='dbos_online_evaluation',
        output_type=Answer,
        capabilities=[DBOSDurability[object](), OnlineEvaluation(id='online_evaluation', evaluators=[RecordRun()])],
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('run')).run_id

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        run_id = await run_workflow()
    await wait_for_evaluations()
    # DBOS steps run in the workflow's process, so evaluators see the live output and span tree.
    assert seen() == [('record', run_id, Answer(text='a'))]
    [(_, context)] = evaluated
    assert context.span_tree.any({'name_equals': 'dbos_online_evaluation__model.request'})

    steps = await dbos.list_workflow_steps_async(workflow_id)
    fork = await dbos.fork_workflow_async(workflow_id, max(step['function_id'] for step in steps) + 1)
    await fork.get_result()
    await wait_for_evaluations()
    assert seen() == [('record', run_id, Answer(text='a'))]


async def test_dbos_online_evaluation_dispatch_step_only_when_an_evaluator_may_be_sampled(dbos: DBOS) -> None:
    """Sampling happens inside the dispatch step, which a run skips only when no evaluator can ever be sampled."""
    never_sampled = Agent(
        TestModel(),
        name='dbos_online_evaluation_never_sampled',
        capabilities=[
            DBOSDurability[object](),
            OnlineEvaluation(
                id='online_evaluation', evaluators=[OnlineEvaluator(evaluator=RecordRun(), sample_rate=0)]
            ),
        ],
    )
    not_sampled = Agent(
        TestModel(),
        name='dbos_online_evaluation_not_sampled',
        capabilities=[
            DBOSDurability[object](),
            OnlineEvaluation(
                id='online_evaluation',
                evaluators=[OnlineEvaluator(evaluator=RecordRun(), sample_rate=lambda _: False)],
            ),
        ],
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await never_sampled.run('run')
        await not_sampled.run('run')

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        await run_workflow()
    await wait_for_evaluations()
    assert evaluated == []
    assert dispatch_steps(await dbos.list_workflow_steps_async(workflow_id)) == [
        'dbos_online_evaluation_not_sampled__capability__online_evaluation.dispatch'
    ]


async def test_dbos_online_evaluation_dispatch_failure_keeps_run_error(dbos: DBOS) -> None:
    """When dispatching a failed run's evaluation fails, the run's own exception still reaches the caller."""
    agent = Agent(
        TestModel(),
        name='dbos_online_evaluation_dispatch_failure',
        capabilities=[
            DBOSDurability[object](),
            OnlineEvaluation(
                id='online_evaluation',
                evaluators=[
                    OnlineEvaluator(evaluator=RecordRun(), sample_rate=failing_sample_rate, run_on_errors=True)
                ],
            ),
        ],
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('run', usage_limits=UsageLimits(request_limit=0))

    with SetWorkflowID(str(uuid.uuid4())):
        with (
            pytest.warns(UserWarning, match='Online evaluation of the failed agent run was not dispatched'),
            pytest.raises(UsageLimitExceeded),
        ):
            await run_workflow()
    assert evaluated == []


async def test_dbos_online_evaluation_dispatch_failure_fails_completed_run(dbos: DBOS) -> None:
    """When dispatching a completed run's evaluation fails, the run fails with the dispatch error, without a warning."""
    agent = Agent(
        TestModel(),
        name='dbos_online_evaluation_completed_run_dispatch_failure',
        capabilities=[
            DBOSDurability[object](),
            OnlineEvaluation(
                id='online_evaluation',
                evaluators=[OnlineEvaluator(evaluator=RecordRun(), sample_rate=failing_sample_rate)],
            ),
        ],
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('run')

    with SetWorkflowID(str(uuid.uuid4())):
        with pytest.raises(RuntimeError, match='sampling failed'):
            await run_workflow()
    assert evaluated == []


async def test_dbos_online_evaluation_failed_run_without_run_on_errors_records_no_step(dbos: DBOS) -> None:
    """A failed run whose evaluators don't run on errors records no dispatch step and keeps its own error."""
    agent = Agent(
        TestModel(),
        name='dbos_online_evaluation_failed_run',
        capabilities=[DBOSDurability[object](), OnlineEvaluation(id='online_evaluation', evaluators=[RecordRun()])],
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('run', usage_limits=UsageLimits(request_limit=0))

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        with pytest.raises(UsageLimitExceeded):
            await run_workflow()
    assert dispatch_steps(await dbos.list_workflow_steps_async(workflow_id)) == []
    assert evaluated == []


async def test_dbos_online_evaluation_dispatches_each_capability_in_its_own_step(dbos: DBOS) -> None:
    """Several `OnlineEvaluation` capabilities on one durable agent each record their own dispatch step."""
    agent = Agent(
        TestModel(),
        name='dbos_online_evaluation_several',
        capabilities=[
            DBOSDurability[object](),
            OnlineEvaluation(id='outer_evaluation', evaluators=[RecordRun('outer')]),
            OnlineEvaluation(id='inner_evaluation', evaluators=[RecordRun('inner')]),
        ],
    )

    @DBOS.workflow()
    async def run_workflow() -> str:
        return (await agent.run('run')).run_id

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        run_id = await run_workflow()
    await wait_for_evaluations()
    assert sorted((label, name) for label, name, _ in seen()) == [('inner', run_id), ('outer', run_id)]
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert dispatch_steps(steps) == [
        'dbos_online_evaluation_several__capability__inner_evaluation.dispatch',
        'dbos_online_evaluation_several__capability__outer_evaluation.dispatch',
    ]

    fork = await dbos.fork_workflow_async(workflow_id, max(step['function_id'] for step in steps) + 1)
    await fork.get_result()
    await wait_for_evaluations()
    assert len(evaluated) == 2


async def test_dbos_online_evaluation_failed_run_hands_evaluators_the_live_exception(dbos: DBOS) -> None:
    """A failed run's `run_on_errors` evaluators get the run's own exception, as the step runs in the workflow's process."""
    agent = Agent(
        TestModel(),
        name='dbos_online_evaluation_failed_run_evaluated',
        capabilities=[
            DBOSDurability[object](),
            OnlineEvaluation(
                id='online_evaluation', evaluators=[OnlineEvaluator(evaluator=RecordRun(), run_on_errors=True)]
            ),
        ],
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('run', usage_limits=UsageLimits(request_limit=0))

    with SetWorkflowID(str(uuid.uuid4())):
        with pytest.raises(UsageLimitExceeded) as exc_info:
            await run_workflow()
    await wait_for_evaluations()
    [(_, context)] = evaluated
    assert isinstance(context.output, UsageLimitExceeded)
    assert str(context.output) == str(exc_info.value)


async def test_dbos_online_evaluation_failed_run_records_step_when_run_on_errors_evaluator_is_not_sampled(
    dbos: DBOS,
) -> None:
    """A failed run records the dispatch step when an evaluator may be sampled and one runs on errors, even if none of those are sampled."""
    agent = Agent(
        TestModel(),
        name='dbos_online_evaluation_failed_run_unsampled',
        capabilities=[
            DBOSDurability[object](),
            OnlineEvaluation(
                id='online_evaluation',
                evaluators=[
                    OnlineEvaluator(evaluator=RecordRun('completed_only'), sample_rate=1.0),
                    OnlineEvaluator(evaluator=RecordRun('on_errors'), sample_rate=0, run_on_errors=True),
                ],
            ),
        ],
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run('run', usage_limits=UsageLimits(request_limit=0))

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        with pytest.raises(UsageLimitExceeded):
            await run_workflow()
    await wait_for_evaluations()
    assert evaluated == []
    assert dispatch_steps(await dbos.list_workflow_steps_async(workflow_id)) == [
        'dbos_online_evaluation_failed_run_unsampled__capability__online_evaluation.dispatch'
    ]


def test_dbos_online_evaluation_requires_an_id() -> None:
    """Without an `id`, the dispatch operation has no stable name, so a durable agent refuses to build."""
    with pytest.raises(UserError, match="Capability 'OnlineEvaluation' contributes durable operations"):
        Agent(
            TestModel(),
            name='dbos_online_evaluation_without_id',
            capabilities=[DBOSDurability[object](), OnlineEvaluation(evaluators=[RecordRun()])],
        )


@pytest.mark.parametrize('failed', [False, True])
async def test_dbos_online_evaluation_run_content_overrides_the_agents(
    dbos: DBOS, capfire: CaptureLogfire, failed: bool
) -> None:
    """A run instrumented with content keeps its explanation on an agent that excludes it: DBOS steps run on the live run.

    The agent's own `Instrumentation` excludes content and the run's includes it. A worker's settings apply only where
    a unit is rebuilt on another worker, which this engine never does, so the run's setting decides, failed run included.
    """
    agent = Agent(
        TestModel(),
        name=f'dbos_online_evaluation_content_{failed}',
        capabilities=[
            DBOSDurability[object](),
            OnlineEvaluation(
                id='online_evaluation', evaluators=[OnlineEvaluator(evaluator=QuoteInputs(), run_on_errors=True)]
            ),
            Instrumentation(settings=InstrumentationSettings(include_content=False)),
        ],
    )

    @DBOS.workflow()
    async def run_workflow() -> None:
        await agent.run(
            'prompt-sentinel',
            capabilities=[Instrumentation(settings=InstrumentationSettings(include_content=True))],
            usage_limits=UsageLimits(request_limit=0) if failed else None,
        )

    with SetWorkflowID(str(uuid.uuid4())):
        if failed:
            with pytest.raises(UsageLimitExceeded):
                await run_workflow()
        else:
            await run_workflow()
    await wait_for_evaluations()
    # Other loggers the engine forwards to the global provider land in the same exporter.
    assert [
        attributes.get('gen_ai.evaluation.explanation')
        for record in capfire.log_exporter.get_finished_logs()
        if 'gen_ai.evaluation.name' in (attributes := record.log_record.attributes or {})
    ] == ['judged prompt-sentinel']
