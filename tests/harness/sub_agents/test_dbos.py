"""`SubAgents` under `DBOSDurability`: recovery reuses created agents and background tasks; child-workflow delegates."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Generator
from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import SetToolMetadata
from pydantic_ai.capabilities.instrumentation import Instrumentation
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness import DenyUnanswered
from pydantic_ai_harness.ask_user import AskUser
from pydantic_ai_harness.deny_unanswered import DEFAULT_QUESTION_MESSAGE
from pydantic_ai_harness.sub_agents import DynamicAgents, SubAgent, SubAgents, TaskControl
from tests.conftest import try_import
from tests.harness._deferred_tools import QUESTION, call_then_echo
from tests.harness.sub_agents._background import EventKinds, background_parent
from tests.harness.sub_agents._delegation import delegate_each, worker
from tests.harness.sub_agents._dynamic import POET_CALLS, POET_RESULT, creator
from tests.harness.sub_agents._lockstep import TaskEvents, delegating_parent, run_in_lockstep

with try_import() as imports_successful:
    from dbos import DBOS, DBOSConfig, SetWorkflowID
    from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from pydantic_ai.durable_exec.dbos import DBOSDurability

pytestmark = [
    pytest.mark.xdist_group(name='harness-dbos'),
    pytest.mark.skipif(not imports_successful(), reason='dbos not installed'),
]


@pytest.fixture
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    config: DBOSConfig = {
        'name': 'subagents_dynamic',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
    }
    instance = DBOS(config=config)
    DBOS.launch()
    try:
        yield instance
    finally:
        DBOS.destroy()


async def test_created_agent_survives_recovery(dbos: DBOS) -> None:
    agent = Agent(
        FunctionModel(creator),
        name='subagents_dynamic',
        deps_type=type(None),
        capabilities=[SubAgents[None](dynamic_agents=DynamicAgents()), DBOSDurability[None]()],
    )

    @DBOS.workflow(name='subagents_dynamic')
    async def workflow() -> str:
        return (await agent.run('Write a poem')).output

    POET_CALLS.clear()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await workflow() == POET_RESULT
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert 'subagents_dynamic__capability__sub_agents.delegate' in {step['function_name'] for step in steps}

    # Re-execute the workflow function from its last step, the way recovery does.
    handle = await DBOS.fork_workflow_async(workflow_id, len(steps))
    assert await handle.get_result(polling_interval_sec=0.01) == POET_RESULT
    assert len(POET_CALLS) == 1, 'recovery ran the created agent again'


def _worker(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('from the worker')])


def _delegator(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if returns:
        return ModelResponse(parts=[TextPart(returns[-1].model_response_str())])
    return ModelResponse(parts=[ToolCallPart('delegate_task', {'agent_name': 'dbos_worker', 'task': 'Work on it'})])


if imports_successful():
    dbos_worker = Agent(FunctionModel(_worker), name='dbos_worker', capabilities=[DBOSDurability()])
    dbos_delegator = Agent(
        FunctionModel(_delegator),
        name='dbos_delegator',
        deps_type=type(None),
        capabilities=[
            SubAgents[None](agents=[SubAgent(dbos_worker)]),
            SetToolMetadata(tools=['delegate_task'], dbos={'child_workflow': {}}),
            DBOSDurability[None](),
        ],
    )

    @DBOS.workflow(name='subagents_child_workflow')
    async def child_workflow_workflow() -> str:
        return (await dbos_delegator.run('Delegate it')).output


async def test_durable_delegate_runs_as_a_child_workflow(dbos: DBOS) -> None:
    """With `child_workflow` metadata on the delegate tool, a durable delegate's steps land in the child's history."""
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await child_workflow_workflow() == 'from the worker'
    steps = await dbos.list_workflow_steps_async(workflow_id)
    child_name = 'dbos_delegator__function_toolset__sub_agents.call_tool__child_workflow'
    assert [step['function_name'] for step in steps] == [
        'DBOS.patch-pydantic_ai:child_workflow_usage',
        'dbos_delegator__model.request',
        child_name,
        'DBOS.getResult',
        'dbos_delegator__model.request',
    ]
    child_id = steps[2]['child_workflow_id']
    assert child_id is not None
    child_steps = await dbos.list_workflow_steps_async(child_id)
    assert [step['function_name'] for step in child_steps] == ['dbos_worker__model.request']


@pytest.mark.parametrize(
    ('name', 'sub_agents'),
    [
        pytest.param('budgeted', lambda: SubAgents[None](agents=[SubAgent(dbos_worker, max_calls=1)]), id='max_calls'),
        pytest.param(
            'task_control',
            lambda: SubAgents[None](agents=[SubAgent(dbos_worker)], task_control=TaskControl()),
            id='task_control',
        ),
    ],
)
async def test_child_workflow_rejects_options_that_need_the_parent_run(
    dbos: DBOS, name: str, sub_agents: Callable[[], SubAgents[None]]
) -> None:
    agent = Agent(
        FunctionModel(_delegator),
        name=f'dbos_{name}_delegator',
        deps_type=type(None),
        capabilities=[
            sub_agents(),
            SetToolMetadata(tools=['delegate_task'], dbos={'child_workflow': {}}),
            DBOSDurability[None](),
        ],
    )

    @DBOS.workflow(name=f'subagents_{name}_child_workflow')
    async def workflow() -> str:
        return (await agent.run('Delegate it')).output

    with SetWorkflowID(str(uuid.uuid4())), pytest.raises(UserError, match='does not support'):
        await workflow()


async def test_background_task_runs_in_the_foreground_and_survives_recovery(dbos: DBOS) -> None:
    """DBOS has no `ctx.in_flight` until #14500, so nothing would wait for a background task."""
    events = EventKinds()
    calls: list[str] = []

    def work(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('worker')
        return ModelResponse(parts=[TextPart('from the worker')])

    agent = Agent(
        background_parent(),
        name='subagents_background',
        deps_type=type(None),
        capabilities=[
            SubAgents[None](agents=[SubAgent(Agent(FunctionModel(work), name='worker'))], task_control=TaskControl()),
            events,
            DBOSDurability[None](),
        ],
    )

    @DBOS.workflow(name='subagents_background')
    async def workflow() -> list[str]:
        events.kinds.clear()
        result = await agent.run('Delegate it')
        return [str(part.content) for part in result.new_messages()[2].parts if isinstance(part, ToolReturnPart)]

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id), pytest.warns(UserWarning, match='runs a background delegation in the foreground'):
        [returned] = await workflow()
    assert returned.endswith('(ok):\nfrom the worker')
    assert events.kinds == ['sub_agents.task_assigned', 'sub_agents.task_started', 'sub_agents.task_completed']
    steps = await dbos.list_workflow_steps_async(workflow_id)

    # Re-execute the workflow function from its last step, the way recovery does.
    with pytest.warns(UserWarning, match='runs a background delegation in the foreground'):
        handle = await DBOS.fork_workflow_async(workflow_id, len(steps))
        [recovered] = await handle.get_result(polling_interval_sec=0.01)
    assert recovered.endswith('(ok):\nfrom the worker')
    assert calls == ['worker'], 'recovery ran the task again'


async def test_parent_deny_unanswered_reaches_a_durable_child_in_the_workflow(dbos: DBOS) -> None:
    """A delegate bound to `DBOSDurability` accepts the parent's forwarded `DenyUnanswered` inside the workflow."""
    observed: list[str] = []
    child_agent = Agent(
        call_then_echo('ask_user_question', {'questions': QUESTION}, 'q1', 'child done', observed),
        name='deny_child',
        capabilities=[AskUser[object](answerer=None), DBOSDurability[object]()],
    )
    parent = Agent(
        call_then_echo('delegate_task', {'agent_name': 'deny_child', 'task': 'ask'}, 'd1', 'parent done'),
        name='deny_parent',
        capabilities=[
            DenyUnanswered[object](),
            SubAgents[object](agents=[SubAgent(child_agent)]),
            DBOSDurability[object](),
        ],
    )

    @DBOS.workflow(name='deny_parent_workflow')
    async def workflow() -> str:
        return (await parent.run('delegate')).output

    assert await workflow() == 'parent done'
    assert observed == [DEFAULT_QUESTION_MESSAGE]


async def test_delegation_to_self_alongside_other_agents_survives_recovery(dbos: DBOS) -> None:
    """With `include_self=True` next to other delegates, `worker` runs in the `delegate` step and `self` in the workflow."""
    calls: list[str] = []
    agent = Agent(
        delegate_each(('worker', 'self'), calls),
        name='subagents_mixed',
        deps_type=type(None),
        capabilities=[
            SubAgents[None](agents=[SubAgent(worker(calls))], include_self=True, agent_folders=None),
            DBOSDurability[None](),
        ],
    )

    @DBOS.workflow(name='subagents_mixed')
    async def workflow() -> str:
        return (await agent.run('go')).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await workflow() == 'lead got: from the worker, from the child'
    assert calls == ['lead', 'worker', 'lead', 'child', 'lead']
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert [step['function_name'] for step in steps] == [
        'subagents_mixed__model.request',
        'subagents_mixed__capability__sub_agents.delegate',
        'subagents_mixed__model.request',
        'subagents_mixed__model.request',
        'subagents_mixed__model.request',
    ]

    calls.clear()
    handle = await DBOS.fork_workflow_async(workflow_id, len(steps) + 1)
    assert await handle.get_result(polling_interval_sec=0.01) == 'lead got: from the worker, from the child'
    assert calls == [], 'recovery ran the delegated agents again'


def _run_of(span: ReadableSpan) -> str:
    """Which of `run_in_lockstep`'s runs a span is for, from the messages it records."""
    attributes = span.attributes or {}
    recorded = str(attributes.get('pydantic_ai.all_messages') or attributes.get('gen_ai.input.messages'))
    [run] = [run for run in ('prompt-a', 'prompt-b') if run in recorded]
    return run


async def test_each_run_gets_its_own_tasks_and_spans_when_two_runs_are_advanced_from_one_workflow(dbos: DBOS) -> None:
    """Two runs opened with `iter()` in one workflow and advanced in turn: a task's events reach the run that delegated
    it, and each run's model request spans are under that run's own `invoke_agent` span."""
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    child = Agent(TestModel(call_tools=[], custom_output_text='findings for a'), name='researcher', description='R')
    events = TaskEvents()
    parent = Agent(
        delegating_parent(background=False),
        name='subagents_lockstep',
        deps_type=str,
        capabilities=[
            SubAgents[str](agents=[SubAgent(child, name='researcher')]),
            events,
            Instrumentation(settings=InstrumentationSettings(tracer_provider=tracer_provider, include_content=True)),
            DBOSDurability[str](),
        ],
    )

    @DBOS.workflow(name='subagents_lockstep')
    async def workflow() -> tuple[str, str]:
        result_a, result_b = await run_in_lockstep(parent)
        return result_a.output, result_b.output

    with SetWorkflowID(str(uuid.uuid4())):
        assert await workflow() == ('reported=True', 'reported=False')

    assert {deps for deps, _ in events.seen} == {'A'}
    assert {kind for _, kind in events.seen} == {'sub_agents.delegation_start', 'sub_agents.delegation_end'}
    spans = exporter.get_finished_spans()
    by_id = {span.context.span_id: span for span in spans if span.context is not None}
    chats = [span for span in spans if span.name.startswith('chat ') and span.parent is not None]
    parents = {
        (_run_of(span), by_id[span.parent.span_id].name, _run_of(by_id[span.parent.span_id]))
        for span in chats
        if span.parent is not None
    }
    assert parents == {
        ('prompt-a', 'invoke_agent subagents_lockstep', 'prompt-a'),
        ('prompt-b', 'invoke_agent subagents_lockstep', 'prompt-b'),
    }
