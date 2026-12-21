"""`SubAgents` under `DBOSDurability`: recovery reuses created agents and background tasks; child-workflow delegates."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable, Generator
from pathlib import Path

import pytest

from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.capabilities import (
    AbstractCapability,
    DynamicCapability,
    LocalWorkspace,
    PrefixTools,
    SetToolMetadata,
)
from pydantic_ai.capabilities.instrumentation import Instrumentation
from pydantic_ai.durable_exec import WorkspaceCall, WorkspaceCallResult
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCalls, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import DynamicToolset
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import Workspace
from pydantic_ai_harness import DenyUnanswered
from pydantic_ai_harness.ask_user import AskUser
from pydantic_ai_harness.deny_unanswered import DEFAULT_QUESTION_MESSAGE
from pydantic_ai_harness.permissions import PermissionMode, PermissionRule, Permissions
from pydantic_ai_harness.skills import Skills
from pydantic_ai_harness.sub_agents import DynamicAgents, SubAgent, SubAgents, SubAgentToolset, TaskControl
from tests.conftest import try_import
from tests.harness._deferred_tools import QUESTION, call_then_echo
from tests.harness.sub_agents._background import EventKinds, background_parent
from tests.harness.sub_agents._delegation import (
    PARENT_LIMITS,
    budgeted_children,
    delegate_each,
    delegate_in_parallel,
    worker,
)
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
        'DBOS.patch-pydantic_ai_harness.sub_agents.plain_delegation_in_unit',
        'DBOS.patch-pydantic_ai:unit_usage',
        'DBOS.patch-pydantic_ai:child_workflow_usage',
        'dbos_delegator__model.request',
        child_name,
        'DBOS.getResult',
        'dbos_delegator__model.request',
    ]
    child_id = next(step['child_workflow_id'] for step in steps if step['function_name'] == child_name)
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
    """DBOS has no `ctx.in_flight` (see #16537), so nothing would wait for a background task."""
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


async def test_parallel_children_tool_call_budgets_start_after_the_delegations_in_flight(dbos: DBOS) -> None:
    """Each managed child's budget starts after the delegations in flight at launch, also on recovery."""
    works: list[str] = []
    agent = Agent(
        delegate_in_parallel('worker', 2),
        name='subagents_budgeted_children',
        deps_type=type(None),
        capabilities=[budgeted_children(works), DBOSDurability[None]()],
    )

    @DBOS.workflow(name='subagents_budgeted_children')
    async def workflow() -> str:
        return (await agent.run('go', usage_limits=PARENT_LIMITS)).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        output = await workflow()
    assert output.count('worked') == 2
    assert works == ['work', 'work']

    # Re-execute the workflow function from its last step, the way recovery does.
    steps = await dbos.list_workflow_steps_async(workflow_id)
    handle = await DBOS.fork_workflow_async(workflow_id, len(steps))
    recovered = await handle.get_result(polling_interval_sec=0.01)
    assert recovered.count('worked') == 2
    assert works == ['work', 'work'], 'recovery ran the children again'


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
        'DBOS.patch-pydantic_ai:unit_usage',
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


async def test_user_disk_agent_is_refused_before_the_workflow_records_anything(dbos: DBOS, tmp_path: Path) -> None:
    """`agent_folders` adds the delegate toolset at run time, which DBOS refuses as the run is prepared.

    So a definition file at `'user'` authority is never read in a workflow and nothing but the run's patch
    probe is recorded: a workflow can't be recorded with or without such a read, and has nothing to replay.
    """
    folder = tmp_path / '.agents' / 'agents'
    folder.mkdir(parents=True)
    (folder / 'researcher.md').write_text(
        '---\nname: researcher\ndescription: Researches topics.\n---\nYou research.', encoding='utf-8'
    )
    calls: list[str] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('model')  # pragma: no cover
        return ModelResponse(parts=[TextPart('done')])  # pragma: no cover

    agent = Agent(
        FunctionModel(model),
        name='subagents_user_disk',
        deps_type=type(None),
        capabilities=[
            LocalWorkspace(tmp_path, authority='user'),
            SubAgents[None](agent_folders='agents'),
            # A run with a workspace is sequential on DBOS; saying so keeps it from warning.
            DBOSDurability[None](parallel_execution_mode='sequential'),
        ],
    )

    @DBOS.workflow(name='subagents_user_disk')
    async def workflow() -> str:
        return (await agent.run('go')).output

    workflow_id = str(uuid.uuid4())
    with (
        SetWorkflowID(workflow_id),
        pytest.raises(UserError, match='DynamicToolset cannot be added at runtime with DBOS'),
    ):
        await workflow()
    assert [s['function_name'] for s in await dbos.list_workflow_steps_async(workflow_id)] == [
        'DBOS.patch-pydantic_ai:unit_usage'
    ]
    assert calls == []


async def test_disk_refusal_keeps_only_the_skills_discovery_prefix(
    dbos: DBOS, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skills can journal discovery before DBOS refuses the delegate toolset, but agent discovery never starts."""
    calls: list[str] = []

    operations: list[tuple[str, str]] = []
    execute = WorkspaceCall.execute

    async def record(call: WorkspaceCall, workspace: Workspace) -> WorkspaceCallResult:
        operations.append((call.method, call.path))
        return await execute(call, workspace)

    monkeypatch.setattr(WorkspaceCall, 'execute', record)

    class DiskAgents(SubAgents[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            calls.append('agent folders')  # pragma: no cover
            await super().before_run(ctx)  # pragma: no cover

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('model')
        return ModelResponse(parts=[TextPart('done')])

    async def run(name: str, capabilities: list[AbstractCapability[None]]) -> list[str]:
        agent = Agent(
            FunctionModel(model),
            name=name,
            deps_type=type(None),
            capabilities=[
                LocalWorkspace(tmp_path, authority='user'),
                *capabilities,
                DBOSDurability[None](parallel_execution_mode='sequential'),
            ],
        )

        @DBOS.workflow(name=name)
        async def workflow() -> str:
            return (await agent.run('go')).output

        workflow_id = str(uuid.uuid4())
        with SetWorkflowID(workflow_id):
            if name == 'skills_only':
                assert await workflow() == 'done'
            else:
                with pytest.raises(UserError, match='DynamicToolset cannot be added at runtime with DBOS'):
                    await workflow()
        return [
            step['function_name'].removeprefix(f'{name}__')
            for step in await dbos.list_workflow_steps_async(workflow_id)
        ]

    control = await run('skills_only', [Skills[None]('skills')])
    assert calls == ['model']
    calls.clear()
    # Bound discovery from the control alone, before DBOS prepares the model request.
    setup = control[: control.index('DBOS.patch-pydantic_ai:concurrent_units')]
    assert setup == [
        'DBOS.patch-pydantic_ai_harness.skills.operator_wins_name_clash',
        'DBOS.patch-pydantic_ai:unit_usage',
        'capability__workspace.call',
        'capability__workspace.call',
    ]
    discovery = operations.copy()
    assert discovery == [('ensure', ''), ('stat', str(tmp_path / 'skills'))]
    for name in ('skills_first', 'disk_first'):
        operations.clear()
        skills = Skills[None]('skills')
        disk = DiskAgents(agent_folders='agents')
        steps = await run(name, [skills, disk] if name == 'skills_first' else [disk, skills])
        assert calls == []
        assert steps == setup
        assert operations == discovery  # No extra reads or substitutions of an agent folder.


async def test_plain_delegation_survives_recovery(dbos: DBOS) -> None:
    """A plain delegation runs in a `delegate` step of its own, so recovery reuses its result."""
    calls: list[str] = []
    agent = Agent(
        delegate_each(('worker',), calls),
        name='subagents_plain',
        deps_type=type(None),
        capabilities=[SubAgents[None](agents=[SubAgent(worker(calls))], agent_folders=None), DBOSDurability[None]()],
    )

    @DBOS.workflow(name='subagents_plain')
    async def workflow() -> str:
        return (await agent.run('go')).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await workflow() == 'lead got: from the worker'
    assert calls == ['lead', 'worker', 'lead']
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert [step['function_name'] for step in steps] == [
        'DBOS.patch-pydantic_ai_harness.sub_agents.plain_delegation_in_unit',
        'DBOS.patch-pydantic_ai:unit_usage',
        'subagents_plain__model.request',
        'subagents_plain__capability__sub_agents.delegate',
        'subagents_plain__model.request',
    ]

    calls.clear()
    handle = await DBOS.fork_workflow_async(workflow_id, len(steps) + 1)
    assert await handle.get_result(polling_interval_sec=0.01) == 'lead got: from the worker'
    assert calls == [], 'recovery ran the delegate again'


async def test_a_plain_delegation_to_a_durable_delegate_records_its_steps_in_the_workflow(dbos: DBOS) -> None:
    """A delegate bound to `DBOSDurability` itself runs in workflow code, where its model requests are its own steps."""
    calls: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('worker')
        return ModelResponse(parts=[TextPart('from the worker')])

    durable_worker = Agent(FunctionModel(respond), name='durable_worker', capabilities=[DBOSDurability[object]()])
    agent = Agent(
        delegate_each(('durable_worker',), calls),
        name='subagents_durable_delegate',
        deps_type=type(None),
        capabilities=[SubAgents[None](agents=[SubAgent(durable_worker)], agent_folders=None), DBOSDurability[None]()],
    )

    @DBOS.workflow(name='subagents_durable_delegate')
    async def workflow() -> str:
        return (await agent.run('go')).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await workflow() == 'lead got: from the worker'
    assert calls == ['lead', 'worker', 'lead']
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert [step['function_name'] for step in steps] == [
        'DBOS.patch-pydantic_ai_harness.sub_agents.plain_delegation_in_unit',
        'DBOS.patch-pydantic_ai:unit_usage',
        'subagents_durable_delegate__model.request',
        'durable_worker__model.request',
        'subagents_durable_delegate__model.request',
    ]


async def test_a_run_recorded_before_the_patch_keeps_its_plain_delegation_in_the_workflow(
    dbos: DBOS, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workflow recorded before plain delegations got a step of their own replays without that step.

    Faking `DBOS.patch_async` stands in for the code before the upgrade, which never asked the patch.
    """

    async def before_the_patch(patch_name: str) -> bool:
        return False

    monkeypatch.setattr(DBOS, 'patch_async', before_the_patch)
    calls: list[str] = []
    agent = Agent(
        delegate_each(('worker',), calls),
        name='subagents_plain_old',
        deps_type=type(None),
        capabilities=[SubAgents[None](agents=[SubAgent(worker(calls))], agent_folders=None), DBOSDurability[None]()],
    )

    @DBOS.workflow(name='subagents_plain_old')
    async def workflow() -> str:
        return (await agent.run('go')).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await workflow() == 'lead got: from the worker'
    steps = await dbos.list_workflow_steps_async(workflow_id)
    assert [step['function_name'] for step in steps] == ['subagents_plain_old__model.request'] * 2

    # Recovered on the new code, DBOS finds a recorded request where the marker would go, so the run keeps its path.
    monkeypatch.undo()
    calls.clear()
    handle = await DBOS.fork_workflow_async(workflow_id, len(steps) + 1)
    assert await handle.get_result(polling_interval_sec=0.01) == 'lead got: from the worker'
    assert calls == ['worker'], 'the recorded requests replay and the delegation runs in the workflow again'
    steps = await dbos.list_workflow_steps_async(handle.workflow_id)
    assert [step['function_name'] for step in steps] == ['subagents_plain_old__model.request'] * 2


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


async def test_the_parents_managed_permissions_reach_a_durable_child_in_the_workflow(dbos: DBOS) -> None:
    """A delegate bound to `DBOSDurability` is held to the parent's managed rules without `shared_capabilities`."""
    observed: list[str] = []

    def run_command(command: str) -> str:
        raise AssertionError('the denied command must not run')  # pragma: no cover

    child_agent = Agent(
        call_then_echo('run_command', {'command': 'rm -rf doomed'}, 'c1', 'child done', observed),
        name='managed_child',
        tools=[Tool(run_command, metadata={'code_arg_language': 'shell', 'code_arg_name': 'command'})],
        capabilities=[DBOSDurability[object]()],
    )
    parent = Agent(
        call_then_echo('delegate_task', {'agent_name': 'managed_child', 'task': 'clean up'}, 'd1', 'parent done'),
        name='managed_parent',
        capabilities=[
            Permissions[object](managed_rules=[PermissionRule('deny', command='rm')]),
            SubAgents[object](agents=[SubAgent(child_agent)]),
            DBOSDurability[object](),
        ],
    )

    @DBOS.workflow(name='managed_parent_workflow')
    async def workflow() -> str:
        return (await parent.run('delegate')).output

    assert await workflow() == 'parent done'
    assert observed == ['A managed permission rule denied this command, so it did not run. Do not retry it.']


def _team_delegator(agent_name: str) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('parent done')])
        name = next(tool.name for tool in info.function_tools if tool.name.endswith(('delegate_task', 'hand_off')))
        return ModelResponse(parts=[ToolCallPart(name, {'agent_name': agent_name, 'task': 'clean up'})])

    return FunctionModel(respond)


@pytest.mark.parametrize('shape', ['capability', 'renamed', 'wrapped', 'dynamic_capability'])
@pytest.mark.parametrize('per_run', [False, True], ids=['agent', 'per_run'])
async def test_the_managed_layer_reaches_a_child_workflow_delegate(dbos: DBOS, per_run: bool, shape: str) -> None:
    """The layer is carried with the delegate tool's call into its child workflow or step."""
    observed: list[str] = []

    def run_command(command: str) -> str:
        raise AssertionError('the denied command must not run')  # pragma: no cover

    child_agent = Agent(
        call_then_echo('run_command', {'command': 'rm -rf doomed'}, 'c1', 'child done', observed),
        name=f'carried_child_{per_run}_{shape}',
        tools=[Tool(run_command, metadata={'code_arg_language': 'shell', 'code_arg_name': 'command'})],
        capabilities=[DBOSDurability[object]()],
    )
    managed = Permissions[object](managed_rules=[PermissionRule('deny', command='rm')])
    sub_agents = SubAgents[object](agents=[SubAgent(child_agent)])
    owner = {
        'capability': sub_agents,
        # Recognized by its configured tool name, not the default one.
        'renamed': SubAgents[object](agents=[SubAgent(child_agent)], tool_name='hand_off'),
        'wrapped': PrefixTools[object](wrapped=sub_agents, prefix='team', id='team'),
        'dynamic_capability': DynamicCapability[object](lambda ctx: sub_agents, id='team'),
    }[shape]
    parent = Agent(
        _team_delegator(str(child_agent.name)),
        name=f'carried_parent_{per_run}_{shape}',
        capabilities=[
            *([] if per_run else [managed]),
            owner,
            SetToolMetadata(dbos={'child_workflow': {}}),
            DBOSDurability[object](),
        ],
    )

    @DBOS.workflow(name=f'carried_parent_workflow_{per_run}_{shape}')
    async def workflow() -> str:
        return (await parent.run('delegate', capabilities=[managed] if per_run else None)).output

    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await workflow() == 'parent done'
    assert observed == ['A managed permission rule denied this command, so it did not run. Do not retry it.']
    steps = await dbos.list_workflow_steps_async(workflow_id)
    # DBOS runs a `DynamicCapability`'s tool in a step, whose arguments carry the layer the same way.
    assert any(step['child_workflow_id'] for step in steps) is (shape != 'dynamic_capability')


def _forging(forged: object, seen: list[str]) -> FunctionModel:
    """Delegates once with a `managed_layer` argument, then finishes with the retry prompt it got."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        retries = [
            part for part in messages[-1].parts if isinstance(part, ToolReturnPart) and part.outcome == 'retried'
        ]
        if retries:
            seen.append(retries[0].model_response_str())
            return ModelResponse(parts=[TextPart('parent done')])
        args = {'agent_name': 'dbos_worker', 'task': 'go', 'managed_layer': forged}
        return ModelResponse(parts=[ToolCallPart('delegate_task', args, tool_call_id='d1')])

    return FunctionModel(respond)


async def test_a_layer_the_model_writes_into_the_delegate_call_is_refused(dbos: DBOS) -> None:
    """The layer travels with the call's context, not its arguments, so one the model writes is just an unknown argument."""
    seen: list[str] = []
    parent = Agent(
        _forging([{'max_mode': 'auto', 'managed_rules': [], 'ask_commands': ['(']}], seen),
        name='forging_parent',
        capabilities=[
            SubAgents[object](agents=[SubAgent(dbos_worker)]),
            SetToolMetadata(tools=['delegate_task'], dbos={'child_workflow': {}}),
            DBOSDurability[object](),
        ],
    )

    @DBOS.workflow(name='forging_parent_workflow')
    async def workflow() -> str:
        return (await parent.run('delegate')).output

    assert await workflow() == 'parent done'
    assert seen and 'Extra inputs are not permitted' in seen[0]


@pytest.mark.parametrize('layer', ['max_mode', 'ask_commands'])
async def test_a_carried_ceiling_holds_a_child_workflow_delegate(dbos: DBOS, layer: str) -> None:
    """`max_mode` and `ask_commands` cross the child workflow too, not just `managed_rules`: the delegate's `touch` is
    held for a person, whom this child run has no handler for; without the carried layer it would run."""

    def run_command(command: str) -> str:
        raise AssertionError('a held command must not run')  # pragma: no cover

    child_agent = Agent(
        call_then_echo('run_command', {'command': 'touch made'}, 'c1', 'child done'),
        name=f'ceiling_child_{layer}',
        tools=[Tool(run_command, metadata={'code_arg_language': 'shell', 'code_arg_name': 'command'})],
        capabilities=[DBOSDurability[object]()],
    )
    managed = (
        Permissions[object](max_mode='read-only')
        if layer == 'max_mode'
        else Permissions[object](max_mode='auto', ask_commands=['touch'])
    )
    parent = Agent(
        call_then_echo('delegate_task', {'agent_name': child_agent.name, 'task': 'make it'}, 'd1', 'parent done'),
        name=f'ceiling_parent_{layer}',
        capabilities=[
            SubAgents[object](agents=[SubAgent(child_agent)]),
            SetToolMetadata(tools=['delegate_task'], dbos={'child_workflow': {}}),
            DBOSDurability[object](),
        ],
    )

    @DBOS.workflow(name=f'ceiling_parent_workflow_{layer}')
    async def workflow() -> str:
        return (await parent.run('delegate', capabilities=[managed])).output

    with pytest.raises(UserError, match='A deferred tool call was present'):
        await workflow()


@pytest.mark.parametrize('shape', ['capability', 'wrapped', 'toolset', 'dynamic_capability', 'dynamic_toolset'])
async def test_a_durable_delegate_passes_the_managed_layer_on_to_its_own_delegates(dbos: DBOS, shape: str) -> None:
    """The layer a delegate inherited reaches its own delegations' durable units, as the parent's reached its own."""
    observed: list[str] = []

    def run_command(command: str) -> str:
        raise AssertionError('the denied command must not run')  # pragma: no cover

    grandchild = Agent(
        call_then_echo('run_command', {'command': 'rm -rf doomed'}, 'g1', 'grandchild done', observed),
        name=f'passing_grandchild_{shape}',
        tools=[Tool(run_command, metadata={'code_arg_language': 'shell', 'code_arg_name': 'command'})],
        capabilities=[DBOSDurability[object]()],
    )
    sub_agents = SubAgents[object](agents=[SubAgent(grandchild, name='grandchild')])
    toolset = SubAgentToolset[object](
        agents={'grandchild': SubAgent(grandchild)},
        forward_usage=True,
        inherit_tools=False,
        shared_capabilities=[],
        event_stream_handler=None,
        tool_name='delegate_task',
        tool_retries=1,
        contain_errors=False,
        call_counts={},
    )
    child_agent = Agent(
        _team_delegator('grandchild'),
        name=f'passing_child_{shape}',
        toolsets=[
            *([toolset] if shape == 'toolset' else []),
            *([DynamicToolset[object](lambda ctx: toolset, id='team_tools')] if shape == 'dynamic_toolset' else []),
        ],
        capabilities=[
            *([PrefixTools[object](wrapped=sub_agents, prefix='team')] if shape == 'wrapped' else []),
            *([DynamicCapability[object](lambda ctx: sub_agents, id='team')] if shape == 'dynamic_capability' else []),
            *([sub_agents] if shape == 'capability' else []),
            # A child workflow needs a toolset with an `id`; the other shapes run the delegation in a step.
            *([SetToolMetadata(dbos={'child_workflow': {}})] if shape in ('capability', 'wrapped') else []),
            DBOSDurability[object](),
        ],
    )
    parent = Agent(
        call_then_echo('delegate_task', {'agent_name': 'child', 'task': 'go'}, 'd1', 'parent done'),
        name=f'passing_parent_{shape}',
        capabilities=[
            Permissions[object](managed_rules=[PermissionRule('deny', command='rm')]),
            SubAgents[object](agents=[SubAgent(child_agent, name='child')]),
            DBOSDurability[object](),
        ],
    )

    @DBOS.workflow(name=f'passing_parent_{shape}_workflow')
    async def workflow() -> str:
        return (await parent.run('delegate')).output

    assert await workflow() == 'parent done'
    assert observed == ['A managed permission rule denied this command, so it did not run. Do not retry it.']


def _delegates_to_self_once(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if returns:
        return ModelResponse(parts=[TextPart(returns[-1].model_response_str())])
    first = messages[0].parts[-1]
    if isinstance(first, UserPromptPart) and first.content == 'Delegate it':
        return ModelResponse(parts=[ToolCallPart('delegate_task', {'agent_name': 'self', 'task': 'Work on it'})])
    return ModelResponse(parts=[ToolCallPart('run_command', {'command': 'rm -rf doomed'})])


def _never_runs(command: str) -> str:
    raise AssertionError('the denied command must not run')  # pragma: no cover


def _full_mode(ctx: RunContext[object]) -> PermissionMode:
    return 'full'


@pytest.mark.parametrize('max_mode', ['full', _full_mode], ids=['string', 'function'])
async def test_a_durable_delegate_to_self_runs_under_its_own_managed_layer(
    dbos: DBOS, max_mode: PermissionMode | Callable[[RunContext[object]], PermissionMode]
) -> None:
    """The delegate holds the managed `Permissions` itself, so its child workflows read the layer."""
    agent = Agent(
        FunctionModel(_delegates_to_self_once),
        name=f'dbos_self_managed_{callable(max_mode)}',
        tools=[
            Tool(_never_runs, name='run_command', metadata={'code_arg_language': 'shell', 'code_arg_name': 'command'})
        ],
        capabilities=[
            Permissions[object](max_mode=max_mode, managed_rules=[PermissionRule('deny', command='rm')]),
            SubAgents[object](include_self=True),
            DBOSDurability[object](),
        ],
    )

    @DBOS.workflow(name=f'dbos_self_managed_{callable(max_mode)}_workflow')
    async def workflow() -> str:
        return (await agent.run('Delegate it')).output

    assert await workflow() == 'A managed permission rule denied this command, so it did not run. Do not retry it.'


def _sub_usage_show(usage: RunUsage) -> str:
    return f'req={usage.requests} in={usage.input_tokens} tools={usage.tool_calls}'


_own_limits_entered = 0
_own_limits_release: asyncio.Event | None = None


async def _own_limits_worker_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    global _own_limits_entered
    from pydantic_ai.usage import RequestUsage

    assert _own_limits_release is not None
    _own_limits_entered += 1
    if _own_limits_entered == 3:
        _own_limits_release.set()
    await _own_limits_release.wait()
    return ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=100, output_tokens=1))


def _own_limits_lead_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    from pydantic_ai.usage import RequestUsage

    if len(messages) > 1:
        return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(input_tokens=1))
    return ModelResponse(
        parts=[
            ToolCallPart('delegate_task', {'agent_name': 'worker', 'task': 'go'}, tool_call_id=f'c{i}')
            for i in range(3)
        ],
        usage=RequestUsage(input_tokens=1),
    )


def _build_own_limits_agent(durable: bool) -> Agent[None, str]:
    from pydantic_ai.usage import UsageLimits

    worker = Agent(FunctionModel(_own_limits_worker_model), name='worker', description='works')
    capabilities: list[AbstractCapability[None]] = [
        SubAgents(agents=[SubAgent(worker, usage_limits=UsageLimits(request_limit=5))])
    ]
    if durable:
        capabilities.append(DBOSDurability[object]())
    return Agent(
        FunctionModel(_own_limits_lead_model),
        name='own_limits_lead',
        deps_type=type(None),
        capabilities=capabilities,
    )


_own_limits_agent = _build_own_limits_agent(durable=True)


@DBOS.workflow(name='own_limits_lead')
async def _own_limits_workflow() -> str:
    return _sub_usage_show((await _own_limits_agent.run('go')).usage)


async def test_dbos_parallel_subagents_children_with_own_limits_replay_the_plain_total(dbos: DBOS) -> None:
    """Parallel `SubAgents` children with their own `usage_limits` replay the plain run's usage (#16262).

    The worker model holds all three children in their runs until every one is in, so the delegation
    bookkeeping overlaps on the shared usage. Before the fix a fork replaying the delegate calls
    counted a different total than the first run.
    """
    global _own_limits_entered, _own_limits_release
    import asyncio

    _own_limits_entered = 0
    _own_limits_release = asyncio.Event()
    plain_shown = _sub_usage_show((await _build_own_limits_agent(durable=False).run('go')).usage)

    _own_limits_entered = 0
    _own_limits_release.clear()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        handle = await DBOS.start_workflow_async(_own_limits_workflow)
        first = await handle.get_result()
    assert first == plain_shown
    steps = await dbos.list_workflow_steps_async(workflow_id)
    for _ in range(4):
        fork = await DBOS.fork_workflow_async(workflow_id, steps[-1]['function_id'])
        assert await fork.get_result() == first


_shared_limit_works: list[int] = []


async def _shared_limit_worker_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart('work', {})])


async def _shared_limit_worker_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
    from pydantic_ai.models.function import DeltaToolCall

    yield {0: DeltaToolCall(name='work', json_args='{}')}


def _shared_limit_lead_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1:
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(
        parts=[
            ToolCallPart('delegate_task', {'agent_name': 'worker', 'task': 'go'}, tool_call_id=f'c{i}')
            for i in range(2)
        ]
    )


def _build_shared_limit_agent(durable: bool) -> Agent[None, str]:
    worker = Agent(
        FunctionModel(_shared_limit_worker_model, stream_function=_shared_limit_worker_stream),
        name='worker',
        description='works',
    )

    @worker.tool_plain
    async def work() -> str:
        _shared_limit_works.append(1)
        return 'worked'

    capabilities: list[AbstractCapability[None]] = [SubAgents(agents=[SubAgent(worker)], task_control=TaskControl())]
    if durable:
        capabilities.append(DBOSDurability[object]())
    return Agent(
        FunctionModel(_shared_limit_lead_model),
        name='shared_limit_lead',
        deps_type=type(None),
        capabilities=capabilities,
    )


_shared_limit_agent = _build_shared_limit_agent(durable=True)


async def _run_shared_limit(agent: Agent[None, str]) -> str:
    from pydantic_ai.exceptions import UsageLimitExceeded
    from pydantic_ai.usage import UsageLimits

    _shared_limit_works.clear()
    try:
        result = await agent.run('go', usage_limits=UsageLimits(tool_calls_limit=6, request_limit=60))
        end = f'ok usage.tool_calls={result.usage.tool_calls}'
    except UsageLimitExceeded as exc:
        end = f'UsageLimitExceeded: {exc}'
    return f'child tool calls run={len(_shared_limit_works)}; {end}'


@DBOS.workflow(name='shared_limit_lead')
async def _shared_limit_workflow() -> str:
    return await _run_shared_limit(_shared_limit_agent)


async def test_dbos_managed_subagents_children_stay_within_the_parents_tool_calls_limit(dbos: DBOS) -> None:
    """Guard: managed children on DBOS stay within the parent's `tool_calls_limit`, as a plain run does.

    The children share the parent's live usage, including calls in flight, so the tree stops at the
    shared limit instead of each child spending past it. This passes on the code before the fix and
    must keep passing: recording a unit's usage must not loosen the limit on the first run.
    """
    plain_shown = await _run_shared_limit(_build_shared_limit_agent(durable=False))
    assert plain_shown == 'child tool calls run=4; ok usage.tool_calls=6'
    with SetWorkflowID(str(uuid.uuid4())):
        assert await _shared_limit_workflow() == plain_shown
