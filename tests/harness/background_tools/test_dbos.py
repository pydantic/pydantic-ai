"""DBOS integration tests for `BackgroundTools`."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Generator
from pathlib import Path

import anyio
import pytest

try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID, StepInfo, WorkflowHandleAsync

    from pydantic_ai.durable_exec.dbos import DBOSDurability, resolve_external_event
except ImportError:  # pragma: lax no cover
    pytest.skip('dbos not installed', allow_module_level=True)

from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextContent,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import DeferredToolRequests
from pydantic_ai.toolsets.function import FunctionToolset
from pydantic_ai_harness import BackgroundTools
from tests._timeouts import READINESS_WAIT_TIMEOUT

# DBOS launches once per process, like the other harness DBOS tests in this group.
pytestmark = pytest.mark.xdist_group(name='harness-dbos')


class _ProcessCrash(BaseException):
    """Stands in for the process dying: DBOS leaves the workflow `PENDING` for recovery."""


class _Gates:
    """Orders the first run's steps, so the background tool's second step starts while the run waits."""

    def __init__(self, *, crash: bool = True) -> None:
        self.crash = crash
        self.may_sleep = asyncio.Event()
        """Set once `search` is under way: its body started (first run), or it returned its recorded result (replay)."""
        self.may_finish_search = asyncio.Event()
        """Set as the foreground tool starts its durable sleep."""
        self.summarized = asyncio.Event()
        if not crash:
            # On recovery each tool's own workflow resumes from its last recorded step, and the other may not run.
            self.may_sleep.set()
            self.summarized.set()


_gates = _Gates()


@DBOS.step()
async def search() -> str:
    _gates.may_sleep.set()
    await _gates.may_finish_search.wait()  # a slow step: it finishes only once the run is waiting
    return 'found'


@DBOS.step()
async def summarize() -> str:
    return 'summary'


async def research() -> str:
    """Research the topic."""
    await search()
    # On replay `search` returns its recorded result without running its body, so this lets the foreground tool sleep,
    # and `summarize` reserves its step number before that tool resumes: the race the replay loses, made deterministic.
    _gates.may_sleep.set()
    summary = await summarize()
    _gates.summarized.set()
    return summary


@DBOS.step()
async def prepare() -> str:
    return 'prepared'


async def pause() -> str:
    """Wait a while in workflow code."""
    await prepare()
    await _gates.may_sleep.wait()
    # `DBOS.sleep_async` reserves its step number before it first yields, so `search` finishes after that.
    _gates.may_finish_search.set()
    await DBOS.sleep_async(0.01)  # real-wait: DBOS has no clock to inject; the sleep is only the wait's step
    await _gates.summarized.wait()
    if _gates.crash:
        raise _ProcessCrash
    return 'paused'


def _model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Calls both tools in one response, then answers."""
    if len(messages) > 1:
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(
        parts=[ToolCallPart('research', {}, tool_call_id='research'), ToolCallPart('pause', {}, tool_call_id='pause')]
    )


# Module scope builds the agent and registers its DBOS workflow, which DBOS requires before launch.
_AGENT = Agent(
    FunctionModel(_model),
    name='background_tools_dbos',
    deps_type=type(None),
    toolsets=[
        FunctionToolset[None](tools=[research], id='background', metadata={'background': True}),
        FunctionToolset[None](tools=[pause], id='pause'),
    ],
    capabilities=[BackgroundTools[None](), DBOSDurability[None]()],
)


@DBOS.workflow(name='background_tools_dbos_workflow')
async def _workflow() -> str:
    return (await _AGENT.run('go')).output


# A background step keeps running while the run waits for an approval, and recovery does not ask again.

_investigate_calls: list[str] = []
_gated_calls: list[str] = []
_tokens: list[str] = []
_asked: list[anyio.Event] = []
_investigate_may_finish: list[anyio.Event] = []
_investigate_finished: list[anyio.Event] = []
_investigate_returned: list[anyio.Event] = []


@DBOS.step(name='investigate')
async def _investigate_step() -> str:
    _investigate_calls.append('investigate')
    # Still running when the run starts waiting for the approval, and finishing while it waits.
    await _investigate_may_finish[-1].wait()
    _investigate_finished[-1].set()
    return 'durable result'


async def investigate() -> str:
    """Investigate the topic."""
    result = await _investigate_step()
    _investigate_returned[-1].set()
    return result


async def gated() -> str:
    """Do something that needs approval."""
    # A replay gets the approval from its recorded steps, so without this it can send the next model request
    # before the replayed background call returns: the model then asks again, for an approval nobody resolves.
    await _investigate_returned[-1].wait()
    _gated_calls.append('gated')
    return 'approved'


def _background_result(messages: list[ModelMessage]) -> bool:
    return any(
        isinstance(part, UserPromptPart)
        and not isinstance(part.content, str)
        and any(
            isinstance(item, TextContent)
            and item.content == '<tool_result tool_name="investigate" tool_call_id="investigate-call">'
            for item in part.content
        )
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


def _approval_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if _background_result(messages):
        return ModelResponse(parts=[TextPart(content='done')])
    return ModelResponse(
        parts=[
            ToolCallPart(tool_name='investigate', args={}, tool_call_id='investigate-call'),
            ToolCallPart(tool_name='gated', args={}, tool_call_id='gated-call'),
        ]
    )


async def _hand_on(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> None:
    _tokens.append(token)
    _asked[-1].set()


_APPROVAL_AGENT = Agent(
    FunctionModel(_approval_model),
    name='background_tools_dbos_agent',
    deps_type=type(None),
    toolsets=[
        FunctionToolset[None](tools=[investigate], id='background-tools', metadata={'background': True}),
        FunctionToolset[None](tools=[Tool(gated, requires_approval=True)], id='gated-tools'),
    ],
    capabilities=[
        BackgroundTools[None](),
        DBOSDurability[None](),
        HandleDeferredToolCalls[None](_hand_on),
    ],
)


@DBOS.workflow()
async def _approval_workflow(prompt: str) -> str:
    return (await _APPROVAL_AGENT.run(prompt)).output


async def _result(handle: WorkflowHandleAsync[str], *, polling_interval_sec: float = 1.0) -> str:
    """The workflow's result, failing instead of hanging if it never finishes."""
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        return await handle.get_result(polling_interval_sec=polling_interval_sec)


@pytest.fixture
def dbos_config(tmp_path: Path) -> DBOSConfig:
    return {'name': 'background_tools_dbos', 'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}'}


@pytest.fixture
def dbos(dbos_config: DBOSConfig) -> Generator[DBOS, None, None]:
    instance = DBOS(config=dbos_config)
    DBOS.launch()
    # On SQLite, DBOS polls for messages every second; poll more often so a resolved wait ends right away.
    instance._sys_db._notification_listener_polling_interval_sec = 0.01  # pyright: ignore[reportPrivateUsage]
    try:
        yield instance
    finally:
        DBOS.destroy()


async def test_recovery_during_a_wait_in_workflow_code(dbos: DBOS, dbos_config: DBOSConfig) -> None:
    """A background tool's step that starts while the run waits in workflow code keeps its recorded result on recovery.

    DBOS numbers steps in the order they start. Run in the run's workflow, `summarize` would start during the durable
    sleep, and on replay, where `search` returns its recorded result at once, before it, taking the sleep's step
    number (https://github.com/pydantic/pydantic-ai/issues/14500). Each tool call runs in a workflow of its own.
    """
    global _gates
    _gates = _Gates()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await _workflow()

    _gates = _Gates(crash=False)
    # The process dies, and relaunching DBOS recovers every pending workflow: the run's and its `pause` tool call's.
    DBOS.destroy(destroy_registry=False)
    DBOS(config=dbos_config)
    DBOS.launch()
    handle: WorkflowHandleAsync[str] = await DBOS.retrieve_workflow_async(workflow_id)
    assert await handle.get_result(polling_interval_sec=0.01) == 'done'

    # The background call recorded its steps in a workflow of its own, and its result at a step of the run's
    # reserved before the tools started; the foreground call's steps are the run's own.
    steps = [step['function_name'] for step in await DBOS.list_workflow_steps_async(workflow_id)]
    assert steps[:5] == [
        'background_tools_dbos__model.request',
        'DBOS.patch-pydantic_ai:concurrent_units',
        'background_tools_dbos__concurrent_unit',
        'prepare',
        'DBOS.sleep',
    ]
    # The background result comes with the foreground one or in a request of its own, after the recovery point.
    assert set(steps[5:]) == {'background_tools_dbos__model.request'}
    [unit] = [
        w.workflow_id for w in await DBOS.list_workflows_async() if w.workflow_id.startswith(f'{workflow_id}-unit-')
    ]
    assert [s['function_name'] for s in await DBOS.list_workflow_steps_async(unit)] == [
        'search',
        'summarize',
    ]


def _recorded_the_wait_and_the_background_result(steps: list[StepInfo]) -> bool:
    names = {step['function_name'] for step in steps}
    # The background call recorded its result in its reserved step, once its own workflow ran `investigate`.
    investigate_recorded = any(
        step['function_name'] == 'background_tools_dbos_agent__concurrent_unit'
        and step['completed_at_epoch_ms'] is not None
        for step in steps
    )
    return 'DBOS.sleep' in names and investigate_recorded


async def _stop_while_waiting(dbos: DBOS, handle: WorkflowHandleAsync[str]) -> None:
    """Stop the workflow's execution while it waits, as if its process died, leaving the workflow pending.

    It waits until the workflow recorded `ask`'s step and set up the receive, whose timeout DBOS records as a sleep:
    `ask` hands the token on before its step records the result, so a stop before then would run the step again.
    The background step returns before DBOS records its result too, so it also waits for that result.
    """
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        # real-wait: nothing in the process signals that DBOS recorded the steps, so poll the system database
        while not _recorded_the_wait_and_the_background_result(
            await dbos.list_workflow_steps_async(handle.workflow_id)
        ):
            await anyio.sleep(0.01)
    # The handle's task only shields the task running the workflow, so cancelling it wouldn't stop the workflow:
    # cancel the running task itself, the only one in this process while the test waits.
    [execution] = [task for task in dbos._workflow_tasks if not task.done()]  # pyright: ignore[reportPrivateUsage]
    execution.cancel()
    with pytest.raises(asyncio.CancelledError):
        await execution
    status = await DBOS.get_workflow_status_async(handle.workflow_id)
    assert status is not None and status.status == 'PENDING'


async def test_a_background_step_runs_through_an_approval_wait_and_recovery_does_not_ask_again(dbos: DBOS) -> None:
    _asked.append(anyio.Event())
    _investigate_may_finish.append(anyio.Event())
    _investigate_finished.append(anyio.Event())
    _investigate_returned.append(anyio.Event())
    workflow_id = f'background-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id):
        handle = await DBOS.start_workflow_async(_approval_workflow, 'go')
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await _asked[-1].wait()
        # The background step finishes while the run waits for the approval.
        _investigate_may_finish[-1].set()
        await _investigate_finished[-1].wait()
    [token] = _tokens

    # The execution stops while it waits, as if its process died, and a new one takes over.
    await _stop_while_waiting(dbos, handle)
    # The background call's result replays from its step, reserved before the wait, without running its body again,
    # so it's back before the approval resolves: the event from the first execution stays set.
    resumed = await DBOS.resume_workflow_async(workflow_id)
    await resolve_external_event(token, {'approvals': {'gated-call': True}})
    # The model only answers `'done'` once it has the background result, which comes with the approved call's.
    assert await _result(resumed, polling_interval_sec=0.01) == 'done'
    assert _tokens == [token], 'the resumed workflow does not ask again'
    assert _investigate_calls == ['investigate'], 'the resumed workflow replays the background step'
    assert _gated_calls == ['gated']

    steps = await dbos.list_workflow_steps_async(workflow_id)
    # The background call's step was reserved when the tool calls started, before the wait, so the replay finds it
    # there; `investigate` is a step of the call's own workflow.
    assert [step['function_name'] for step in steps] == [
        'background_tools_dbos_agent__model.request',
        'DBOS.patch-pydantic_ai:concurrent_units',
        'background_tools_dbos_agent__concurrent_unit',
        'background_tools_dbos_agent__external_event.deferred_tool_calls',
        'background_tools_dbos_agent__external_event.deferred_tool_calls.ask',
        'DBOS.recv',
        'DBOS.sleep',
        'background_tools_dbos_agent__model.request',
    ]

    # A fork from the last step replays the whole run, the background step and the wait included.
    fork = await DBOS.fork_workflow_async(workflow_id, steps[-1]['function_id'])
    assert await _result(fork, polling_interval_sec=0.01) == 'done'
    assert _tokens == [token]
    assert _investigate_calls == ['investigate']


async def test_a_unit_whose_run_has_ended_fails_instead_of_waiting(dbos: DBOS) -> None:
    """A recovered unit workflow whose run's workflow already ended won't be handed its work, so it fails."""
    global _gates
    _gates = _Gates(crash=False)
    run_id = str(uuid.uuid4())
    with SetWorkflowID(run_id):
        assert await _workflow() == 'done'
    durability = DBOSDurability.from_agent(_AGENT)
    assert durability is not None
    unit_workflow = durability._concurrent_unit_workflow  # pyright: ignore[reportPrivateUsage]
    assert unit_workflow is not None
    with SetWorkflowID(f'{run_id}-orphan'):
        handle = await DBOS.start_workflow_async(unit_workflow, run_id)
    with pytest.raises(RuntimeError, match='that started this unit has ended'):
        await handle.get_result(polling_interval_sec=0.01)


async def lookup() -> str:
    """Look something up."""
    return 'found'


def _lookup_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1:
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(parts=[ToolCallPart('lookup', {}, tool_call_id=f'lookup-{i}') for i in range(2)])


_PLAIN_AGENT = Agent(
    FunctionModel(_lookup_model),
    name='background_tools_dbos_plain',
    deps_type=type(None),
    toolsets=[FunctionToolset[None](tools=[lookup], id='background', metadata={'background': True})],
    capabilities=[BackgroundTools[None](), DBOSDurability[None]()],
)


async def test_background_tools_outside_a_workflow_leave_nothing_behind(dbos: DBOS) -> None:
    """Outside a DBOS workflow, a background call isn't dispatched as a unit, so the durability keeps no state for it."""
    assert (await _PLAIN_AGENT.run('go')).output == 'done'
    durability = DBOSDurability.from_agent(_PLAIN_AGENT)
    assert durability is not None
    assert durability._dispatched_tool_calls == {}  # pyright: ignore[reportPrivateUsage]
    assert durability._tool_call_executions == {}  # pyright: ignore[reportPrivateUsage]


class _Interrupt:
    """Holds a background call until the process dies, then lets it finish on recovery."""

    def __init__(self, *, crash: bool) -> None:
        self.crash = crash
        self.started = asyncio.Event()
        self.runs = 0


_interrupt = _Interrupt(crash=True)


@DBOS.step()
async def _slow_step() -> str:
    _interrupt.runs += 1
    _interrupt.started.set()
    if _interrupt.crash:
        await asyncio.Event().wait()  # never set: the process dies first
    return 'slow'


async def slow() -> str:
    """Look into it slowly."""
    return await _slow_step()


async def interrupt() -> str:
    """Interrupt."""
    if _interrupt.crash:
        await _interrupt.started.wait()
        raise _ProcessCrash
    return 'interrupted'


def _interrupt_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) > 1:
        return ModelResponse(parts=[TextPart('done')])
    return ModelResponse(
        parts=[ToolCallPart('slow', {}, tool_call_id='slow'), ToolCallPart('interrupt', {}, tool_call_id='interrupt')]
    )


_INTERRUPTED_AGENT = Agent(
    FunctionModel(_interrupt_model),
    name='background_tools_dbos_interrupted',
    deps_type=type(None),
    toolsets=[
        FunctionToolset[None](tools=[slow], id='background', metadata={'background': True}),
        FunctionToolset[None](tools=[interrupt], id='interrupt'),
    ],
    capabilities=[BackgroundTools[None](), DBOSDurability[None]()],
)


@DBOS.workflow(name='background_tools_dbos_interrupted_workflow')
async def _interrupted_workflow() -> str:
    return (await _INTERRUPTED_AGENT.run('go')).output


async def test_recovery_attaches_to_a_unit_dbos_recovered_first(dbos: DBOS, dbos_config: DBOSConfig) -> None:
    """A unit left running by a crash is recovered by DBOS alongside the run, which hands it its work again."""
    global _interrupt
    _interrupt = _Interrupt(crash=True)
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id), pytest.raises(_ProcessCrash):
        await _interrupted_workflow()

    _interrupt = _Interrupt(crash=False)
    DBOS.destroy(destroy_registry=False)
    DBOS(config=dbos_config)
    DBOS.launch()
    handle: WorkflowHandleAsync[str] = await DBOS.retrieve_workflow_async(workflow_id)
    assert await handle.get_result(polling_interval_sec=0.01) == 'done'
    assert _interrupt.runs == 1
