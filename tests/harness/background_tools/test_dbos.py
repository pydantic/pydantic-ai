"""DBOS integration tests for `BackgroundTools`."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import anyio
import pytest

try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID, StepInfo, WorkflowHandleAsync

    from pydantic_ai.durable_exec.dbos import DBOSDurability, resolve_external_event
except ImportError:  # pragma: lax no cover
    pytest.skip('dbos not installed', allow_module_level=True)

from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.capabilities import AbstractCapability, HandleDeferredToolCalls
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
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults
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
_investigate_entered: list[anyio.Event] = []
_investigate_may_finish: list[anyio.Event] = []
_investigate_finished: list[anyio.Event] = []


@DBOS.step(name='investigate')
async def _investigate_step() -> str:
    _investigate_calls.append('investigate')
    # Still running when the run starts waiting for the approval, and finishing while it waits.
    await _investigate_may_finish[-1].wait()
    _investigate_finished[-1].set()
    return 'durable result'


async def investigate() -> str:
    """Investigate the topic."""
    # Every execution enters here, the replays included. DBOS numbers the step as soon as the call below starts,
    # before it first yields to the event loop, so whatever waits on this event resumes after the numbering.
    _investigate_entered[-1].set()
    return await _investigate_step()


@dataclass
class _WaitForTheBackgroundStep(AbstractCapability[None]):
    """Holds the approval wait until the background step has its step number.

    DBOS numbers steps in the order they start, so a background step that started during the wait would be
    numbered differently on replay: here it always starts first, in every execution.
    """

    async def handle_deferred_tool_calls(
        self, ctx: RunContext[None], *, requests: DeferredToolRequests
    ) -> DeferredToolResults | None:
        await _investigate_entered[-1].wait()
        return None


def gated() -> str:
    """Do something that needs approval."""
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
        _WaitForTheBackgroundStep(),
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

    # Each tool call recorded its steps in a workflow of its own; the run's records only its model requests.
    steps = await DBOS.list_workflow_steps_async(workflow_id)
    assert [step['function_name'] for step in steps] == [
        'DBOS.patch-pydantic_ai:concurrent_units',
        'background_tools_dbos__model.request',
        'background_tools_dbos__model.request',
    ]
    tool_workflows = {w.workflow_id.rsplit('-', 1)[1]: w.workflow_id for w in await DBOS.list_workflows_async()}
    assert [s['function_name'] for s in await DBOS.list_workflow_steps_async(tool_workflows['research'])] == [
        'search',
        'summarize',
    ]
    assert [s['function_name'] for s in await DBOS.list_workflow_steps_async(tool_workflows['pause'])] == [
        'prepare',
        'DBOS.sleep',
    ]


def _recorded_the_wait_and_the_background_result(steps: list[StepInfo]) -> bool:
    names = {step['function_name'] for step in steps}
    investigate_recorded = any(
        step['function_name'] == 'investigate' and step['completed_at_epoch_ms'] is not None for step in steps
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
    _investigate_entered.append(anyio.Event())
    _investigate_may_finish.append(anyio.Event())
    _investigate_finished.append(anyio.Event())
    workflow_id = f'background-{uuid.uuid4()}'
    with SetWorkflowID(workflow_id):
        handle = await DBOS.start_workflow_async(_approval_workflow, 'go')
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await _asked[-1].wait()
        # The background step has its step number, but its body may not have run yet: DBOS checks for a recorded
        # result first. The recorded steps below show it was numbered before the wait.
        # The background step finishes while the run waits for the approval.
        _investigate_may_finish[-1].set()
        await _investigate_finished[-1].wait()
    [token] = _tokens

    # The execution stops while it waits, as if its process died, and a new one takes over.
    await _stop_while_waiting(dbos, handle)
    _investigate_entered.append(anyio.Event())
    resumed = await DBOS.resume_workflow_async(workflow_id)
    await resolve_external_event(token, {'approvals': {'gated-call': True}})
    # The model only answers `'done'` once it has the background result, which comes with the approved call's.
    assert await _result(resumed, polling_interval_sec=0.01) == 'done'
    assert _tokens == [token], 'the resumed workflow does not ask again'
    assert _investigate_calls == ['investigate'], 'the resumed workflow replays the background step'
    assert _gated_calls == ['gated']

    steps = await dbos.list_workflow_steps_async(workflow_id)
    # The background step was numbered when it started, before the wait, so the replay numbers it the same.
    assert [step['function_name'] for step in steps] == [
        'background_tools_dbos_agent__model.request',
        'investigate',
        'background_tools_dbos_agent__external_event.deferred_tool_calls',
        'background_tools_dbos_agent__external_event.deferred_tool_calls.ask',
        'DBOS.recv',
        'DBOS.sleep',
        'background_tools_dbos_agent__model.request',
    ]

    # A fork from the last step replays the whole run, the background step and the wait included.
    _investigate_entered.append(anyio.Event())
    fork = await DBOS.fork_workflow_async(workflow_id, steps[-1]['function_id'])
    assert await _result(fork, polling_interval_sec=0.01) == 'done'
    assert _tokens == [token]
    assert _investigate_calls == ['investigate']
