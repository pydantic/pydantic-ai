"""`Coder` under `TemporalDurability`: its file and shell tools run as activities against the run's workspace.

These tests start a local Temporal dev server via `WorkflowEnvironment.start_local()`.
"""

from __future__ import annotations

import shutil
import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import timedelta
from pathlib import Path

import pytest

try:
    from temporalio import workflow
    from temporalio.client import Client
    from temporalio.common import RetryPolicy
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker
    from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions
    from temporalio.workflow import ActivityConfig

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin, TemporalDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('temporalio not installed', allow_module_level=True)

from pydantic_ai import Agent, AgentRunResultEvent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.file_system import FileReadEvent, FileSystem
from pydantic_ai_harness.repo_context import RepoContext
from pydantic_ai_harness.shell import CommandFinishedEvent, CommandStartedEvent, Shell
from pydantic_ai_harness.tool_output_limits import ToolOutputLimits
from tests.temporal_utils import temporal_dev_server_cache_dir

pytestmark = [pytest.mark.temporal, pytest.mark.xdist_group(name='harness-temporal')]

TEMPORAL_PORT = 7259  # avoid conflict with the other Temporal suites
TASK_QUEUE = 'pydantic-ai-harness-coder-queue'
ACTIVITY_CONFIG = ActivityConfig(
    start_to_close_timeout=timedelta(seconds=60),
    retry_policy=RetryPolicy(maximum_attempts=1),
)
# See tests/spend/test_temporal.py for why these modules pass through.
_SANDBOXED = SandboxRestrictions.default.with_passthrough_modules('coverage', 'annotated_types')
_PASSTHROUGH = _SANDBOXED.with_passthrough_modules('pydantic_ai_harness')

# Module level, as Temporal requires, so the workspace is a checked-in directory: the workflow sandbox
# imports this module again and forbids file I/O there. Its `.gitignore` keeps what the runs write out of git.
WORK = Path(__file__).parent / 'temporal_workspace'

STEPS: list[tuple[str, dict[str, object]]] = [
    ('write_file', {'path': 'notes.txt', 'content': 'hello\n'}),
    ('edit_file', {'path': 'notes.txt', 'replacements': [{'old_text': 'hello', 'new_text': 'hello from temporal'}]}),
    ('read_file', {'path': 'notes.txt'}),
    ('shell', {'command': 'cat notes.txt && echo done'}),
]


def _script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call the file and shell tools in turn, then answer with every tool result, one per line."""
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if len(returns) < len(STEPS):
        name, args = STEPS[len(returns)]
        return ModelResponse(parts=[ToolCallPart(name, args)])
    return ModelResponse(parts=[TextPart('\n---\n'.join(part.model_response_str() for part in returns))])


async def _stream_script(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
    """`_script`, streamed: the durable model request streams."""
    for part in _script(messages, info).parts:
        if isinstance(part, TextPart):
            yield part.content
        else:
            assert isinstance(part, ToolCallPart)
            yield {0: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}


coder_agent = Agent(
    FunctionModel(_script, stream_function=_stream_script),
    name='coder_agent',
    deps_type=type(None),
    capabilities=[
        LocalWorkspace[None](WORK),
        Coder[None](),
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class CoderWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await coder_agent.run(prompt)).output


_activity_events_observed: list[list[tuple[str, bool]]] = []


@workflow.defn
class ActivityEventsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> list[tuple[str, bool]]:
        async with coder_agent.run_stream_events(prompt) as stream:
            events = [event async for event in stream if not isinstance(event, AgentRunResultEvent)]
        observed = [
            (type(event).__name__, event.tool_call_id is not None)
            for event in events
            if isinstance(event, FileReadEvent | CommandStartedEvent | CommandFinishedEvent)
        ]
        # Unsandboxed, so this reaches the test's list on the first run and on the replay alike.
        _activity_events_observed.append(observed)
        return observed


def _delegate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """The parent delegates a write to `self`; the delegate writes the file; each then answers with its tool result."""
    first = messages[0].parts[-1]
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if returns:
        return ModelResponse(parts=[TextPart(returns[-1].model_response_str())])
    if isinstance(first, UserPromptPart) and first.content == 'Delegate it':
        return ModelResponse(parts=[ToolCallPart('delegate_task', {'agent_name': 'self', 'task': 'Write it'})])
    return ModelResponse(
        parts=[ToolCallPart('write_file', {'path': 'delegated.txt', 'content': 'from the delegate\n'})]
    )


async def _stream_delegate(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
    for part in _delegate(messages, info).parts:
        if isinstance(part, TextPart):
            yield part.content
        else:
            assert isinstance(part, ToolCallPart)
            yield {0: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}


delegating_agent = Agent(
    FunctionModel(_delegate, stream_function=_stream_delegate),
    name='delegating_coder_agent',
    deps_type=type(None),
    capabilities=[
        LocalWorkspace[None](WORK),
        Coder[None](),
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class DelegatingWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await delegating_agent.run(prompt)).output


LARGE_OUTPUT = '\n'.join(f'line {i}' for i in range(12_000))
"""A tool result over `Coder`'s 64,000-character limit."""


def dump() -> str:
    """Return a result large enough to spill."""
    return LARGE_OUTPUT


def _dump(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call `dump`, then answer with what the model was sent for it."""
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if returns:
        return ModelResponse(parts=[TextPart(returns[-1].model_response_str())])
    return ModelResponse(parts=[ToolCallPart('dump', {})])


spilling_agent = Agent(
    FunctionModel(_dump),
    name='spilling_coder_agent',
    deps_type=type(None),
    tools=[dump],
    capabilities=[
        LocalWorkspace[None](WORK),
        Coder[None](repo_context=False, sub_agents=False),
        TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class SpillingWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await spilling_agent.run(prompt)).output


def _done(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('done')])


async def _stream_done(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'done'


def _skills_agent(skills: bool) -> Agent[None, str]:
    return Agent(
        FunctionModel(_done, stream_function=_stream_done),
        name='skills_coder_agent',
        deps_type=type(None),
        capabilities=[
            LocalWorkspace[None](WORK),
            Coder[None](repo_context=False, sub_agents=False, skills=skills),
            TemporalDurability[None](activity_config=ACTIVITY_CONFIG),
        ],
    )


_skills_agents = [_skills_agent(skills=True)]
"""The agent `SkillsWorkflow` runs, swapped to record a history as a release before bundled skills did."""


@workflow.defn
class SkillsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _skills_agents[0].run(prompt)).output


@pytest.fixture(scope='module')
def anyio_backend() -> str:
    """Temporal's Python SDK runs on asyncio."""
    return 'asyncio'


@pytest.fixture(scope='module')
async def client() -> AsyncIterator[Client]:
    async with await WorkflowEnvironment.start_local(  # pyright: ignore[reportUnknownMemberType]
        port=TEMPORAL_PORT,
        dev_server_extra_args=['--dynamic-config-value', 'frontend.enableServerVersionCheck=false'],
        download_dest_dir=temporal_dev_server_cache_dir(),
    ):
        yield await Client.connect(f'localhost:{TEMPORAL_PORT}', plugins=[PydanticAIPlugin()])


@pytest.fixture
def workspace() -> Iterator[Path]:
    """Empty the checked-in workspace around each run, keeping its `.gitignore`."""

    def clear() -> None:
        for entry in WORK.iterdir():
            if entry.name == '.gitignore':
                continue
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()

    clear()
    yield WORK
    clear()


@pytest.mark.parametrize('runner', ['sandboxed', 'passthrough'])
async def test_file_and_shell_tools_run_as_activities(client: Client, workspace: Path, runner: str) -> None:
    restrictions = _PASSTHROUGH if runner == 'passthrough' else _SANDBOXED
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[CoderWorkflow],
        plugins=[AgentPlugin(coder_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=restrictions),
    ):
        output = await client.execute_workflow(
            CoderWorkflow.run,
            'edit the notes',
            id=f'test_coder_temporal_{runner}',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )

    assert (workspace / 'notes.txt').read_text() == 'hello from temporal\n'
    written, edited, read, shell = output.split('\n---\n')
    assert written == 'Wrote 6 chars (1 lines) to notes.txt.'
    assert edited == 'Edited notes.txt.'
    assert read.endswith('1\thello from temporal\n')
    assert shell.startswith('hello from temporal\ndone\n')


async def test_file_and_shell_tool_events_arrive_when_their_activity_completes(client: Client, workspace: Path) -> None:
    """`read_file` and `shell` run in activities, whose results carry their events to the workflow (#7971).

    Each event reaches the run's event stream once, and a replay of the history emits the same events from the
    recorded results without running the tools again.
    """
    _activity_events_observed.clear()
    workflow_id = f'test_coder_temporal_events_{uuid.uuid4()}'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ActivityEventsWorkflow],
        plugins=[AgentPlugin(coder_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        await client.execute_workflow(
            ActivityEventsWorkflow.run,
            'edit the notes',
            id=workflow_id,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
        history = await client.get_workflow_handle(workflow_id).fetch_history()

    expected = [
        ('FileReadEvent', True),
        ('CommandStartedEvent', True),
        ('CommandFinishedEvent', True),
    ]
    assert _activity_events_observed == [expected]

    _activity_events_observed.clear()
    replay = await Replayer(
        workflows=[ActivityEventsWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ).replay_workflow(history)
    assert replay.replay_failure is None
    assert _activity_events_observed == [expected]


async def test_delegation_to_self_runs_in_the_workflow(client: Client, workspace: Path) -> None:
    """An activity has no `ctx.model` to run an agent on, so the delegate to `self` runs in the workflow."""
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DelegatingWorkflow],
        plugins=[AgentPlugin(delegating_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_SANDBOXED),
    ):
        output = await client.execute_workflow(
            DelegatingWorkflow.run,
            'Delegate it',
            id='test_coder_temporal_delegation',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )

    assert (workspace / 'delegated.txt').read_text() == 'from the delegate\n'
    assert 'Wrote 18 chars (1 lines) to delegated.txt.' in output


async def test_large_tool_result_spills_in_an_activity_and_replays(client: Client, workspace: Path) -> None:
    """The spill is written by an activity, so a replay reuses the recorded handle instead of writing again."""
    workflow_id = f'test_coder_temporal_spill_{uuid.uuid4()}'
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SpillingWorkflow],
        plugins=[AgentPlugin(spilling_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_SANDBOXED),
    ):
        output = await client.execute_workflow(
            SpillingWorkflow.run,
            'dump it',
            id=workflow_id,
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=60),
        )
        history = await client.get_workflow_handle(workflow_id).fetch_history()

    [spill] = [path for path in (workspace / '.pydantic-ai-harness' / 'tool-output').rglob('*') if path.is_file()]
    assert spill.read_text() == LARGE_OUTPUT
    assert output.startswith(
        f"[Tool output too large ({len(LARGE_OUTPUT):,} chars); stored to handle '{spill}'. "
        f"Read it with read_file(path='{spill}').]"
    )

    spill.unlink()
    replay = await Replayer(
        workflows=[SpillingWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_SANDBOXED),
    ).replay_workflow(history)
    assert replay.replay_failure is None
    assert not spill.exists()


def test_workspace_capabilities_register_their_toolsets() -> None:
    """Each leaf toolset has a stable id, which Temporal needs to name its activities."""
    agent = Agent(
        FunctionModel(_script, stream_function=_stream_script),
        name='workspace_capabilities_agent',
        capabilities=[
            LocalWorkspace(WORK),
            FileSystem(),
            Shell(),
            Shell(id='background_shell', tools=['start_command', 'check_command']),
            RepoContext(tools=['inventory_agent_context']),
            ToolOutputLimits(),
            TemporalDurability(activity_config=ACTIVITY_CONFIG),
        ],
    )
    ids: set[str | None] = set()
    for toolset in agent.toolsets:
        toolset.apply(lambda leaf: ids.add(leaf.id))
    assert {'file_system', 'shell', 'background_shell', 'repo_context', 'tool_output_limits'} <= ids


async def test_a_run_recorded_before_bundled_skills_replays_without_them(client: Client, workspace: Path) -> None:
    """A history without `Coder`'s bundled skills replays on the code that bundles them, skipping their discovery."""
    current = _skills_agents[0]
    _skills_agents[0] = recorded = _skills_agent(skills=False)
    workflow_id = f'test_coder_temporal_skills_{uuid.uuid4()}'
    try:
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[SkillsWorkflow],
            plugins=[AgentPlugin(recorded)],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            await client.execute_workflow(
                SkillsWorkflow.run,
                'hi',
                id=workflow_id,
                task_queue=TASK_QUEUE,
                execution_timeout=timedelta(seconds=60),
            )
            history = await client.get_workflow_handle(workflow_id).fetch_history()
    finally:
        _skills_agents[0] = current

    replay = await Replayer(
        workflows=[SkillsWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ).replay_workflow(history)
    assert replay.replay_failure is None
