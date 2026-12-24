"""`Skills` under `TemporalDurability`: the catalog is read through the durable workspace in `for_run`.

These tests start a local Temporal dev server via `WorkflowEnvironment.start_local()`.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path

import pytest

try:
    from temporalio import workflow
    from temporalio.client import Client, WorkflowHistory
    from temporalio.common import RetryPolicy
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker
    from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions
    from temporalio.workflow import ActivityConfig, NondeterminismError

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin, TemporalDurability
    from tests.harness.skills.temporal_main_recorded_name_clash import (
        MAIN_RECORDED_NAME_CLASH_HISTORY,
        MAIN_RECORDED_NAME_CLASH_WORKFLOW_ID,
        MainRecordedNameClashWorkflow,
    )
except ImportError:  # pragma: lax no cover
    pytest.skip('temporalio not installed', allow_module_level=True)

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.skills import Skills
from tests.temporal_utils import temporal_dev_server_cache_dir

pytestmark = [pytest.mark.temporal, pytest.mark.xdist_group(name='harness-temporal-skills')]

TEMPORAL_PORT = 7257  # avoid conflict with the other Temporal suites
TASK_QUEUE = 'pydantic-ai-harness-skills-queue'
BASE_ACTIVITY_CONFIG = ActivityConfig(
    start_to_close_timeout=timedelta(seconds=60),
    retry_policy=RetryPolicy(maximum_attempts=1),
)
# See tests/spend/test_temporal.py for why these modules pass through.
_RESTRICTIONS = SandboxRestrictions.default.with_passthrough_modules('coverage', 'annotated_types')

# Module level, as Temporal requires, so the workspace is a checked-in directory: the workflow sandbox
# imports this module again and forbids file I/O there.
WORK = Path(__file__).parent / 'temporal_workspace'


_STATEMENT = re.compile(r'<pyai:context id="capability:reviewer">\n(.*)\n</pyai:context>', re.DOTALL)


def _load_reviewer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Load the `reviewer` skill, then answer with the instructions stated after the load."""
    for message in messages:
        for part in message.parts:
            if isinstance(part, SystemPromptPart | UserPromptPart) and isinstance(part.content, str):
                if statement := _STATEMENT.search(part.content):
                    return ModelResponse(parts=[TextPart(statement.group(1))])
    return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'reviewer'})])


skills_agent = Agent(
    FunctionModel(_load_reviewer),
    name='skills_agent',
    deps_type=type(None),
    capabilities=[
        LocalWorkspace[None](WORK),
        Skills[None]('skills'),
        TemporalDurability[None](activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class SkillsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await skills_agent.run(prompt)).output


def _list_then_load_reviewer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """List the skills of a workspace the operator doesn't control, load `reviewer`, then answer with what both tools returned."""
    returns = [
        str(part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    if not returns:
        return ModelResponse(parts=[ToolCallPart('list_skills', {})])
    if len(returns) == 1:
        return ModelResponse(parts=[ToolCallPart('load_skill', {'name': 'reviewer'})])
    return ModelResponse(parts=[TextPart('\n---\n'.join(returns))])


untrusted_skills_agent = Agent(
    FunctionModel(_list_then_load_reviewer),
    name='untrusted_skills_agent',
    deps_type=type(None),
    capabilities=[
        LocalWorkspace[None](WORK, authority='none'),
        Skills[None]('skills'),
        TemporalDurability[None](activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class UntrustedSkillsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await untrusted_skills_agent.run(prompt)).output


def _load_user_reviewer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Load the user's `reviewer` skill, then answer with the framed text the model received after the tool result."""
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('load_skill', {'name': 'reviewer'})])
    framed = [
        ''.join(item.content for item in part.content if isinstance(item, TextContent))
        for part in messages[-1].parts
        if isinstance(part, UserPromptPart) and not isinstance(part.content, str)
    ]
    return ModelResponse(parts=[TextPart('\n---\n'.join(framed))])


user_skills_agent = Agent(
    FunctionModel(_load_user_reviewer),
    name='user_skills_agent',
    deps_type=type(None),
    capabilities=[
        LocalWorkspace[None](WORK, authority='user'),
        Skills[None]('skills'),
        TemporalDurability[None](activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class UserSkillsWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await user_skills_agent.run(prompt)).output


def _read_checklist(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Load the `reviewer` skill, read its checklist, then answer with what the read returned."""
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'reviewer'})])
    for part in messages[-1].parts:
        if isinstance(part, ToolReturnPart) and part.tool_name == 'read_skill_file':
            return ModelResponse(parts=[TextPart(str(part.content))])
    return ModelResponse(
        parts=[ToolCallPart('read_skill_file', {'skill': 'reviewer', 'path': 'references/checklist.md'})]
    )


files_agent = Agent(
    FunctionModel(_read_checklist),
    name='skill_files_agent',
    deps_type=type(None),
    capabilities=[
        LocalWorkspace[None](WORK),
        Skills[None]('skills', read_files=True),
        TemporalDurability[None](activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class SkillFilesWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await files_agent.run(prompt)).output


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


async def test_skills_are_read_through_the_durable_workspace(client: Client) -> None:
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SkillsWorkflow],
        plugins=[AgentPlugin(skills_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        output = await client.execute_workflow(
            SkillsWorkflow.run,
            'review this',
            id='test_skills_temporal',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=25),
        )

    directory = (WORK / 'skills' / 'reviewer').resolve()
    assert output == (
        f'# Skill: reviewer\n\nSkill directory: `{directory}`. Relative paths in this skill resolve against it.'
        '\n\nCheck the tests.'
    )


async def test_untrusted_skills_tools_run_as_activities(client: Client) -> None:
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UntrustedSkillsWorkflow],
        plugins=[AgentPlugin(untrusted_skills_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        output = await client.execute_workflow(
            UntrustedSkillsWorkflow.run,
            'review this',
            id='test_untrusted_skills_temporal',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=25),
        )

    directory = (WORK / 'skills' / 'reviewer').resolve()
    assert output == (
        "{'skills': {'reviewer': 'Review changes.'}}\n---\n"
        f'# Skill: reviewer\n\nSkill directory: `{directory}`. Relative paths in this skill resolve against it.'
        '\n\nCheck the tests.'
    )
    # Each tool's activity gets the skills the run started with in its copy of the run's state, so a worker in another
    # process, which doesn't hold the run's copy of `Skills`, reads only those again.
    history = await client.get_workflow_handle('test_untrusted_skills_temporal').fetch_history()
    tool_calls = [
        json.loads(event.activity_task_scheduled_event_attributes.input.payloads[0].data)
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
        and event.activity_task_scheduled_event_attributes.activity_type.name.endswith('skills_lowered__call_tool')
    ]
    assert [(call['name'], call['serialized_run_context']['_capability_state']) for call in tool_calls] == [
        ('list_skills', {'skills:Skills._run_skills': {'lowered_names': ['reviewer']}}),
        ('load_skill', {'skills:Skills._run_skills': {'lowered_names': ['reviewer']}}),
    ]


async def test_skill_files_are_read_in_an_activity(client: Client) -> None:
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SkillFilesWorkflow],
        plugins=[AgentPlugin(files_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        output = await client.execute_workflow(
            SkillFilesWorkflow.run,
            'review this',
            id='test_skill_files_temporal',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=25),
        )

    assert output == 'Run the full suite.\n'


async def test_a_user_skill_loaded_in_an_activity_reaches_the_conversation(client: Client) -> None:
    # `load_skill` runs as an activity, and the instructions it enqueues still reach the next request as framed data.
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[UserSkillsWorkflow],
        plugins=[AgentPlugin(user_skills_agent)],
        workflow_runner=SandboxedWorkflowRunner(restrictions=_RESTRICTIONS),
    ):
        output = await client.execute_workflow(
            UserSkillsWorkflow.run,
            'review this',
            id='test_user_skills_temporal',
            task_queue=TASK_QUEUE,
            execution_timeout=timedelta(seconds=25),
        )

    directory = (WORK / 'skills' / 'reviewer').resolve()
    assert output == (
        '<pyai:data kind="skills.skill">\n'
        f'# Skill: reviewer\n\nSkill directory: `{directory}`. Relative paths in this skill resolve against it.'
        '\n\nCheck the tests.\n</pyai:data>'
    )


_OPERATOR_WINS_PATCH = 'pydantic_ai_harness.skills.operator_wins_name_clash'


def _name_clash_history() -> WorkflowHistory:
    return WorkflowHistory.from_json(MAIN_RECORDED_NAME_CLASH_WORKFLOW_ID, MAIN_RECORDED_NAME_CLASH_HISTORY.read_text())


def _name_clash_replayer() -> Replayer:
    return Replayer(
        workflows=[MainRecordedNameClashWorkflow],
        plugins=[PydanticAIPlugin()],
        workflow_runner=UnsandboxedWorkflowRunner(),
    )


async def test_a_name_clash_recorded_before_operator_skills_won_replays() -> None:
    """A history of a name clash settled the earlier way, recorded with the code before this change, replays.

    The `'operator'` skill now wins a clash, which asks each skill's authority through workspace activities. A run in
    flight across the upgrade replays without the patch marker, keeps the user's skill as it did, and asks nothing.
    The history was recorded on `main` at 2b71dbe29b4 with `temporal_main_recorded_name_clash.py`, not with this code,
    which a history recorded in the test itself would be.
    """
    history = _name_clash_history()
    activities = [
        event.activity_task_scheduled_event_attributes.activity_type.name.removeprefix(
            'agent__skills_main_recorded_name_clash__'
        )
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
    ]
    assert activities == [*['capability__workspace__call'] * 18, 'model_request']
    assert not any(event.HasField('marker_recorded_event_attributes') for event in history.events)
    # The user's `reviewer` was kept, below `'operator'`: the model was offered the tools that list and load it.
    (completed,) = [
        event.workflow_execution_completed_event_attributes
        for event in history.events
        if event.HasField('workflow_execution_completed_event_attributes')
    ]
    assert json.loads(completed.result.payloads[0].data) == 'list_skills,load_skill'

    # The replay keeps the user's `reviewer` as the recorded run did, skipping the operator's as taken.
    with pytest.warns(UserWarning, match="skill name 'reviewer' is already taken by"):
        replay = await _name_clash_replayer().replay_workflow(history)
    assert replay.replay_failure is None


async def test_a_name_clash_recorded_before_operator_skills_won_needs_the_patch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the patch gate, the replay asks the skills' authority where the history has the model request."""
    real_patched = workflow.patched

    def ungated(patch_id: str) -> bool:
        return patch_id == _OPERATOR_WINS_PATCH or real_patched(patch_id)

    monkeypatch.setattr(workflow, 'patched', ungated)
    replay = await _name_clash_replayer().replay_workflow(_name_clash_history(), raise_on_replay_failure=False)
    assert isinstance(replay.replay_failure, NondeterminismError)
    assert "Activity type of scheduled event 'agent__skills_main_recorded_name_clash__model_request'" in str(
        replay.replay_failure
    )
