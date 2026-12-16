"""A `Skills` name clash under `TemporalDurability`, whose Temporal history was recorded with an earlier release's code.

Two libraries define `reviewer`: the first at `'user'` authority, the second at `'operator'`, with
`duplicate_names='keep_first'`. That code kept the first one without asking either skill's authority, where the current
code asks both and lets the `'operator'` one win, in workflows started after the change: more workspace activities
before the first model request. `test_a_name_clash_recorded_before_operator_skills_won_replays` replays
`MAIN_RECORDED_NAME_CLASH_HISTORY` with the current code, so a run in flight across the upgrade that the change would
break shows up as a non-determinism error. Regenerate the history only from a checkout of the code it should stand
for, with `python -m tests.harness.skills.temporal_main_recorded_name_clash`, and say in the commit which commit it was
recorded at.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import timedelta
from pathlib import Path

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.workflow import ActivityConfig

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.durable_exec.temporal import TemporalDurability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.skills import Skills

MAIN_RECORDED_NAME_CLASH_HISTORY = Path(__file__).parent / 'histories' / 'main_recorded_name_clash.json'
MAIN_RECORDED_NAME_CLASH_WORKFLOW_ID = 'main-recorded-name-clash'

# A fixed path rather than one in the checkout: the history holds the workspace's path, which the replay's workspace
# must match. Only `_record` writes the libraries: they're read through activities, which a replay takes from the
# history, so a replay needs no files there.
NAME_CLASH_WORK = Path('/tmp/pydantic-ai-harness-main-recorded-name-clash')
_SKILL = '---\ndescription: {description}\n---\n\n{body}\n'


# The model request runs in an activity, which a replay takes from the history, so it only runs while recording.
def _list_tools(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:  # pragma: no cover
    """Answer with the tools offered: `list_skills` and `load_skill` when the kept `reviewer` is the user's."""
    return ModelResponse(parts=[TextPart(','.join(sorted(tool.name for tool in info.function_tools)))])


main_recorded_name_clash_agent = Agent(
    FunctionModel(_list_tools),
    name='skills_main_recorded_name_clash',
    deps_type=type(None),
    capabilities=[
        LocalWorkspace[None](NAME_CLASH_WORK, path_authority={str(NAME_CLASH_WORK / 'user_skills'): 'user'}),
        Skills[None](['user_skills', 'operator_skills'], duplicate_names='keep_first'),
        TemporalDurability[None](
            activity_config=ActivityConfig(
                start_to_close_timeout=timedelta(seconds=60), retry_policy=RetryPolicy(maximum_attempts=1)
            )
        ),
    ],
)


@workflow.defn
class MainRecordedNameClashWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await main_recorded_name_clash_agent.run(prompt)).output


async def _record() -> None:  # pragma: no cover
    """Run the workflow to completion on a time-skipping test server and write its history."""
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import UnsandboxedWorkflowRunner, Worker

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin
    from tests.temporal_utils import temporal_dev_server_cache_dir

    for library, description, body in (
        ('user_skills', 'Review changes.', 'Check the tests.'),
        ('operator_skills', "Review changes the operator's way.", 'Run the full suite.'),
    ):
        skill_file = NAME_CLASH_WORK / library / 'reviewer' / 'SKILL.md'
        skill_file.parent.mkdir(parents=True, exist_ok=True)
        skill_file.write_text(_SKILL.format(description=description, body=body))

    async with await WorkflowEnvironment.start_time_skipping(
        plugins=[PydanticAIPlugin()], download_dest_dir=temporal_dev_server_cache_dir()
    ) as env:
        task_queue = f'main-recorded-name-clash-{uuid.uuid4()}'
        async with Worker(
            env.client,
            task_queue=task_queue,
            workflows=[MainRecordedNameClashWorkflow],
            plugins=[AgentPlugin(main_recorded_name_clash_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
        ):
            handle = await env.client.start_workflow(
                MainRecordedNameClashWorkflow.run,
                args=['review this'],
                id=MAIN_RECORDED_NAME_CLASH_WORKFLOW_ID,
                task_queue=task_queue,
            )
            print(await handle.result())
            history = await handle.fetch_history()
    MAIN_RECORDED_NAME_CLASH_HISTORY.parent.mkdir(exist_ok=True)
    MAIN_RECORDED_NAME_CLASH_HISTORY.write_text(history.to_json() + '\n')


if __name__ == '__main__':  # pragma: no cover
    asyncio.run(_record())
