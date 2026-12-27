"""A `Skills` name clash under `TemporalDurability`, whose Temporal history was recorded with an earlier release's code.

Two libraries define `reviewer`: the first at `'user'` authority, the second at `'operator'`, with
`duplicate_names='keep_first'`. That code kept the first one without asking either skill's authority, where the current
code asks both and lets the `'operator'` one win, in workflows started after the change: more workspace activities
before the first model request. `test_a_name_clash_recorded_before_operator_skills_won_replays` replays
`MAIN_RECORDED_NAME_CLASH_HISTORY` with the current code, so a run in flight across the upgrade that the change would
break shows up as a non-determinism error. Regenerate the history only from a checkout of the code it should stand
for, with `python -m tests.harness.skills.temporal_main_recorded_name_clash`, and say in the commit which commit it was
recorded at.

The history is saved with `urlsafe_bytes`, which spells its bytes fields in URL-safe Base64: protobuf decodes them
with `base64.urlsafe_b64decode`, which warns about the `+` and `/` of the standard alphabet `to_json` writes from
Python 3.15. The same bytes decode either way. The checked-in history was recorded with `to_json` alone and then
rewritten with `urlsafe_bytes`.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import timedelta
from pathlib import Path

from google.protobuf.descriptor import Descriptor, FieldDescriptor
from temporalio import workflow
from temporalio.api.history.v1 import History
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
        LocalWorkspace[None](
            NAME_CLASH_WORK, authority={'.': 'operator', str(NAME_CLASH_WORK / 'user_skills'): 'user'}
        ),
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
    from temporalio.client import Client
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import UnsandboxedWorkflowRunner, Worker

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin
    from tests.harness.record_durable_histories import IDENTITY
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
        # In place of the default `<pid>@<host>` identity, as the other recorded histories have.
        client = await Client.connect(
            env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()], identity=IDENTITY
        )
        async with Worker(
            client,
            task_queue=task_queue,
            workflows=[MainRecordedNameClashWorkflow],
            plugins=[AgentPlugin(main_recorded_name_clash_agent)],
            workflow_runner=UnsandboxedWorkflowRunner(),
            identity=IDENTITY,
        ):
            handle = await client.start_workflow(
                MainRecordedNameClashWorkflow.run,
                args=['review this'],
                id=MAIN_RECORDED_NAME_CLASH_WORKFLOW_ID,
                task_queue=task_queue,
            )
            print(await handle.result())
            history = await handle.fetch_history()
    MAIN_RECORDED_NAME_CLASH_HISTORY.parent.mkdir(exist_ok=True)
    MAIN_RECORDED_NAME_CLASH_HISTORY.write_text(urlsafe_bytes(history.to_json()) + '\n')


_Json = dict[str, '_Json'] | list['_Json'] | str | int | float | bool | None


def urlsafe_bytes(history_json: str) -> str:  # pragma: no cover
    """`history_json`, a `WorkflowHistory.to_json()`, with its bytes fields in URL-safe Base64."""
    history: _Json = json.loads(history_json)
    return json.dumps(_urlsafe_message(History.DESCRIPTOR, history), indent=2)


def _urlsafe_message(descriptor: Descriptor, message: _Json) -> _Json:  # pragma: no cover
    if not isinstance(message, dict):
        return message  # A well-known type with a JSON form of its own, like a timestamp.
    fields = {field.json_name: field for field in descriptor.fields}
    return {key: _urlsafe_field(fields[key], value) if key in fields else value for key, value in message.items()}


def _urlsafe_field(field: FieldDescriptor, value: _Json) -> _Json:  # pragma: no cover
    if field.message_type is not None and field.message_type.GetOptions().map_entry:
        assert isinstance(value, dict)
        entry_value = field.message_type.fields_by_name['value']
        return {key: _urlsafe_value(entry_value, item) for key, item in value.items()}
    if isinstance(value, list):
        return [_urlsafe_value(field, item) for item in value]
    return _urlsafe_value(field, value)


def _urlsafe_value(field: FieldDescriptor, value: _Json) -> _Json:  # pragma: no cover
    if field.type == FieldDescriptor.TYPE_BYTES:
        assert isinstance(value, str)
        return value.replace('+', '-').replace('/', '_')
    if field.type == FieldDescriptor.TYPE_MESSAGE:
        return _urlsafe_message(field.message_type, value)
    return value


if __name__ == '__main__':  # pragma: no cover
    asyncio.run(_record())
