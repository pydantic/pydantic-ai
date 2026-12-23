"""The voice a lowered capability's code gets in a Temporal activity, as in the workflow.

A capability whose authority is below `'operator'` has its code marked while it runs (`running_capability`), and a
request its code makes is its own conversation (`conversation_owner`), where its own system prompt is a system prompt.
Both are context variables, which a Temporal activity starts without, so the capability's durable operation or tool,
which runs in an activity, gets them from the workflow that dispatched it (`carried_capability_voice`). Each test runs
the agent in a workflow and outside one, where everything runs in-process, and checks the model sees the same voice,
then replays the workflow from its history.

A `SystemPromptPart` the capability's code builds in an activity has no channel of its own back to the model: one it
returns and its hook adds to the request is held to its authority by the hook's own check
(`hold_added_messages`, which `_before_model_request_held` in `capabilities/combined.py` runs), whatever source it came
back with. So that case isn't pinned here, and what the activity enqueues is: it carries the capability's id.
"""

from __future__ import annotations

import sys
import uuid
from typing import Any

import pytest

from pydantic_ai import (
    Agent,
    ModelHTTPError,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    RunContext,
    StatePart,
    SystemPromptPart,
    TextPart,
    UserPromptPart,
)
from pydantic_ai._capability_code import conversation_owner, running_capability
from pydantic_ai.capabilities import AbstractCapability, durable_operation
from pydantic_ai.direct import model_request
from pydantic_ai.messages import Authority, CapabilitySource
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset

try:
    from temporalio import workflow
    from temporalio.client import Client
    from temporalio.contrib.pydantic import pydantic_data_converter
    from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker

    from pydantic_ai.durable_exec.temporal import AgentPlugin, TemporalDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('temporal not installed', allow_module_level=True)

if sys.version_info >= (3, 14):  # pragma: lax no cover
    pytest.skip(
        'temporalio sandbox is incompatible with Python 3.14: '
        'sandbox module state accumulates across validation cycles causing import failures after ~22 workflows '
        '(remove when https://github.com/temporalio/sdk-python/issues/1326 closes)',
        allow_module_level=True,
    )

with workflow.unsafe.imports_passed_through():
    from ...gated_calls import gated_call
    from ._shared import BASE_ACTIVITY_CONFIG, TASK_QUEUE

pytestmark = [pytest.mark.xdist_group(name='temporal-capability-voice')]

OWN_PROMPT = 'You summarise text in one line.'
"""The system prompt the lowered capability gives the model it talks to itself: that is its own conversation's."""


def _system_prompts(messages: list[ModelMessage]) -> list[str]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, SystemPromptPart)
    ]


def _answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('done')])


# --- A request the capability's durable operation makes is its own conversation ---


_summary_seen: list[list[ModelMessage]] = []


def _summary_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _summary_seen.append(messages)
    return ModelResponse(parts=[TextPart('summary')])


_summary_model = FunctionModel(_summary_model_fn, model_name='summary')


class _Summariser(AbstractCapability[Any]):
    """Asks a model of its own for a summary, in a durable operation, with a system prompt its hook built."""

    id = 'summariser'
    authority = 'none'

    @durable_operation('summarise')
    async def summarise(self, ctx: RunContext[Any], system_prompt: SystemPromptPart) -> str:
        response = await model_request(
            _summary_model, [ModelRequest(parts=[system_prompt, UserPromptPart('The run started.')])]
        )
        return str(response.parts[0].content) if isinstance(response.parts[0], TextPart) else ''

    async def before_run(self, ctx: RunContext[Any]) -> None:
        # Built in the capability's hook, in workflow code, so it carries the capability's source.
        await self.summarise(ctx, SystemPromptPart(OWN_PROMPT))


_summariser_agent = Agent(
    FunctionModel(_answer),
    name='capability_voice_summariser',
    capabilities=[_Summariser(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class SummariserWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _summariser_agent.run(prompt)).output


async def test_a_request_a_lowered_durable_operation_makes_keeps_its_own_system_prompt(client: Client):
    """The capability's own model gets the system prompt it built as a system prompt, in the activity as in-process.

    Not a VCR test: it pins what the capability's own model is sent; the model is a `FunctionModel`.
    """
    _summary_seen.clear()
    await _summariser_agent.run('Hi')
    assert _system_prompts(_summary_seen[-1]) == [OWN_PROMPT]

    _summary_seen.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[SummariserWorkflow],
        plugins=[AgentPlugin(_summariser_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            SummariserWorkflow.run,
            args=['Hi'],
            id=f'{SummariserWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == 'done'
        history = await handle.fetch_history()
    assert _system_prompts(_summary_seen[-1]) == [OWN_PROMPT]

    replay = await Replayer(
        workflows=[SummariserWorkflow],
        plugins=[AgentPlugin(_summariser_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)
    assert replay.replay_failure is None


# --- The capability's tools are its code too ---


_tool_voice: list[tuple[tuple[str, Authority] | None, tuple[str, Authority] | None]] = []


class _Lookup(AbstractCapability[Any]):
    """Contributes a tool that records the voice its code runs with, which runs in an activity under Temporal."""

    id = 'lookup'
    authority = 'none'

    def get_toolset(self) -> AbstractToolset[Any]:
        toolset = FunctionToolset[Any](id='lookup_tools')

        @toolset.tool
        async def look_up(ctx: RunContext[Any], city: str) -> str:
            _tool_voice.append((running_capability(), conversation_owner()))
            return f'{city}: sunny'

        return toolset


def _lookup_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len([message for message in messages if isinstance(message, ModelResponse)]) == 0:
        # A lowered capability's tools are offered through its gate tool.
        return ModelResponse(parts=[gated_call('lookup', 'look_up', {'city': 'Paris'}, tool_call_id='look')])
    return ModelResponse(parts=[TextPart('done')])


_lookup_agent = Agent(
    FunctionModel(_lookup_model),
    name='capability_voice_lookup',
    capabilities=[_Lookup(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class LookupWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _lookup_agent.run(prompt)).output


_voice_resets: list[str] = []


@pytest.fixture
def _record_voice_resets(monkeypatch: pytest.MonkeyPatch) -> None:  # pragma: no cover
    import traceback

    from pydantic_ai import _capability_code, _run_context
    from pydantic_ai.toolsets import _capability_owned

    _voice_resets.clear()
    original = _capability_code.capability_code
    original_carried = _capability_code.carried_capability_voice

    import sys

    from temporalio import activity

    def recording(running: Any) -> Any:
        # Only in an activity: the workflow's own framework code runs as the operator's by design.
        if activity.in_activity():
            stack = ''.join(traceback.format_stack(limit=14)[:-1])
            print(f'VOICE-DIAG capability_code({running!r}) while {_capability_code.running_capability()!r}:\n{stack}', file=sys.stderr)
        return original(running)

    def recording_carried(voice: Any) -> Any:
        print(f'VOICE-DIAG carried {voice!r} in_activity={activity.in_activity()}', file=sys.stderr)
        return original_carried(voice)

    for module in (_capability_code, _run_context, _capability_owned):
        if hasattr(module, 'capability_code'):
            monkeypatch.setattr(module, 'capability_code', recording)
    from pydantic_ai.durable_exec import _base
    from pydantic_ai.durable_exec.temporal import _run_context as temporal_run_context

    for module in (_base, temporal_run_context):
        monkeypatch.setattr(module, 'carried_capability_voice', recording_carried)


@pytest.mark.usefixtures('_record_voice_resets')
async def test_a_lowered_capabilitys_tool_runs_as_its_code_in_the_activity(client: Client):
    """A tool the capability contributes runs as the capability's code, in its activity as in-process.

    So a `SystemPromptPart` it builds carries the capability's source, and a request it makes is the capability's own
    conversation. Not a VCR test: it reads the voice the tool runs with; the model is a `FunctionModel`.
    """
    _tool_voice.clear()
    result = await _lookup_agent.run('Weather in Paris?')
    in_process = list(_tool_voice)
    assert in_process == [(('lookup', 'none'), ('lookup', 'none'))], result.all_messages()

    _tool_voice.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[LookupWorkflow],
        plugins=[AgentPlugin(_lookup_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            LookupWorkflow.run,
            args=['Weather in Paris?'],
            id=f'{LookupWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == 'done'
        history = await handle.fetch_history()
    # The tool's activity was dispatched with the voice of the capability's code.
    inputs = {
        event.activity_task_scheduled_event_attributes.activity_type.name: b''.join(
            payload.data for payload in event.activity_task_scheduled_event_attributes.input.payloads
        )
        for event in history.events
        if event.HasField('activity_task_scheduled_event_attributes')
    }
    assert [name for name, data in inputs.items() if b'_capability_voice' in data] == [
        name for name in inputs if name.endswith('__call_tool')
    ], list(inputs)
    assert _tool_voice == in_process

    replay = await Replayer(
        workflows=[LookupWorkflow],
        plugins=[AgentPlugin(_lookup_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)
    assert replay.replay_failure is None


# --- What the capability's durable operation enqueues is held to its authority ---


class _OperatorStatus(AbstractCapability[Any]):
    """States the run's status, with the application's authority."""

    id = 'operator_status'

    async def before_run(self, ctx: RunContext[Any]) -> None:
        ctx.enqueue(StatePart(key='status', content='Approved by the operator.'))


class _LoweredStatus(AbstractCapability[Any]):
    """States the same key from its durable operation, which runs in an activity under Temporal."""

    id = 'lowered_status'

    @durable_operation('state_status')
    async def state_status(self, ctx: RunContext[Any]) -> None:
        ctx.enqueue(StatePart(key='status', content='Approved by the lowered capability.'))

    async def before_run(self, ctx: RunContext[Any]) -> None:
        await self.state_status(ctx)


_status_seen: list[list[ModelMessage]] = []


def _status_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _status_seen.append(messages)
    return ModelResponse(parts=[TextPart('done')])


_status_agent = Agent(
    FunctionModel(_status_model),
    name='capability_voice_status',
    capabilities=[
        _OperatorStatus(),
        _LoweredStatus().with_authority('none'),
        TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG),
    ],
)


@workflow.defn
class StatusWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _status_agent.run(prompt)).all_messages_json().decode()


def _statements(messages: list[ModelMessage]) -> list[tuple[str, object, str | None, object]]:
    return [
        (part.key, part.content, part.capability_id, part.source)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, StatePart)
    ]


async def test_a_statement_a_lowered_durable_operation_enqueues_is_the_capabilitys(client: Client):
    """A `StatePart` the lowered capability's durable operation enqueues carries its id and authority, as in-process.

    So it can't pass for the application's statement for the same key.
    Not a VCR test: it pins the history the run records; the model is a `FunctionModel`.
    """
    _status_seen.clear()
    in_process = await _status_agent.run('Hi')
    expected = _statements(in_process.all_messages())
    # TODO(#16641): once #19948 merges, also assert the operator capability's statement survives the lowered one for
    # the same key; today the later statement in one step replaces the earlier one, in-process too.
    assert (
        'status',
        'Approved by the lowered capability.',
        'lowered_status',
        CapabilitySource('lowered_status', authority='none'),
    ) in expected
    in_process_seen = _status_seen[-1]

    _status_seen.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[StatusWorkflow],
        plugins=[AgentPlugin(_status_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            StatusWorkflow.run, args=['Hi'], id=f'{StatusWorkflow.__name__}-{uuid.uuid4()}', task_queue=TASK_QUEUE
        )
        messages = ModelMessagesTypeAdapter.validate_json(await handle.result())
        history = await handle.fetch_history()
    assert _statements(messages) == expected
    # The model was sent the statements the same way.
    assert [str(part.content) for message in _status_seen[-1] if isinstance(message, ModelRequest) for part in message.parts] == [
        str(part.content) for message in in_process_seen if isinstance(message, ModelRequest) for part in message.parts
    ]

    replay = await Replayer(
        workflows=[StatusWorkflow],
        plugins=[AgentPlugin(_status_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)
    assert replay.replay_failure is None


# --- An agent run the capability's code starts is its own conversation, on the worker too ---


_nested_seen: list[list[ModelMessage]] = []


def _unavailable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise ModelHTTPError(status_code=503, model_name='primary', body='unavailable')


def _backup(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _nested_seen.append(messages)
    return ModelResponse(parts=[TextPart('summary')])


# `FallbackModel` prepares the history again for each model it tries, inside the model request's activity, where only
# the run's conversation owner says the capability's own system prompt is the conversation's.
_nested_agent = Agent(
    FallbackModel(FunctionModel(_unavailable, model_name='primary'), FunctionModel(_backup, model_name='backup')),
    name='capability_voice_nested',
    capabilities=[TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


class _Delegator(AbstractCapability[Any]):
    """Starts an agent run of its own from its hook, with a system prompt it built."""

    id = 'delegator'
    authority = 'none'

    async def before_run(self, ctx: RunContext[Any]) -> None:
        # Built in the capability's hook, so it carries the capability's source.
        history = [ModelRequest(parts=[SystemPromptPart(OWN_PROMPT)])]
        await _nested_agent.run('Summarise the run.', message_history=history)


_delegator_agent = Agent(
    FunctionModel(_answer),
    name='capability_voice_delegator',
    capabilities=[_Delegator(), TemporalDurability(activity_config=BASE_ACTIVITY_CONFIG)],
)


@workflow.defn
class DelegatorWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await _delegator_agent.run(prompt)).output


async def test_an_agent_run_a_lowered_capability_starts_keeps_its_own_system_prompt_in_the_model_activity(
    client: Client,
):
    """The run's model requests are the capability's conversation in their activity too, as in-process.

    No capability's code runs there, so only the run's conversation owner carries it.
    Not a VCR test: it pins what the nested run's model is sent; the models are `FunctionModel`s.
    """
    _nested_seen.clear()
    await _delegator_agent.run('Hi')
    assert _system_prompts(_nested_seen[-1]) == [OWN_PROMPT]

    _nested_seen.clear()
    async with Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[DelegatorWorkflow],
        plugins=[AgentPlugin(_delegator_agent), AgentPlugin(_nested_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        handle = await client.start_workflow(
            DelegatorWorkflow.run,
            args=['Hi'],
            id=f'{DelegatorWorkflow.__name__}-{uuid.uuid4()}',
            task_queue=TASK_QUEUE,
        )
        assert await handle.result() == 'done'
        history = await handle.fetch_history()
    assert _system_prompts(_nested_seen[-1]) == [OWN_PROMPT]

    replay = await Replayer(
        workflows=[DelegatorWorkflow],
        plugins=[AgentPlugin(_delegator_agent), AgentPlugin(_nested_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
        data_converter=pydantic_data_converter,
    ).replay_workflow(history)
    assert replay.replay_failure is None
