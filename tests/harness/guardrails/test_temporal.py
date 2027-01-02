"""Guardrails under `TemporalDurability`: a guard's verdict, or what it raises, crosses the activity boundary.

These tests start Temporal's time-skipping test server via `WorkflowEnvironment.start_time_skipping()`.
The worker uses `UnsandboxedWorkflowRunner`, so this module doesn't need `skip_temporal_sandbox_on_314`.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import timedelta
from typing import TypeVar

import pytest

from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.exceptions import ApprovalRequired, UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.guardrails import (
    GuardrailResult,
    InputBlocked,
    InputGuardrail,
    OutputBlocked,
    OutputGuardrail,
    ToolBlocked,
    ToolCallInfo,
    ToolGuardrail,
    ToolResultInfo,
)

from ...conftest import try_import

TASK_QUEUE = 'pydantic-ai-harness-guardrails-queue'
WorkflowT = TypeVar('WorkflowT')


def _verdict(call: ToolCallInfo, stage: str) -> GuardrailResult:
    """The outcome the tool's `key` asks of this stage, as in `'result:block'`; every other stage allows."""
    target, _, outcome = str(call.args['key']).partition(':')
    if target != stage:
        return GuardrailResult.allow()
    match outcome:
        case 'block':
            return GuardrailResult.block('blocked by the guard')
        case 'retry':
            return GuardrailResult.retry('try another key')
        case 'approve':
            return GuardrailResult.approve()
        case 'replace':
            return GuardrailResult.replace({'key': 'replaced'} if stage == 'args' else 'replaced')
        case 'raise':
            raise ToolBlocked(call.name, 'not today')
        case 'replace-inf':
            return GuardrailResult.replace(float('inf'))
        case 'replace-nan':
            return GuardrailResult.replace(float('nan'))
        case 'ask':
            raise ApprovalRequired(metadata={'reason': 'refund'})
        case _:
            return GuardrailResult.allow()


def _args_guard(call: ToolCallInfo) -> GuardrailResult:
    return _verdict(call, 'args')


def _result_guard(result: ToolResultInfo) -> GuardrailResult:
    return _verdict(result, 'result')


def _call_lookup(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call `lookup` with the prompt as its key, then answer with what came back."""
    request = messages[-1]
    assert isinstance(request, ModelRequest)
    for part in request.parts:
        if isinstance(part, ToolReturnPart):
            # A non-finite result reads as empty here, which is not a valid answer.
            return ModelResponse(parts=[TextPart(part.model_response_str() or 'no content')])
    prompt = messages[0].parts[-1]
    assert isinstance(prompt, UserPromptPart)
    return ModelResponse(parts=[ToolCallPart('lookup', {'key': str(prompt.content)})])


def _answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Answer with the prompt, so the output guard sees it."""
    prompt = messages[0].parts[-1]
    assert isinstance(prompt, UserPromptPart)
    return ModelResponse(parts=[TextPart(str(prompt.content))])


def lookup(key: str) -> str:
    return f'value of {key}'


def _replace_result(result: ToolResultInfo) -> GuardrailResult:
    return GuardrailResult.replace('replaced')


def _input_guard(prompt: str) -> bool:
    if prompt == 'input:raise':
        raise InputBlocked('raised by the guard')
    return prompt != 'input:block'


def _output_guard(output: object) -> bool:
    if output == 'output:raise':
        raise OutputBlocked('raised by the guard')
    return output != 'output:block'


with try_import() as imports_successful:
    from temporalio import workflow
    from temporalio.client import WorkflowHandle
    from temporalio.common import RetryPolicy
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import UnsandboxedWorkflowRunner, Worker
    from temporalio.workflow import ActivityConfig

    from pydantic_ai.durable_exec.temporal import AgentPlugin, PydanticAIPlugin, TemporalDurability
    from tests.temporal_utils import temporal_dev_server_cache_dir

    _activity_config = ActivityConfig(
        start_to_close_timeout=timedelta(seconds=60), retry_policy=RetryPolicy(maximum_attempts=1)
    )

    tool_agent: Agent[None, str | DeferredToolRequests] = Agent(
        FunctionModel(_call_lookup),
        name='temporal_tool_guardrail',
        deps_type=type(None),
        output_type=[str, DeferredToolRequests],
        capabilities=[
            ToolGuardrail(guard=_args_guard, result_guard=_result_guard, id='tool'),
            TemporalDurability[None](activity_config=_activity_config),
        ],
    )

    tool_agent.tool_plain(lookup)

    replace_agent = Agent(
        FunctionModel(_call_lookup),
        name='temporal_replace_guardrail',
        deps_type=type(None),
        capabilities=[
            ToolGuardrail(result_guard=_replace_result, id='tool'),
            TemporalDurability[None](activity_config=_activity_config),
        ],
    )
    replace_agent.tool_plain(lookup)

    run_agent = Agent(
        FunctionModel(_answer),
        name='temporal_run_guardrails',
        deps_type=type(None),
        capabilities=[
            InputGuardrail(guard=_input_guard, id='input'),
            OutputGuardrail(guard=_output_guard, id='output'),
            TemporalDurability[None](activity_config=_activity_config),
        ],
    )

    @workflow.defn
    class ToolGuardrailWorkflow:
        @workflow.run
        async def run(self, key: str) -> str:
            try:
                result = await tool_agent.run(key)
            except ToolBlocked as blocked:
                return f'{blocked.tool_name} raised: {blocked.reason}'
            except UserError:
                return 'verdict refused'
            # A non-finite replacement has no text for the model to repeat, so report the value the workflow holds.
            for message in result.all_messages():
                for part in message.parts:
                    if isinstance(part, ToolReturnPart) and isinstance(part.content, float):
                        return f'lookup returned {part.content}'
            output = result.output
            if isinstance(output, str):
                return output
            metadata = ''.join(f' ({value["reason"]})' for value in output.metadata.values())
            return f'approval needed: {output.approvals[0].tool_name}{metadata}'

    @workflow.defn
    class ReplaceGuardrailWorkflow:
        @workflow.run
        async def run(self, key: str) -> str:
            return (await replace_agent.run(key)).output

    @workflow.defn
    class RunGuardrailsWorkflow:
        @workflow.run
        async def run(self, prompt: str) -> str:
            try:
                return (await run_agent.run(prompt)).output
            except (InputBlocked, OutputBlocked) as blocked:
                return f'{type(blocked).__name__}: {blocked}'


pytestmark = [
    pytest.mark.temporal,
    pytest.mark.xdist_group(name='harness-temporal-guardrails'),
    pytest.mark.skipif(not imports_successful(), reason='temporalio not installed'),
]


@pytest.fixture(scope='module')
async def temporal_env() -> AsyncIterator[WorkflowEnvironment]:
    async with await WorkflowEnvironment.start_time_skipping(
        plugins=[PydanticAIPlugin()], download_dest_dir=temporal_dev_server_cache_dir()
    ) as env:
        yield env


@pytest.fixture(scope='module')
async def worker(temporal_env: WorkflowEnvironment) -> AsyncIterator[None]:
    async with Worker(
        temporal_env.client,
        task_queue=TASK_QUEUE,
        workflows=[ToolGuardrailWorkflow, ReplaceGuardrailWorkflow, RunGuardrailsWorkflow],
        plugins=[AgentPlugin(tool_agent), AgentPlugin(replace_agent), AgentPlugin(run_agent)],
        workflow_runner=UnsandboxedWorkflowRunner(),
    ):
        yield


@pytest.mark.usefixtures('worker')
@pytest.mark.parametrize(
    ('key', 'expected'),
    [
        ('args:allow', 'value of args:allow'),
        ('args:block', 'blocked by the guard'),
        ('args:retry', '{"error":"try another key"}'),
        ('args:approve', 'approval needed: lookup'),
        ('args:replace', 'value of replaced'),
        ('args:raise', 'lookup raised: not today'),
        ('args:ask', 'approval needed: lookup (refund)'),
        ('result:allow', 'value of result:allow'),
        ('result:block', 'blocked by the guard'),
        ('result:retry', '{"error":"try another key"}'),
        ('result:replace', 'replaced'),
        ('result:replace-inf', 'lookup returned inf'),
        ('result:replace-nan', 'lookup returned nan'),
        ('result:approve', 'verdict refused'),
        ('result:raise', 'lookup raised: not today'),
    ],
)
async def test_tool_guardrail_outcome(temporal_env: WorkflowEnvironment, key: str, expected: str) -> None:
    output = await temporal_env.client.execute_workflow(
        ToolGuardrailWorkflow.run, key, id=f'tool-guardrail-{uuid.uuid4()}', task_queue=TASK_QUEUE
    )
    assert output == expected


@pytest.mark.usefixtures('worker')
@pytest.mark.parametrize(
    ('prompt', 'expected'),
    [
        ('hello', 'hello'),
        ('input:raise', 'InputBlocked: raised by the guard'),
        ('output:raise', 'OutputBlocked: raised by the guard'),
        ('output:block', 'OutputBlocked: Output blocked by output guardrail.'),
        ('input:block', 'Request blocked by input guardrail.'),
    ],
)
async def test_input_and_output_guardrail_outcome(
    temporal_env: WorkflowEnvironment, prompt: str, expected: str
) -> None:
    output = await temporal_env.client.execute_workflow(
        RunGuardrailsWorkflow.run, prompt, id=f'run-guardrails-{uuid.uuid4()}', task_queue=TASK_QUEUE
    )
    assert output == expected


async def _verdict_payload(handle: WorkflowHandle[WorkflowT, str], activity: str) -> bytes:
    """The bytes Temporal recorded as the result of the guard activity whose name ends in `activity`."""
    events = (await handle.fetch_history()).events
    names = {
        event.event_id: event.activity_task_scheduled_event_attributes.activity_type.name
        for event in events
        if event.HasField('activity_task_scheduled_event_attributes')
    }
    [payload] = [
        payload
        for event in events
        if event.HasField('activity_task_completed_event_attributes')
        and names[event.activity_task_completed_event_attributes.scheduled_event_id].endswith(activity)
        for payload in event.activity_task_completed_event_attributes.result.payloads
    ]
    return payload.data


@pytest.mark.usefixtures('worker')
async def test_a_replace_verdict_keeps_its_payload_encoding(temporal_env: WorkflowEnvironment) -> None:
    """A history written by an earlier release holds these bytes, so a run has to keep reading and writing them."""
    handle = await temporal_env.client.start_workflow(
        ReplaceGuardrailWorkflow.run, 'a', id=f'replace-guardrail-{uuid.uuid4()}', task_queue=TASK_QUEUE
    )
    assert await handle.result() == 'replaced'
    assert (await _verdict_payload(handle, '__tool__result_guard')).startswith(
        b'{"value":{"verdict":{"action":"replace","message":null,"replacement":"replaced"},'
        b'"position":0,"replacement_type":null,"raised":null},'
    )


def _verdict_json(fields: str) -> str:
    return f'{{"verdict":{{{fields}}},"position":0,"replacement_type":null,"raised":null}}'


def _raised_json(fields: str) -> str:
    return f'{{"verdict":null,"position":0,"replacement_type":null,"raised":{{{fields}}}}}'


@pytest.mark.usefixtures('worker')
@pytest.mark.parametrize(
    ('key', 'expected'),
    [
        ('args:allow', _verdict_json('"action":"allow","message":null')),
        ('args:block', _verdict_json('"action":"block","message":"blocked by the guard"')),
        ('args:retry', _verdict_json('"action":"retry","message":"try another key"')),
        ('args:approve', _verdict_json('"action":"approve","message":null')),
        ('args:replace', _verdict_json('"action":"replace","message":null,"replacement":{"key":"replaced"}')),
        ('result:replace-inf', _verdict_json('"action":"replace","message":null,"replacement":Infinity')),
        ('result:replace-nan', _verdict_json('"action":"replace","message":null,"replacement":NaN')),
        ('args:raise', _raised_json('"kind":"ToolBlocked","args":["lookup","not today"],"metadata":null')),
        ('args:ask', _raised_json('"kind":"ApprovalRequired","args":[],"metadata":{"reason":"refund"}')),
    ],
)
async def test_the_payload_temporal_writes_for_a_guard(
    temporal_env: WorkflowEnvironment, key: str, expected: str
) -> None:
    handle = await temporal_env.client.start_workflow(
        ToolGuardrailWorkflow.run, key, id=f'tool-guardrail-{uuid.uuid4()}', task_queue=TASK_QUEUE
    )
    await handle.result()
    activity = '__tool__result_guard' if key.startswith('result:') else '__tool__guard'
    assert (await _verdict_payload(handle, activity)).startswith(f'{{"value":{expected},'.encode())
