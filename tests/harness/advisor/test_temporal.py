"""`Advisor` with `max_uses` under `TemporalDurability`: the limit is counted in workflow code, once per run.

These tests start a local Temporal dev server via `WorkflowEnvironment.start_local()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import pytest

from pydantic_ai import Agent, RunContext, ToolDefinition
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs
from pydantic_ai.exceptions import SkipToolExecution
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.advisor import Advisor

pytest.importorskip('temporalio')

from temporalio import workflow
from temporalio.client import Client
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from pydantic_ai.durable_exec.temporal import PydanticAIPlugin, PydanticAIWorkflow, TemporalDurability
from tests.harness._temporal import ignore_source_reads_left_open, skip_temporal_sandbox_on_314
from tests.temporal_utils import temporal_dev_server_cache_dir

pytestmark = [
    pytest.mark.temporal,
    pytest.mark.xdist_group(name='harness-temporal'),
    skip_temporal_sandbox_on_314,
    ignore_source_reads_left_open,
]

# The sandbox imports this module again for workflow code, so this list is the one the worker's activities fill.
consultations: list[str] = []


def _advisor(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    consultations.append('consulted')
    return ModelResponse(parts=[TextPart('advice')])


def _executor(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Consult the advisor four times in one response, the first of which is skipped, then answer with the results in
    call order."""
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if returns:
        return ModelResponse(parts=[TextPart(' | '.join(part.model_response_str() for part in returns))])
    return ModelResponse(
        parts=[ToolCallPart('advisor', {'prompt': 'Skipped'}, tool_call_id='skipped')]
        + [ToolCallPart('advisor', {'prompt': f'Question {i}'}, tool_call_id=f'question-{i}') for i in (1, 2, 3)]
    )


@dataclass
class SkipFlagged(AbstractCapability[None]):
    """Skip the call with ID `skipped` in workflow code, before its activity, so it consults no one."""

    async def before_tool_execute(
        self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
    ) -> ValidatedToolArgs:
        if call.tool_call_id == 'skipped':
            raise SkipToolExecution('skipped')
        return args


executor = Agent(
    FunctionModel(_executor),
    name='advisor_max_uses',
    deps_type=type(None),
    capabilities=[
        Advisor[None](FunctionModel(_advisor), native=False, max_uses=1),
        SkipFlagged(),
        TemporalDurability[None](),
    ],
)


@workflow.defn
class ExecutorWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [executor]

    @workflow.run
    async def run(self) -> str:
        """The run's output, and how many tool calls its usage counts."""
        result = await executor.run('Go.')
        return f'{result.output} ({result.usage.tool_calls} tool calls)'


async def test_max_uses_is_counted_in_workflow_code() -> None:
    """Only one of the three consultations runs in each run, in an activity; the others are refused in workflow code.

    The call another capability skips gives its use back, on the original run and on every replay alike.

    The `advisor` tool registered when the agent was built serves every run, and each workflow task replays the run
    from history, which rebuilds the count.
    """
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules('annotated_types', 'coverage')
    )
    outputs: list[str] = []
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        async with Worker(
            client,
            task_queue='advisor-max-uses',
            workflows=[ExecutorWorkflow],
            workflow_runner=runner,
            max_cached_workflows=0,
        ):
            for attempt in (1, 2):
                outputs.append(
                    await client.execute_workflow(
                        ExecutorWorkflow.run,
                        id=f'advisor-max-uses-{attempt}',
                        task_queue='advisor-max-uses',
                        execution_timeout=timedelta(seconds=60),
                    )
                )
        history = await client.get_workflow_handle('advisor-max-uses-2').fetch_history()

    limit = 'Advisor consultation limit reached for this model request. Continue without further advice.'
    # The usage counts the skipped call and the calls refused over the limit, as when the tool refused them.
    assert outputs == [f'skipped | advice | {limit} | {limit} (4 tool calls)'] * 2
    assert consultations == ['consulted'] * 2

    replay = await Replayer(
        workflows=[ExecutorWorkflow], plugins=[PydanticAIPlugin()], workflow_runner=runner
    ).replay_workflow(history)
    assert replay.replay_failure is None


def _advisor_with_usage(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('advice')], usage=RequestUsage(input_tokens=70, output_tokens=30))


def _executor_with_usage(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    if returns:
        return ModelResponse(parts=[TextPart('done')], usage=RequestUsage(input_tokens=10, output_tokens=5))
    return ModelResponse(
        parts=[ToolCallPart('advisor', {'prompt': 'Question'}, tool_call_id='question-1')],
        usage=RequestUsage(input_tokens=10, output_tokens=5),
    )


usage_executor = Agent(
    FunctionModel(_executor_with_usage),
    name='advisor_usage_temporal',
    deps_type=type(None),
    capabilities=[
        Advisor[None](FunctionModel(_advisor_with_usage), native=False),
        TemporalDurability[None](),
    ],
)


@workflow.defn
class UsageWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [usage_executor]

    @workflow.run
    async def run(self) -> dict[str, int]:
        """The run's token totals, as plain ints for the workflow's return value."""
        usage = (await usage_executor.run('Go.')).usage
        return {'input_tokens': usage.input_tokens, 'output_tokens': usage.output_tokens, 'requests': usage.requests}


async def test_a_local_consultations_usage_reaches_the_runs_usage() -> None:
    """A local consultation's advisor tokens count toward the outer run's usage under Temporal.

    The consultation runs in an activity on its own copy of the run's `RunUsage`; its recorded usage is carried
    back in the operation result and merged into the workflow-side run, so the totals are the executor's two
    requests (10/5 each) plus the advisor's (70/30).
    """
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules('annotated_types', 'coverage')
    )
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        async with Worker(
            client,
            task_queue='advisor-usage',
            workflows=[UsageWorkflow],
            workflow_runner=runner,
            max_cached_workflows=0,
        ):
            totals = await client.execute_workflow(
                UsageWorkflow.run,
                id='advisor-usage-1',
                task_queue='advisor-usage',
                execution_timeout=timedelta(seconds=60),
            )
    assert totals == {'input_tokens': 90, 'output_tokens': 40, 'requests': 3}
