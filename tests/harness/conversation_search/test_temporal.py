"""`ConversationSearch` under `TemporalDurability` beside capabilities that make the run re-collect toolsets."""

from __future__ import annotations

from datetime import timedelta
from uuid import uuid4

import pytest

try:
    from temporalio import workflow
    from temporalio.client import Client
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Worker
    from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

    from pydantic_ai.durable_exec.temporal import PydanticAIPlugin, PydanticAIWorkflow, TemporalDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('temporalio not installed', allow_module_level=True)

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, Capability
from pydantic_ai.conversation import Conversation
from pydantic_ai.conversation_store import InMemoryConversationStore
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
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness import ConversationSearch, ToolBudgets
from pydantic_ai_harness.conversation_search import ConversationStoreHistorySource, SnapshotHistorySource
from pydantic_ai_harness.step_persistence import InMemoryStepStore
from tests.harness._temporal import ignore_source_reads_left_open, skip_temporal_sandbox_on_314
from tests.temporal_utils import temporal_dev_server_cache_dir

pytestmark = [
    pytest.mark.temporal,
    pytest.mark.xdist_group(name='harness-temporal-conversation-search'),
    skip_temporal_sandbox_on_314,
    ignore_source_reads_left_open,
]


def _agent(name: str, companion: AbstractCapability[None]) -> Agent[None, str]:
    return Agent(
        TestModel(call_tools=['search_conversation_history'], custom_output_text='ok'),
        name=name,
        deps_type=type(None),
        capabilities=[
            companion,
            ConversationSearch(SnapshotHistorySource(InMemoryStepStore()), scope='conversation'),
            TemporalDurability(),
        ],
    )


def _echo_search_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    last = messages[-1]
    if isinstance(last, ModelRequest) and isinstance(last.parts[-1], ToolReturnPart):
        return ModelResponse(parts=[TextPart(last.parts[-1].model_response_str())])
    return ModelResponse(parts=[ToolCallPart('search_conversation_history', {'query': 'zebra'})])


_scoped_store = InMemoryConversationStore()
scoped_store_agent = Agent(
    FunctionModel(_echo_search_model),
    name='scoped_store_search',
    deps_type=str,
    capabilities=[
        ConversationSearch(
            ConversationStoreHistorySource[str](_scoped_store, conversation_scope=lambda ctx: ctx.deps),
            scope='all',
        ),
        TemporalDurability(),
    ],
)


budgeted_agent = _agent('budgeted_search', ToolBudgets(per_tool={'search_conversation_history': 3}))
deferred_agent = _agent('deferred_search', Capability(id='billing', description='Billing tools.', defer_loading=True))


@workflow.defn
class BudgetedSearchWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [budgeted_agent]

    @workflow.run
    async def run(self) -> str:
        return (await budgeted_agent.run('hi')).output


@workflow.defn
class DeferredSearchWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [deferred_agent]

    @workflow.run
    async def run(self) -> str:
        return (await deferred_agent.run('hi')).output


@workflow.defn
class ScopedStoreSearchWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [scoped_store_agent]

    @workflow.run
    async def run(self, tenant: str) -> str:
        return (await scoped_store_agent.run('find zebra', deps=tenant)).output


async def test_search_runs_beside_capabilities_that_recollect_toolsets() -> None:
    workflows = [BudgetedSearchWorkflow, DeferredSearchWorkflow]
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        async with Worker(client, task_queue='search', workflows=workflows, workflow_runner=runner):
            outputs = [
                await client.execute_workflow(
                    workflow_type.__name__,
                    result_type=str,
                    id=uuid4().hex,
                    task_queue='search',
                    execution_timeout=timedelta(seconds=60),
                )
                for workflow_type in workflows
            ]
    assert outputs == ['ok', 'ok']


async def test_callable_conversation_scope_isolates_tenants_under_temporal() -> None:
    await _scoped_store.save(
        Conversation(
            conversation_id='ada-chat',
            messages=[ModelRequest(parts=[UserPromptPart('zebra for ada')]), ModelResponse(parts=[TextPart('ok')])],
        ),
        scope='ada',
    )
    await _scoped_store.save(
        Conversation(
            conversation_id='bob-chat',
            messages=[ModelRequest(parts=[UserPromptPart('zebra for bob')]), ModelResponse(parts=[TextPart('ok')])],
        ),
        scope='bob',
    )
    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__, 'annotated_types', 'coverage')
    )
    async with await WorkflowEnvironment.start_local(download_dest_dir=temporal_dev_server_cache_dir()) as env:  # pyright: ignore[reportUnknownMemberType]
        client = await Client.connect(env.client.service_client.config.target_host, plugins=[PydanticAIPlugin()])
        async with Worker(
            client, task_queue='search-scoped', workflows=[ScopedStoreSearchWorkflow], workflow_runner=runner
        ):
            ada_out = await client.execute_workflow(
                ScopedStoreSearchWorkflow.__name__,
                'ada',
                result_type=str,
                id=uuid4().hex,
                task_queue='search-scoped',
                execution_timeout=timedelta(seconds=60),
            )
            bob_out = await client.execute_workflow(
                ScopedStoreSearchWorkflow.__name__,
                'bob',
                result_type=str,
                id=uuid4().hex,
                task_queue='search-scoped',
                execution_timeout=timedelta(seconds=60),
            )
    assert 'ada-chat' in ada_out and 'bob-chat' not in ada_out
    assert 'bob-chat' in bob_out and 'ada-chat' not in bob_out
