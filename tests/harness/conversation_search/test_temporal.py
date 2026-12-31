"""`ConversationSearch` under `TemporalDurability`: toolset recollection and per-run tenant scoping."""

from __future__ import annotations

import re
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


def _echo_search_only_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    last = messages[-1]
    if isinstance(last, ModelRequest) and isinstance(last.parts[-1], ToolReturnPart):
        return ModelResponse(parts=[TextPart(last.parts[-1].model_response_str())])
    return ModelResponse(parts=[ToolCallPart('search_conversation_history', {'query': 'zebra'})])


def _echo_search_and_read_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    last = messages[-1]
    if isinstance(last, ModelRequest) and isinstance(last.parts[-1], ToolReturnPart):
        ret = last.parts[-1]
        content = ret.model_response_str()
        if ret.tool_name == 'search_conversation_history':
            ref_match = re.search(r'ref: ([A-Za-z0-9_-]+)', content)
            assert ref_match is not None
            return ModelResponse(parts=[ToolCallPart('read_conversation_history', {'ref': ref_match.group(1)})])
        if ret.tool_name == 'read_conversation_history':
            return ModelResponse(parts=[ToolCallPart('browse_conversation_history', {})])
        search_req = messages[-5]
        read_req = messages[-3]
        assert isinstance(search_req, ModelRequest) and isinstance(search_req.parts[-1], ToolReturnPart)
        assert isinstance(read_req, ModelRequest) and isinstance(read_req.parts[-1], ToolReturnPart)
        return ModelResponse(
            parts=[
                TextPart(
                    f'{search_req.parts[-1].model_response_str()}\n===\n'
                    f'{read_req.parts[-1].model_response_str()}\n===\n{content}'
                )
            ]
        )
    return ModelResponse(parts=[ToolCallPart('search_conversation_history', {'query': 'zebra'})])


_scoped_store = InMemoryConversationStore()
scoped_store_agent = Agent(
    FunctionModel(_echo_search_only_model),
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
scoped_read_agent = Agent(
    FunctionModel(_echo_search_and_read_model),
    name='scoped_store_read',
    deps_type=str,
    capabilities=[
        ConversationSearch(
            ConversationStoreHistorySource[str](_scoped_store, conversation_scope=lambda ctx: ctx.deps),
            scope='all',
            allow_read=True,
            allow_browse=True,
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


@workflow.defn
class ScopedStoreReadWorkflow(PydanticAIWorkflow):
    __pydantic_ai_agents__ = [scoped_read_agent]

    @workflow.run
    async def run(self, tenant: str) -> str:
        return (await scoped_read_agent.run('find zebra', deps=tenant)).output


async def test_search_under_temporal() -> None:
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
    workflows = [BudgetedSearchWorkflow, DeferredSearchWorkflow, ScopedStoreSearchWorkflow, ScopedStoreReadWorkflow]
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
                for workflow_type in (BudgetedSearchWorkflow, DeferredSearchWorkflow)
            ]
            ada_default = await client.execute_workflow(
                ScopedStoreSearchWorkflow.__name__,
                'ada',
                result_type=str,
                id=uuid4().hex,
                task_queue='search',
                execution_timeout=timedelta(seconds=60),
            )
            ada_out = await client.execute_workflow(
                ScopedStoreReadWorkflow.__name__,
                'ada',
                result_type=str,
                id=uuid4().hex,
                task_queue='search',
                execution_timeout=timedelta(seconds=60),
            )
            bob_out = await client.execute_workflow(
                ScopedStoreReadWorkflow.__name__,
                'bob',
                result_type=str,
                id=uuid4().hex,
                task_queue='search',
                execution_timeout=timedelta(seconds=60),
            )
    assert outputs == ['ok', 'ok']
    assert ada_default.startswith('Searched at: ')
    assert 'ada-chat' in ada_default and 'bob-chat' not in ada_default and 'ref: ' not in ada_default
    ada_search, ada_read, ada_browse = ada_out.split('\n===\n', 2)
    bob_search, bob_read, bob_browse = bob_out.split('\n===\n', 2)
    assert ada_search.startswith('Searched at: ')
    assert bob_search.startswith('Searched at: ')
    assert ada_browse.startswith('Browsed at: ')
    assert bob_browse.startswith('Browsed at: ')
    assert 'ada-chat' in ada_search and 'bob-chat' not in ada_search
    assert 'bob-chat' in bob_search and 'ada-chat' not in bob_search
    assert 'zebra for ada' in ada_read and 'bob-chat' not in ada_read
    assert 'zebra for bob' in bob_read and 'ada-chat' not in bob_read
    assert 'zebra for ada' in ada_browse and 'bob-chat' not in ada_browse
    assert 'zebra for bob' in bob_browse and 'ada-chat' not in bob_browse
