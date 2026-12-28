"""`ConversationSearch` under `DBOSDurability`: per-run tenant scoping across shared agents."""

from __future__ import annotations

import asyncio
from collections.abc import Generator
from pathlib import Path

import pytest

from pydantic_ai import Agent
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
from pydantic_ai_harness import ConversationSearch
from pydantic_ai_harness.conversation_search import ConversationStoreHistorySource
from pydantic_ai_harness.conversation_store import SqliteConversationStore
from tests.conftest import try_import

with try_import() as imports_successful:
    from dbos import DBOS, DBOSConfig

    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from tests.dbos_utils import launch_dbos

pytestmark = [
    pytest.mark.xdist_group(name='harness-dbos'),
    pytest.mark.skipif(not imports_successful(), reason='dbos not installed'),
]


def _echo_search_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    last = messages[-1]
    if isinstance(last, ModelRequest) and isinstance(last.parts[-1], ToolReturnPart):
        return ModelResponse(parts=[TextPart(last.parts[-1].model_response_str())])
    return ModelResponse(parts=[ToolCallPart('search_conversation_history', {'query': 'zebra'})])


@pytest.fixture
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    config: DBOSConfig = {
        'name': 'durable_conversation_search',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
    }
    instance = launch_dbos(config)
    try:
        yield instance
    finally:
        DBOS.destroy()


async def _seed(store: InMemoryConversationStore | SqliteConversationStore, prefix: str) -> None:
    await store.save(
        Conversation(
            conversation_id=f'ada-{prefix}',
            messages=[ModelRequest(parts=[UserPromptPart('zebra for ada')]), ModelResponse(parts=[TextPart('ok')])],
        ),
        scope='ada',
    )
    await store.save(
        Conversation(
            conversation_id=f'bob-{prefix}',
            messages=[ModelRequest(parts=[UserPromptPart('zebra for bob')]), ModelResponse(parts=[TextPart('ok')])],
        ),
        scope='bob',
    )


def test_per_run_tenant_isolation_under_dbos(dbos: DBOS, tmp_path: Path) -> None:
    memory_store = InMemoryConversationStore()
    indexed_store = SqliteConversationStore(database=tmp_path / 'indexed.db', search_index=True)
    asyncio.run(_seed(memory_store, 'chat'))
    asyncio.run(_seed(indexed_store, 'indexed'))

    source_agent = Agent(
        FunctionModel(_echo_search_model),
        name='conversation_search_source_dbos',
        deps_type=str,
        capabilities=[
            ConversationSearch(
                ConversationStoreHistorySource[str](memory_store, conversation_scope=lambda ctx: ctx.deps),
                scope='all',
            ),
            DBOSDurability(),
        ],
    )
    indexed_agent = Agent(
        FunctionModel(_echo_search_model),
        name='conversation_search_indexed_dbos',
        deps_type=str,
        capabilities=[
            ConversationSearch(
                ConversationStoreHistorySource[str](indexed_store, conversation_scope=lambda ctx: ctx.deps),
                scope='all',
            ),
            DBOSDurability(),
        ],
    )

    @DBOS.workflow(name='conversation_search_source_dbos_wf')
    def run_source(tenant: str) -> str:
        return source_agent.run_sync('find zebra', deps=tenant).output

    @DBOS.workflow(name='conversation_search_indexed_dbos_wf')
    def run_indexed(tenant: str) -> str:
        return indexed_agent.run_sync('find zebra', deps=tenant).output

    ada_source = run_source('ada')
    bob_source = run_source('bob')
    assert 'ada-chat' in ada_source and 'bob-chat' not in ada_source
    assert 'bob-chat' in bob_source and 'ada-chat' not in bob_source

    ada_indexed = run_indexed('ada')
    bob_indexed = run_indexed('bob')
    assert 'ada-indexed' in ada_indexed and 'bob-indexed' not in ada_indexed
    assert 'bob-indexed' in bob_indexed and 'ada-indexed' not in bob_indexed
