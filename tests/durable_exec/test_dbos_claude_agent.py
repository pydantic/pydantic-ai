"""How long a `ClaudeAgentModel`'s Claude Code process lives under `DBOSDurability` (sqlite).

Not VCR tests: the behavior under test is which model steps of a workflow share one Claude Code process, which the
scripted Claude Code in `claude_code_fake` shows by the sessions it starts.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator

import pytest

from pydantic_ai import Agent

from ..conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai.models.claude_agent import ClaudeAgentModel
    from pydantic_ai.providers.claude_agent import ClaudeAgentProvider

    from ..models.claude_code_fake import FakeClaudeCode, FakeResponse, text, tool_use

with try_import() as dbos_available:
    from dbos import DBOS, DBOSConfig

    from pydantic_ai.durable_exec.dbos import DBOSDurability
    from tests.dbos_utils import launch_dbos

pytestmark = [
    pytest.mark.xdist_group(name='dbos'),
    pytest.mark.skipif(not imports_successful(), reason='claude-agent-sdk not installed'),
    pytest.mark.skipif(not dbos_available(), reason='DBOS is not installed'),
]


@pytest.fixture(scope='module')
async def dbos(tmp_path_factory: pytest.TempPathFactory) -> AsyncGenerator[DBOS]:
    # An async module-scoped fixture keeps one event loop for the module: DBOS binds its async
    # machinery to the loop it is launched under, and a per-test loop would leave it on a closed one.
    dbos_sqlite_file = tmp_path_factory.mktemp('dbos') / 'dbostest.sqlite'
    dbos_config: DBOSConfig = {
        'name': 'pydantic_dbos_claude_agent',
        'system_database_url': f'sqlite:///{dbos_sqlite_file}',
        'enable_otlp': False,
    }
    dbos = launch_dbos(dbos_config)
    try:
        yield dbos
    finally:
        DBOS.destroy()


async def test_an_entered_agent_keeps_one_claude_code_process_for_a_workflow_runs_model_steps(
    allow_model_requests: None, dbos: DBOS
) -> None:
    """A durable run holds no model across its model steps; entering the agent around the run does.

    Without it, each step's request starts a Claude Code process, which is sent the whole history again.
    """
    fake = FakeClaudeCode(
        [
            FakeResponse([tool_use('toolu_1', 'look_up', {})], stop_reason='tool_use'),
            FakeResponse([text('Found it.')]),
            FakeResponse([tool_use('toolu_2', 'look_up', {})], stop_reason='tool_use'),
            FakeResponse([text('Found it again.')]),
        ]
    )
    provider = ClaudeAgentProvider()
    provider._sessions.transport_factory = fake  # pyright: ignore[reportPrivateUsage]
    model = ClaudeAgentModel('claude-sonnet-5-5', provider=provider, settings={'max_retries': 0})
    agent = Agent(model, name='dbos_claude_agent', capabilities=[DBOSDurability[object]()])

    @agent.tool_plain
    def look_up() -> str:
        return 'The answer.'

    @DBOS.workflow()
    async def entered() -> str:
        async with agent:
            return (await agent.run('Look it up.')).output

    @DBOS.workflow()
    async def not_entered() -> str:
        return (await agent.run('Look it up.')).output

    assert await entered() == 'Found it.'
    assert len(fake.sessions) == 1
    assert provider._sessions.sessions == {}  # pyright: ignore[reportPrivateUsage]

    assert await not_entered() == 'Found it again.'
    assert len(fake.sessions) == 3
