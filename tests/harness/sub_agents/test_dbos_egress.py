"""`SubAgents` with `DynamicAgents` under `DBOSDurability` and `Egress`: which delegations carry the parent's route."""

from __future__ import annotations

import uuid
from collections.abc import Generator
from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, Egress, EgressProxy, SetToolMetadata
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.sub_agents import DynamicAgents, SubAgents
from tests._egress_proxy import current_run_proxy
from tests.conftest import try_import
from tests.harness.sub_agents._dynamic import POET_INSTRUCTIONS, POET_RESULT, creator
from tests.harness.sub_agents._sent import sent_texts

with try_import() as imports_successful:
    from dbos import DBOS, DBOSConfig, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSDurability

pytestmark = [
    pytest.mark.xdist_group(name='harness-dbos'),
    pytest.mark.skipif(not imports_successful(), reason='dbos not installed'),
]

PROXY = EgressProxy('http://127.0.0.1:4750')


@pytest.fixture
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    config: DBOSConfig = {
        'name': 'subagents_egress',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
    }
    instance = DBOS(config=config)
    DBOS.launch()
    try:
        yield instance
    finally:
        DBOS.destroy()


@pytest.mark.parametrize('child_workflow', [False, True], ids=['delegate_step', 'child_workflow'])
async def test_a_created_sub_agent_takes_the_route_in_its_step_and_is_refused_as_a_child_workflow(
    dbos: DBOS, child_workflow: bool
) -> None:
    """A created sub-agent runs in the `delegate` step on the parent's route; a child workflow refuses it first.

    Nothing connects to the proxy: the created agent's model records the route its own run holds.

    In the `delegate` step the parent's live run context passes its proxy on to the created agent. With
    `child_workflow` metadata on the delegate tool, the child workflow rebuilds the parent's route from the parent
    agent's own `Egress`, then refuses `dynamic_agents` before any created agent runs, so it is a `UserError`, not a
    missing route and not a direct connection.
    """
    proxies: list[EgressProxy | None] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if sent_texts(messages[:1])[-1].startswith(POET_INSTRUCTIONS):
            proxies.append(current_run_proxy())
        return creator(messages, info)

    shape = 'child_workflow' if child_workflow else 'delegate_step'
    child_workflow_metadata: list[AbstractCapability[None]] = (
        [SetToolMetadata(tools=['delegate_task'], dbos={'child_workflow': {}})] if child_workflow else []
    )
    agent = Agent(
        FunctionModel(respond),
        name=f'dbos_egress_{shape}',
        deps_type=type(None),
        capabilities=[
            Egress(PROXY),
            SubAgents[None](dynamic_agents=DynamicAgents()),
            *child_workflow_metadata,
            DBOSDurability[None](),
        ],
    )

    @DBOS.workflow(name=f'subagents_egress_{shape}')
    async def workflow() -> str:
        return (await agent.run('Write a poem')).output

    with SetWorkflowID(str(uuid.uuid4())):
        if child_workflow:
            with pytest.raises(UserError, match='running as a child workflow does not support'):
                await workflow()
        else:
            assert await workflow() == POET_RESULT
    assert proxies == ([] if child_workflow else [PROXY])
