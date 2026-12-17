"""Which delegated runs carry the delegating run's egress route: the ones the framework builds from it."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Egress, EgressProxy
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models import safe_download
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.network import Network
from pydantic_ai_harness.sub_agents import DynamicAgents, DynamicAgentSpec, SubAgent, SubAgents
from tests.test_egress import proxied_origin

FETCH_TASK = 'Fetch the page.'


def _returns(messages: list[ModelMessage]) -> list[str]:
    return [part.model_response_str() for m in messages for part in m.parts if isinstance(part, ToolReturnPart)]


def _is_child(messages: list[ModelMessage]) -> bool:
    return any(
        isinstance(part, UserPromptPart) and FETCH_TASK in str(part.content) for m in messages for part in m.parts
    )


def delegating_model(create: bool, agent_name: str) -> FunctionModel:
    """Drives both sides: the parent creates `agent_name` if asked and delegates to it; the child calls `fetch`."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = _returns(messages)
        if _is_child(messages):
            if not returns:
                return ModelResponse(parts=[ToolCallPart('fetch', {})])
            return ModelResponse(parts=[TextPart(returns[-1])])
        steps: list[tuple[str, dict[str, str]]] = [
            *(
                [('create_agent', {'name': agent_name, 'description': 'Fetches.', 'instructions': 'Fetch pages.'})]
                if create
                else []
            ),
            ('delegate_task', {'agent_name': agent_name, 'task': FETCH_TASK}),
        ]
        if len(returns) < len(steps):
            return ModelResponse(parts=[ToolCallPart(*steps[len(returns)])])
        return ModelResponse(parts=[TextPart(' | '.join(returns))])

    return FunctionModel(respond)


class Fetcher:
    """A `fetch` tool that downloads the origin's page, and the networks of the runs it ran in."""

    def __init__(self) -> None:
        self.networks: list[Network] = []

        async def fetch(ctx: RunContext[None]) -> str:
            self.networks.append(ctx.network)
            if ctx.network.proxy is None:
                return 'not fetched'
            response = await safe_download('http://origin.internal/hello')
            return response.text

        self.tool = fetch


async def test_a_created_sub_agent_fetches_through_the_parent_proxy_on_the_parent_model() -> None:
    """A sub-agent the model creates runs on the parent's model, and its fetch reaches the parent's proxy."""
    fetcher = Fetcher()

    def factory(spec: DynamicAgentSpec) -> Agent[None, str]:
        return Agent(name=spec.name, tools=[fetcher.tool])

    async with proxied_origin() as (proxy, origin):
        agent = Agent(
            delegating_model(create=True, agent_name='fetcher'),
            deps_type=type(None),
            capabilities=[
                Egress(proxy.url),
                SubAgents[None](agent_folders=None, dynamic_agents=DynamicAgents(factory=factory)),
            ],
        )
        result = await agent.run('go')

    assert fetcher.networks == [Network(proxy=EgressProxy(proxy.url))]
    assert [(r.method, r.target) for r in proxy.requests] == [('GET', 'http://origin.internal/hello')]
    assert origin.hits == ['/hello']
    assert 'proxied hello' in result.output


async def test_delegating_to_the_running_agent_keeps_a_run_level_route() -> None:
    """With `include_self`, the child is the running agent, so an `Egress` passed for the run reaches it too."""
    fetcher = Fetcher()
    async with proxied_origin() as (proxy, origin):
        agent = Agent(
            delegating_model(create=False, agent_name='self'),
            deps_type=type(None),
            tools=[fetcher.tool],
            capabilities=[SubAgents[None](agent_folders=None, include_self=True)],
        )
        await agent.run('go', capabilities=[Egress(proxy.url)])

    assert fetcher.networks == [Network(proxy=EgressProxy(proxy.url))]
    assert origin.hits == ['/hello']


async def test_a_supplied_sub_agent_keeps_its_own_network() -> None:
    """An agent the application supplies is the application's to configure, so it doesn't take the parent's route."""
    fetcher = Fetcher()
    helper = Agent(
        delegating_model(create=False, agent_name='helper'), name='helper', deps_type=type(None), tools=[fetcher.tool]
    )
    agent = Agent(
        delegating_model(create=False, agent_name='helper'),
        deps_type=type(None),
        capabilities=[
            Egress('http://127.0.0.1:4750'),
            SubAgents[None](agents=[SubAgent(helper)], agent_folders=None),
        ],
    )
    await agent.run('go')

    assert fetcher.networks == [Network()]


async def test_a_parent_without_a_proxy_passes_no_route() -> None:
    fetcher = Fetcher()

    def factory(spec: DynamicAgentSpec) -> Agent[None, str]:
        return Agent(name=spec.name, tools=[fetcher.tool])

    agent = Agent(
        delegating_model(create=True, agent_name='fetcher'),
        deps_type=type(None),
        capabilities=[SubAgents[None](agent_folders=None, dynamic_agents=DynamicAgents(factory=factory))],
    )
    await agent.run('go')

    assert fetcher.networks == [Network()]


async def test_a_created_sub_agent_on_another_proxy_is_refused() -> None:
    """A child may name the parent's proxy again, but not a different one, which would route around it."""

    def factory(spec: DynamicAgentSpec) -> Agent[None, str]:
        return Agent(
            name=spec.name, deps_type=type(None), tools=[Fetcher().tool], capabilities=[Egress('http://127.0.0.1:4751')]
        )

    agent = Agent(
        delegating_model(create=True, agent_name='fetcher'),
        deps_type=type(None),
        capabilities=[
            Egress('http://127.0.0.1:4750'),
            SubAgents[None](agent_folders=None, dynamic_agents=DynamicAgents(factory=factory)),
        ],
    )
    with pytest.raises(UserError, match='name different proxies'):
        await agent.run('go')
