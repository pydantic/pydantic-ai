"""Workspace-independent researcher configuration."""

from pathlib import Path

import pytest

# `Researcher` builds `WebFetch(local=True)`, which needs the `web-fetch` extra.
pytest.importorskip('markdownify')

from pydantic_ai import Agent
from pydantic_ai.capabilities import Egress
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.researcher import Researcher
from pydantic_ai_harness.tool_output_limits import LocalFileOverflowStore
from tests._egress_proxy import proxied_origin


async def test_researcher_with_local_store_needs_no_workspace(tmp_path: Path) -> None:
    agent = Agent(
        TestModel(call_tools=[], custom_output_text='done'),
        capabilities=[Researcher(store=LocalFileOverflowStore(tmp_path))],
    )
    result = await agent.run('research')
    assert result.output == 'done'


def test_researcher_loads_from_agent_spec() -> None:
    Agent.from_spec({'model': 'test', 'capabilities': ['Researcher']}, custom_capability_types=[Researcher])


async def test_researcher_default_delegate_fetches_through_parent_egress(tmp_path: Path) -> None:
    """`Researcher`'s default `researcher` delegate inherits the parent run's `Egress` proxy."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(m, ModelRequest) and any(isinstance(p, ToolReturnPart) for p in m.parts) for m in messages):
            last = messages[-1]
            assert isinstance(last, ModelRequest) and isinstance(last.parts[0], ToolReturnPart)
            return ModelResponse(parts=[TextPart(last.parts[0].model_response_str())])
        tool_names = {tool.name for tool in info.function_tools}
        if 'delegate_task' in tool_names:
            return ModelResponse(
                parts=[ToolCallPart('delegate_task', {'agent_name': 'researcher', 'task': 'fetch page'})]
            )
        return ModelResponse(parts=[ToolCallPart('web_fetch', {'url': 'http://origin.internal/hello'})])

    async with proxied_origin() as (proxy, origin):
        agent = Agent(
            FunctionModel(respond),
            capabilities=[Egress(proxy.url), Researcher(store=LocalFileOverflowStore(tmp_path))],
        )
        result = await agent.run('research')

    assert [(r.method, r.target) for r in proxy.requests] == [('GET', 'http://origin.internal/hello')]
    assert origin.hits == ['/hello']
    assert 'proxied hello' in result.output
