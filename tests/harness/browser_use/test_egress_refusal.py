"""BrowserUse refuses a run under `Egress`: its browser does not go through the egress proxy, so it would connect directly."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, Egress
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.browser_use import BrowserUse


def loads_the_capability(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
        return ModelResponse(parts=[TextPart('loaded')])
    return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'browser_use'})])


MESSAGE = '`BrowserUse` cannot run under `Egress`'


async def test_browser_use_refuses_a_run_under_egress() -> None:
    capabilities: list[AbstractCapability[None]] = [Egress('http://127.0.0.1:4750'), BrowserUse()]
    agent = Agent(TestModel(), deps_type=type(None), capabilities=capabilities)
    with pytest.raises(UserError, match=MESSAGE):
        await agent.run('hi')


async def test_a_deferred_browser_use_refuses_once_loaded_under_egress() -> None:
    """`before_run` does not run for a deferred capability, so the toolset itself refuses when its tools are listed."""
    capabilities: list[AbstractCapability[None]] = [
        Egress('http://127.0.0.1:4750'),
        BrowserUse(defer_loading=True, id='browser_use'),
    ]
    agent = Agent(FunctionModel(loads_the_capability), deps_type=type(None), capabilities=capabilities)
    with pytest.raises(UserError, match=MESSAGE):
        await agent.run('hi')


async def test_a_browser_use_toolset_passed_as_toolsets_refuses_under_egress() -> None:
    """A toolset handed to the agent directly has no capability, so no `before_run`, and the toolset refuses."""
    toolset = BrowserUse().get_toolset()
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[Egress('http://127.0.0.1:4750')], toolsets=[toolset])
    with pytest.raises(UserError, match=MESSAGE):
        await agent.run('hi')
