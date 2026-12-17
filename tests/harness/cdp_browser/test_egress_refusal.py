"""CDPBrowser refuses a run under `Egress`: its browser does not go through the egress proxy, so it would connect directly."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, Egress
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.cdp_browser import CDPBrowser

MESSAGE = '`CDPBrowser` cannot run under `Egress`'


async def test_cdp_browser_refuses_a_run_under_egress() -> None:
    capabilities: list[AbstractCapability[None]] = [Egress('http://127.0.0.1:4750'), CDPBrowser()]
    agent = Agent(TestModel(), deps_type=type(None), capabilities=capabilities)
    with pytest.raises(UserError, match=MESSAGE):
        await agent.run('hi')


async def test_a_deferred_cdp_browser_refuses_under_egress() -> None:
    """`before_run` does not run for a deferred capability, so its toolset refuses when the load sets it up.

    A failure setting up a loaded capability's tools is a failed load the model reads, so the browser stays unloaded
    and no Chrome starts.
    """

    def load_then_reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'cdp_browser'})])

    capabilities: list[AbstractCapability[None]] = [Egress('http://127.0.0.1:4750'), CDPBrowser(defer_loading=True)]
    agent = Agent(FunctionModel(load_then_reply), deps_type=type(None), capabilities=capabilities)
    result = await agent.run('hi')

    [load] = [part for message in result.all_messages() for part in message.parts if isinstance(part, ToolReturnPart)]
    assert "Couldn't load capability 'cdp_browser': setting up its tools failed (UserError)." in (
        load.model_response_str()
    )


async def test_a_cdp_browser_toolset_passed_as_toolsets_refuses_under_egress() -> None:
    """A toolset handed to the agent directly has no capability, so no `before_run`, and the toolset refuses."""
    toolset = CDPBrowser().get_toolset()
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[Egress('http://127.0.0.1:4750')], toolsets=[toolset])
    with pytest.raises(UserError, match=MESSAGE):
        await agent.run('hi')
