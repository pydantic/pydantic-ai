"""`BrowserUse` refuses a run under `Egress`: its browser does not go through the egress proxy."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, Egress
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.browser_use import BrowserUse


async def test_browser_use_refuses_a_run_under_egress() -> None:
    capabilities: list[AbstractCapability[None]] = [Egress('http://127.0.0.1:4750'), BrowserUse()]
    agent = Agent(TestModel(), deps_type=type(None), capabilities=capabilities)
    with pytest.raises(UserError, match='`BrowserUse` cannot run under `Egress`'):
        await agent.run('hi')
