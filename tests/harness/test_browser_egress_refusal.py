"""A browser capability refuses a run under `Egress`: it does not go through the egress proxy, so it would connect directly."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, Egress
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.cdp_browser import CDPBrowser
from pydantic_ai_harness.playwright import PlaywrightBrowser


async def refused_run(browser: AbstractCapability[None]) -> None:
    capabilities: list[AbstractCapability[None]] = [Egress('http://127.0.0.1:4750'), browser]
    agent = Agent(TestModel(), deps_type=type(None), capabilities=capabilities)
    await agent.run('hi')


async def test_playwright_browser_refuses_a_run_under_egress() -> None:
    with pytest.raises(UserError, match='`PlaywrightBrowser` cannot run under `Egress`'):
        await refused_run(PlaywrightBrowser())


async def test_cdp_browser_refuses_a_run_under_egress() -> None:
    with pytest.raises(UserError, match='`CDPBrowser` cannot run under `Egress`'):
        await refused_run(CDPBrowser())
