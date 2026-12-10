"""Tool Based Generative UI feature.

No special handling is required for this feature.
"""

from __future__ import annotations

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from pydantic_ai import Agent
from pydantic_ai.capabilities import Caching
from pydantic_ai.ui.ag_ui import AGUIAdapter

agent = Agent('openai:gpt-6.1-terra', capabilities=[Caching()])


async def run_agent(request: Request) -> Response:
    return await AGUIAdapter.dispatch_request(request, agent=agent)


app = Starlette(routes=[Route('/', run_agent, methods=['POST'])])
