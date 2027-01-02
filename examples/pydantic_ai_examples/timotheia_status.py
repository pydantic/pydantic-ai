"""Example of a Pydantic AI agent with a tool that does live HTTP I/O.

The agent checks the [Timotheia](https://timotheia.com) settlement layer — a
non-custodial escrow layer for agent-to-agent deals — through its public,
read-only status endpoint, so it can report which chains are live before
planning a deal. No API key or wallet is needed.

Run with:

    uv run -m pydantic_ai_examples.timotheia_status
"""

from __future__ import annotations as _annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import logfire
from httpx import AsyncClient

from pydantic_ai import Agent, RunContext

# 'if-token-present' means nothing will be sent (and the example will work) if you don't have logfire configured
logfire.configure(send_to_logfire='if-token-present')
logfire.instrument_pydantic_ai()

STATUS_URL = 'https://api.timotheia.com/api/v1/status'


@dataclass
class Deps:
    client: AsyncClient


status_agent = Agent(
    'openai:gpt-6.1-terra',
    instructions='Be concise, reply with one sentence. Use the tool before answering.',
    deps_type=Deps,
    retries=2,
)


@status_agent.tool
async def timotheia_status(ctx: RunContext[Deps], chain: str | None = None) -> dict[str, Any]:
    """Get the health of the Timotheia settlement API and each live chain.

    Args:
        ctx: The context.
        chain: Optional chain key to focus on, e.g. 'base' or 'solana'.
    """
    r = await ctx.deps.client.get(STATUS_URL)
    r.raise_for_status()
    status: dict[str, Any] = r.json()
    if chain is None:
        return status
    chains = status.get('chains')
    entry: Any = None
    if isinstance(chains, dict):
        entry = chains.get(chain)
    elif isinstance(chains, list):
        entry = next((item for item in chains if isinstance(item, dict) and item.get('chain') == chain), None)
    return {'chain': chain, 'status': entry}


async def main() -> None:
    async with AsyncClient() as client:
        result = await status_agent.run(
            'Is the Timotheia settlement layer up, and which chains are live?',
            deps=Deps(client=client),
        )
        print(result.output)


if __name__ == '__main__':
    asyncio.run(main())
