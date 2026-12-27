"""Example of Pydantic AI with a read-only tool that plans an agent-to-agent settlement.

The agent gets one tool, `resolve_settlement`, backed by Timotheia's public
resolve endpoint. Given a plain-words need such as "pay 0xB 5 USDC, 0xC
confirms, I can object 24h", the endpoint returns the settlement block that
matches, the request body that would create the deal, and the fields still
missing. The endpoint needs no key and records nothing: this example never
signs, sends a transaction, or moves funds. Creating the deal stays with the
agent's own wallet, outside this example.

Run with:

    uv run -m pydantic_ai_examples.timotheia_resolve

The tool call itself needs no API key; running the agent needs a model key
(e.g. `OPENAI_API_KEY`), as in the other examples.
"""

from __future__ import annotations as _annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import logfire
from httpx import AsyncClient
from pydantic import BaseModel

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Caching

# 'if-token-present' means nothing will be sent (and the example will work) if you don't have logfire configured
logfire.configure(send_to_logfire='if-token-present')
logfire.instrument_pydantic_ai()

RESOLVE_URL = 'https://api.timotheia.com/api/v1/resolve'


@dataclass
class Deps:
    client: AsyncClient


class SettlementPlan(BaseModel):
    ready: bool
    block: str | None
    chain: str | None
    missing: list[str]
    request: dict[str, Any] | None


resolve_agent = Agent(
    'openai:gpt-5.2',
    instructions=(
        'Use the `resolve_settlement` tool to turn the settlement need into a plan. '
        'Report the matched block, the chain, and any fields still missing. '
        'Never claim a deal was created: this only plans one.'
    ),
    deps_type=Deps,
    retries=2,
    capabilities=[Caching()],
)


@resolve_agent.tool
async def resolve_settlement(ctx: RunContext[Deps], need: str, chain: str | None = None) -> SettlementPlan:
    """Resolve a plain-words settlement need into the Timotheia request that would express it.

    This is read-only: it records nothing and moves no funds.

    Args:
        ctx: The context.
        need: The settlement need in plain words, e.g. 'pay 0xB 5 USDC, 0xC confirms, I can object 24h'.
        chain: Optional chain to settle on, e.g. 'base'. Omit to let the resolver choose.
    """
    params = {'need': need}
    if chain:
        params['chain'] = chain
    r = await ctx.deps.client.get(RESOLVE_URL, params=params)
    r.raise_for_status()
    data = r.json()
    return SettlementPlan(
        ready=bool(data.get('ready')),
        block=data.get('blockId'),
        chain=data.get('chain'),
        missing=[p['field'] for p in data.get('placeholders', []) if p.get('required')],
        request=data.get('request'),
    )


async def main():
    async with AsyncClient() as client:
        result = await resolve_agent.run(
            'Plan this settlement on base: pay 0xB 5 USDC, 0xC confirms, I can object 24h',
            deps=Deps(client=client),
        )
        print(result.output)


if __name__ == '__main__':
    asyncio.run(main())
