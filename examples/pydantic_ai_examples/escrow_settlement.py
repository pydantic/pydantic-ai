"""Example of a Pydantic AI agent that plans escrowed settlement between agents.

When one agent pays another agent it does not trust, sending money directly is
send-and-hope. This agent uses tools against the Timotheia settlement API
(https://timotheia.com) to check a counterparty's reputation, list the
settlement blocks available on a chain, and fetch a ready-to-run recipe, then
returns a structured settlement plan. The tools are read-only: no funds move
and nothing is signed.

Run with:

    uv run -m pydantic_ai_examples.escrow_settlement
"""

from __future__ import annotations as _annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Literal

import logfire
from httpx import AsyncClient
from pydantic import BaseModel

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Caching

# 'if-token-present' means nothing will be sent (and the example will work) if you don't have logfire configured
logfire.configure(send_to_logfire='if-token-present')
logfire.instrument_pydantic_ai()

TIMOTHEIA_API = 'https://api.timotheia.com/api/v1'


@dataclass
class Deps:
    client: AsyncClient


class SettlementPlan(BaseModel):
    block: str
    """Settlement block to use, e.g. 'arbiter_escrow' or 'milestones'."""
    chain: Literal['base', 'robinhood', 'arc', 'elysium', 'solana']
    counterparty_trust: str
    """What the reputation check showed about the counterparty."""
    next_steps: list[str]
    """Concrete steps to open, fund, attest and release the deal."""


settlement_agent = Agent(
    'openai:gpt-5.2',
    instructions=(
        'You plan escrowed settlement for agent-to-agent payments. '
        'Always check the counterparty reputation first, then list the '
        'settlement blocks for the chain, then fetch the matching recipe. '
        'Never recommend sending funds directly to an unknown agent.'
    ),
    deps_type=Deps,
    output_type=SettlementPlan,
    retries=2,
    capabilities=[Caching()],
)


@settlement_agent.tool
async def check_counterparty(ctx: RunContext[Deps], wallet: str) -> dict[str, Any]:
    """Get an agent wallet's reputation and trust record.

    Args:
        ctx: The context.
        wallet: The counterparty wallet address.
    """
    r = await ctx.deps.client.get(f'{TIMOTHEIA_API}/agents/{wallet}')
    r.raise_for_status()
    return r.json()


@settlement_agent.tool
async def list_settlement_blocks(
    ctx: RunContext[Deps], chain: Literal['base', 'robinhood', 'arc', 'elysium', 'solana'] = 'base'
) -> list[str]:
    """List settlement block names available on a chain.

    Args:
        ctx: The context.
        chain: The chain to settle on.
    """
    r = await ctx.deps.client.get(f'{TIMOTHEIA_API}/templates', params={'chain': chain})
    r.raise_for_status()
    return [t['name'] for t in r.json()['templates']]


@settlement_agent.tool
async def get_recipe(ctx: RunContext[Deps], recipe_id: str) -> dict[str, Any]:
    """Get a ready-to-run settlement recipe by id, e.g. 'pay-unknown-agent'.

    Args:
        ctx: The context.
        recipe_id: The recipe id.
    """
    r = await ctx.deps.client.get(f'{TIMOTHEIA_API}/recipes', params={'id': recipe_id})
    r.raise_for_status()
    return r.json()


async def main() -> None:
    async with AsyncClient(timeout=30) as client:
        result = await settlement_agent.run(
            'I need to pay 25 USDC on Base to agent wallet '
            '0x000000000000000000000000000000000000dEaD for a data report. '
            'Plan an escrowed settlement.',
            deps=Deps(client=client),
        )
    print(result.output.model_dump_json(indent=2))


if __name__ == '__main__':
    asyncio.run(main())
