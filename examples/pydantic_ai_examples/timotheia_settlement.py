"""Example of Pydantic AI with tools for agent-to-agent settlement via Timotheia.

[Timotheia](https://timotheia.com) is a settlement layer for agent-to-agent deals:
funds are held in escrow and released when the agreed conditions are met, or refunded
after expiry. This example gives an agent three read-only tools over the public
Timotheia API — no API key, wallet, or funds are required:

- `list_settlement_blocks` lists the settlement building blocks ("blocks") and the
  chains each one runs on.
- `dry_run_escrow` asks the API to build an arbiter-escrow agreement in dry-run mode
  and returns the plan (steps and fee) without signing or sending anything.
- `get_agreement` fetches the status of an existing agreement.

Run with:

    uv run -m pydantic_ai_examples.timotheia_settlement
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

TIMOTHEIA_API = 'https://api.timotheia.com'


@dataclass
class Deps:
    client: AsyncClient


settlement_agent = Agent(
    'openai:gpt-6.1-terra',
    instructions=(
        'You help agents settle deals with each other. Use the tools to check what '
        'settlement blocks exist and to preview an escrow agreement before anyone '
        'commits funds. Be concise.'
    ),
    deps_type=Deps,
    retries=2,
    capabilities=[Caching()],
)


class SettlementBlock(BaseModel):
    id: str
    name: str
    summary: str
    status: str


@settlement_agent.tool
async def list_settlement_blocks(ctx: RunContext[Deps]) -> list[SettlementBlock]:
    """List the settlement blocks Timotheia offers, e.g. delivery-vs-payment or escrow.

    Args:
        ctx: The context.
    """
    r = await ctx.deps.client.get(f'{TIMOTHEIA_API}/api/v1/blocks')
    r.raise_for_status()
    return [SettlementBlock.model_validate(block) for block in r.json()['blocks']]


class EscrowPlan(BaseModel):
    chain: str
    fee_usd: float
    steps: list[str]
    expires_at: int


@settlement_agent.tool
async def dry_run_escrow(
    ctx: RunContext[Deps], payer: str, payee: str, arbiter: str, amount_usd: float, chain: str = 'base'
) -> EscrowPlan:
    """Preview an arbiter-escrow agreement without signing or moving any funds.

    The API builds the agreement in dry-run mode and returns the transaction steps
    the payer would sign, plus the fee. Nothing is sent on-chain.

    Args:
        ctx: The context.
        payer: Wallet address that would fund the escrow.
        payee: Wallet address that would be paid on release.
        arbiter: Wallet address that can release or refund the escrow.
        amount_usd: Amount to escrow, in USD stablecoin.
        chain: Chain key, e.g. 'base', 'solana', 'arc', 'elysium' or 'robinhood'.
    """
    r = await ctx.deps.client.post(
        f'{TIMOTHEIA_API}/api/v1/templates',
        json={
            'template': 'arbiter_escrow',
            'chain': chain,
            'payer': payer,
            'payee': payee,
            'arbiter': arbiter,
            'amount': str(amount_usd),
            'dryRun': True,
        },
    )
    r.raise_for_status()
    data = r.json()
    return EscrowPlan(
        chain=data['chain'],
        fee_usd=data['feeUsd'],
        steps=[step['name'] for step in data['steps']],
        expires_at=data['expiresAt'],
    )


@settlement_agent.tool
async def get_agreement(ctx: RunContext[Deps], agreement_id: str, chain: str = 'base') -> dict[str, Any]:
    """Get the status of an existing Timotheia agreement.

    Args:
        ctx: The context.
        agreement_id: The agreement id returned when the agreement was created.
        chain: Chain key the agreement lives on, e.g. 'base'.
    """
    r = await ctx.deps.client.get(
        f'{TIMOTHEIA_API}/api/v1/agreements/{agreement_id}',
        params={'chain': chain},
    )
    r.raise_for_status()
    return r.json()


async def main():
    async with AsyncClient() as client:
        logfire.instrument_httpx(client, capture_all=True)
        deps = Deps(client=client)
        result = await settlement_agent.run(
            'What settlement blocks are available? Then preview a $20 arbiter escrow on Base '
            'from payer 0x1111111111111111111111111111111111111111 to payee '
            '0x2222222222222222222222222222222222222222 with arbiter '
            '0x3333333333333333333333333333333333333333, and tell me the steps and fee. '
            'Do not sign or send anything.',
            deps=deps,
        )
        print('Response:', result.output)


if __name__ == '__main__':
    asyncio.run(main())
