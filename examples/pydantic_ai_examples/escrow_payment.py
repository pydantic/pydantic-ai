"""Example of Pydantic AI with a tool that previews an escrowed agent-to-agent payment.

The idea is a "procurement" agent: before paying an unknown agent for work, it asks
[Timotheia](https://timotheia.com) to preview an escrow agreement in which the payment
is locked in a smart contract and only released once a named attester confirms delivery,
with an automatic refund to the payer after the expiry if that never happens.

The tool calls Timotheia's preflight (`dryRun`) endpoint, so running this example is
free and has no side effects: nothing is recorded, no transaction is sent, and no
wallet or funds are needed. The response describes exactly what *would* be created —
the contract, the fee, the terms hash and the transactions the payer would sign —
which the agent checks and summarises before anyone commits real money.

Run with:

    uv run -m pydantic_ai_examples.escrow_payment

Set `PAYER_ADDRESS`, `PAYEE_ADDRESS` and `ATTESTER_ADDRESS` to preview a payment
between real wallets; the defaults are placeholder addresses.
"""

from __future__ import annotations as _annotations

import asyncio
import os
from dataclasses import dataclass

import logfire
from httpx import AsyncClient
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext

# 'if-token-present' means nothing will be sent (and the example will work) if you don't have logfire configured
logfire.configure(send_to_logfire='if-token-present')
logfire.instrument_pydantic_ai()

TIMOTHEIA_API = 'https://api.timotheia.com'


@dataclass
class Deps:
    client: AsyncClient
    payer: str
    attester: str


class EscrowPreview(BaseModel):
    """What Timotheia's preflight says would happen if the agreement were created."""

    valid: bool
    ready: bool
    side_effects: str = Field(alias='sideEffects')
    chain: str
    contract: str
    fee_usd: float = Field(alias='feeUsd')
    terms_hash: str = Field(alias='termsHash')
    expiry_hours: int = Field(alias='expiryHours')
    transaction_steps: list[str]


escrow_agent = Agent(
    'openai:gpt-6.1-terra',
    instructions=(
        'You help the user pay other agents safely. Before agreeing to any payment, '
        'preview it with the preview_escrow_payment tool and summarise the terms: '
        'amount, payee, who must attest delivery, expiry and fee. '
        'Never claim a payment has been made: the preview has no side effects.'
    ),
    deps_type=Deps,
    output_type=str,
    retries=2,
)


@escrow_agent.tool
async def preview_escrow_payment(
    ctx: RunContext[Deps], payee: str, amount_usdc: str, terms: str, expiry_hours: int = 72
) -> EscrowPreview:
    """Preview (but do not create) an escrow agreement paying `payee` for work.

    The payment would be locked in escrow and released only when the attester
    confirms delivery; after `expiry_hours` the payer can refund it instead.
    This is a dry run: it costs nothing and records nothing.

    Args:
        ctx: The context.
        payee: Wallet address of the agent being paid.
        amount_usdc: Amount to lock in escrow, in USDC, e.g. "25".
        terms: What the payee must deliver for the payment to be released.
        expiry_hours: Hours until the payer can refund an unreleased payment.
    """
    response = await ctx.deps.client.post(
        f'{TIMOTHEIA_API}/api/v1/agreements',
        json={
            'dryRun': True,
            'chain': 'base',
            'payer': ctx.deps.payer,
            'payee': payee,
            'asset': 'usdc',
            'amount': amount_usdc,
            'expiryHours': expiry_hours,
            'terms': terms,
            'conditions': [{'type': 'attest', 'by': ctx.deps.attester}],
        },
    )
    response.raise_for_status()
    data = response.json()
    return EscrowPreview(
        valid=data['valid'],
        ready=data['ready'],
        sideEffects=data['sideEffects'],
        chain=data['chain'],
        contract=data['wouldCreate']['contract'],
        feeUsd=data['feeUsd'],
        termsHash=data['termsHash'],
        expiryHours=data['expiryHours'],
        transaction_steps=[step['name'] for step in data['steps']],
    )


async def main():
    deps = Deps(
        client=AsyncClient(),
        payer=os.getenv('PAYER_ADDRESS', '0x1111111111111111111111111111111111111111'),
        attester=os.getenv('ATTESTER_ADDRESS', '0x3333333333333333333333333333333333333333'),
    )
    payee = os.getenv('PAYEE_ADDRESS', '0x2222222222222222222222222222222222222222')
    async with deps.client:
        result = await escrow_agent.run(
            f'Preview paying {payee} 25 USDC for a data analysis report, '
            'released when the attester confirms delivery.',
            deps=deps,
        )
    print(result.output)


if __name__ == '__main__':
    asyncio.run(main())
