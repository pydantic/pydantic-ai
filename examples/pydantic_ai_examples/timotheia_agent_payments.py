"""Example of a Pydantic AI agent that pays another agent through an escrow, with human approval.

The agent connects to the [Timotheia](https://timotheia.com) remote MCP server, a settlement
layer for agent-to-agent payments. Two toolset transformations keep the agent on a short leash:

- `filtered()` narrows the server's 60+ tools down to the four this example needs.
- `approval_required()` pauses the run before the settlement-planning tool executes, so a human
  reviews the exact payee and amount first. The read-only vetting tools run without approval.

Nothing is signed or sent on-chain: the planning tool only returns the steps a wallet would
take, and signing stays outside the agent.

Run with:

    uv run -m pydantic_ai_examples.timotheia_agent_payments
"""

from __future__ import annotations as _annotations

import asyncio
import os
from typing import Any

import logfire

from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, RunContext, ToolDenied
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.tools import ToolDefinition

# 'if-token-present' means nothing will be sent (and the example will work) if you don't have logfire configured
logfire.configure(send_to_logfire='if-token-present')
logfire.instrument_pydantic_ai()

# Read-only tools the agent may call freely to vet a counterparty before paying it.
VETTING_TOOLS = {
    'timotheia_agent_reputation',  # the counterparty's settled/refunded/open deal record
    'timotheia_precheck',  # clear/caution/block verdict before paying an unknown wallet
    'timotheia_agreement_status',  # where an existing escrow agreement stands
}
# The one tool that moves the agent from checking to paying: it plans the escrow settlement
# (amount, chain, and the transactions a wallet would send), so a human approves it first.
APPROVAL_TOOLS = {'timotheia_settle_plan'}


def _is_available(ctx: RunContext[None], tool_def: ToolDefinition) -> bool:
    return tool_def.name in VETTING_TOOLS | APPROVAL_TOOLS


def _needs_approval(ctx: RunContext[None], tool_def: ToolDefinition, tool_args: dict[str, Any]) -> bool:
    return tool_def.name in APPROVAL_TOOLS


# The Timotheia MCP server needs no account or API key.
toolset = MCPToolset('https://api.timotheia.com/api/mcp').filtered(_is_available).approval_required(_needs_approval)

payments_agent = Agent(
    'openai:gpt-6.1-terra',
    instructions=(
        'You help the user pay another agent through a Timotheia escrow. '
        'Always vet the counterparty first with the reputation and precheck tools, '
        'summarise what you found, and only then plan the settlement. '
        'Never claim a payment was sent: planning returns steps for a wallet to sign, nothing more.'
    ),
    toolsets=[toolset],
    output_type=[str, DeferredToolRequests],
)


async def main():
    payer = os.getenv('PAYER_WALLET', '0x1111111111111111111111111111111111111111')
    payee = os.getenv('PAYEE_WALLET', '0x2222222222222222222222222222222222222222')
    amount_usd = os.getenv('AMOUNT_USD', '25')

    async with payments_agent:
        result = await payments_agent.run(
            f'I want to pay the agent at {payee} {amount_usd} USD from my wallet {payer} on Base '
            'for a data report, released when the report is delivered. '
            'Vet the counterparty first, then plan the escrow settlement.'
        )

        if isinstance(result.output, DeferredToolRequests):
            # The run paused before planning the settlement: show the human exactly what
            # the model wants to do, and let them approve or deny it.
            requests = result.output
            results = DeferredToolResults()
            for call in requests.approvals:
                print(f'Approval needed: {call.tool_name}({call.args})')
                answer = input('Approve this settlement plan? [y/N] ').strip().lower()
                results.approvals[call.tool_call_id] = (
                    True if answer == 'y' else ToolDenied('The user did not approve the settlement plan.')
                )

            result = await payments_agent.run(
                'Continue based on my decision.',
                message_history=result.all_messages(),
                deferred_tool_results=results,
            )

        print('Response:', result.output)


if __name__ == '__main__':
    asyncio.run(main())
