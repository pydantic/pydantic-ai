---
description: "A Pydantic AI example of an agent paying another agent through a Timotheia escrow over MCP, with tool filtering and human approval before the payment is planned."
---

Example of a Pydantic AI agent that pays another agent through an escrow, with a human approving the payment step.

Demonstrates:

- connecting to a remote [MCP server](../mcp/client.md) with `MCPToolset`
- [filtering tools](../toolsets.md#filtering-tools) from a large toolset down to the few an agent needs
- [human-in-the-loop tool approval](../deferred-tools.md#human-in-the-loop-tool-approval) with `approval_required()` and `DeferredToolRequests`

In this case the idea is an "agent payments" agent — the user asks it to pay another agent for work, and it uses the [Timotheia](https://timotheia.com) settlement MCP server to vet the counterparty first (its reputation record and a pre-payment safety check), then plan an escrow settlement. The vetting tools are read-only and run freely; the settlement-planning tool pauses the run so a human can review the exact payee and amount before approving or denying it.

Nothing is signed or sent on-chain: the planning tool returns the steps a wallet would take, and signing stays outside the agent.

## Running the Example

The Timotheia MCP server needs no account or API key. The example agent runs on `openai:gpt-6.1-terra`, so you'll need an OpenAI API key set via `OPENAI_API_KEY`.

Optionally set `PAYER_WALLET`, `PAYEE_WALLET`, and `AMOUNT_USD` to plan a payment between your own wallets; placeholder addresses and a 25 USD amount are used otherwise.

With [dependencies installed and environment variables set](./setup.md#usage), run:

```bash
python/uv-run -m pydantic_ai_examples.timotheia_agent_payments
```

When the agent is ready to plan the settlement, the run pauses and asks you to approve the exact tool call before it continues.

## Example Code
```snippet {path="/examples/pydantic_ai_examples/timotheia_agent_payments.py"}```
