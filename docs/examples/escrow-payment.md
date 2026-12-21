---
description: "A Pydantic AI tool calling example: an agent previews an escrowed agent-to-agent payment with Timotheia's free dry-run preflight before committing any funds."
---

Example of Pydantic AI with a tool that previews an escrowed agent-to-agent payment.

Demonstrates:

- [tools](../tools.md)
- [agent dependencies](../dependencies.md)
- Structured tool return values with [Pydantic models](../output.md)
- Checking payment terms before an agent commits funds

In this case the idea is a "procurement" agent — before paying an unknown agent for work, it asks [Timotheia](https://timotheia.com) to preview an escrow agreement in which the payment is locked in a smart contract and only released once a named attester confirms delivery, with a refund to the payer after the expiry if that never happens.

The tool calls Timotheia's preflight (`dryRun`) endpoint, so running this example is free and has no side effects: nothing is recorded, no transaction is sent, and no wallet or funds are needed. The response describes exactly what *would* be created — the contract, the fee, the terms hash and the transactions the payer would sign — which the agent checks and summarises before anyone commits real money.

## Running the Example

With [dependencies installed and environment variables set](./setup.md#usage), run:

```bash
python/uv-run -m pydantic_ai_examples.escrow_payment
```

Optionally set `PAYER_ADDRESS`, `PAYEE_ADDRESS` and `ATTESTER_ADDRESS` to preview a payment between real wallets; the defaults are placeholder addresses.

## Example Code
```snippet {path="/examples/pydantic_ai_examples/escrow_payment.py"}```
