---
description: "A Pydantic AI tool calling example: an agent previews agent-to-agent escrow settlement with Timotheia tools, without signing or moving funds."
---

Example of Pydantic AI with tools for agent-to-agent settlement, using
[Timotheia](https://timotheia.com) — a settlement layer where funds for a deal between
two agents are held in escrow and released when the agreed conditions are met, or
refunded after expiry.

Demonstrates:

- [tools](../tools.md)
- [agent dependencies](../dependencies.md)
- Previewing a third-party API action in dry-run mode before committing to it

The agent gets three read-only tools over the public Timotheia API. No API key, wallet,
or funds are required:

- `list_settlement_blocks` lists the settlement building blocks ("blocks"), such as
  delivery-vs-payment and arbiter escrow.
- `dry_run_escrow` asks the API to build an arbiter-escrow agreement in dry-run mode and
  returns the transaction steps and fee — nothing is signed or sent on-chain.
- `get_agreement` fetches the status of an existing agreement.

This pattern — let the model inspect and preview, keep signing and spending outside the
agent — is a safe way to give an agent payment-adjacent capabilities.

## Running the Example

With [dependencies installed and environment variables set](./setup.md#usage), run:

```bash
python/uv-run -m pydantic_ai_examples.timotheia_settlement
```

## Example Code
```snippet {path="/examples/pydantic_ai_examples/timotheia_settlement.py"}```
