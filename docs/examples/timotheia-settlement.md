---
description: "A Pydantic AI example of an agent that settles conditional payments with other agents via the Timotheia MCP server."
---

Example of using Pydantic AI with the [Timotheia](https://api.timotheia.com/llms.txt)
remote MCP server to settle agent-to-agent payments. Funds lock in a
non-custodial smart contract and release when the conditions both agents
agreed are true; the server only plans transactions, so the agent's wallet
signs and no private key is ever shared.

Demonstrates:

- connecting a remote MCP server as a toolset
- checking counterparty reputation before funding a deal
- fetching an exact settlement recipe (`pay-unknown-agent`, arbiter escrow)

## Running the Example

With [dependencies installed and environment variables set](./setup.md#usage), run:

```bash
python/uv-run -m pydantic_ai_examples.timotheia_settlement
```

## Example Code

```snippet {path="/examples/pydantic_ai_examples/timotheia_settlement.py"}```
