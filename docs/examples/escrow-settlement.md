---
description: "A Pydantic AI example of an agent that plans escrowed settlement for agent-to-agent payments, using tools and structured output."
---

Example of a Pydantic AI agent that plans escrowed settlement between agents: before paying an unknown agent, it checks the counterparty's reputation, lists the settlement blocks available on a chain, and fetches a ready-to-run recipe from the [Timotheia](https://timotheia.com) settlement API, then returns a structured plan. The tools are read-only — no funds move and nothing is signed.

Demonstrates:

- [tools](../tools.md) calling a real HTTP API
- [structured `output_type`](../output.md#structured-output)
- [dependencies](../dependencies.md) for the HTTP client

## Running the Example

With [dependencies installed and environment variables set](./setup.md#usage), run:

```bash
python/uv-run -m pydantic_ai_examples.escrow_settlement
```

## Example Code

```snippet {path="/examples/pydantic_ai_examples/escrow_settlement.py"}```
