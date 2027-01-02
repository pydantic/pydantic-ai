---
description: "A Pydantic AI tool calling example: an agent checks the Timotheia settlement layer's public status endpoint with a live HTTP tool."
---

Example of Pydantic AI with a tool that does live HTTP I/O against a public, read-only status endpoint.

Demonstrates:

- [tools](../tools.md)
- [agent dependencies](../dependencies.md)

The agent checks the [Timotheia](https://timotheia.com) settlement layer — a non-custodial escrow layer for
agent-to-agent deals — through `GET https://api.timotheia.com/api/v1/status`, so it can report which chains
are live before planning a deal. No API key or wallet is needed; the optional `chain` argument focuses the
report on one chain.

## Running the Example

With [dependencies installed and environment variables set](./setup.md#usage), run:

```bash
python/uv-run -m pydantic_ai_examples.timotheia_status
```

## Example Code
```snippet {path="/examples/pydantic_ai_examples/timotheia_status.py"}```
