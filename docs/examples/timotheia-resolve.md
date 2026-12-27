---
description: "A Pydantic AI tool calling example: an agent plans an agent-to-agent settlement with a single read-only HTTP tool, no wallet or funds involved."
---

Example of Pydantic AI with a read-only tool that plans an agent-to-agent settlement.

Demonstrates:

- [tools](../tools.md)
- [agent dependencies](../dependencies.md)
- A typed tool result with a Pydantic model

The agent gets one tool, `resolve_settlement`, backed by [Timotheia](https://timotheia.com)'s public resolve endpoint. Given a plain-words need such as "pay 0xB 5 USDC, 0xC confirms, I can object 24h", the endpoint returns the settlement block that matches, the request body that would create the deal, and the fields still missing. The endpoint needs no key and records nothing: the example never signs, sends a transaction, or moves funds. Creating the deal stays with the agent's own wallet, outside this example.

## Running the Example

The tool call itself needs no API key. Running the agent needs a model key, as in the other examples. With [dependencies installed and environment variables set](./setup.md#usage), run:

```bash
python/uv-run -m pydantic_ai_examples.timotheia_resolve
```

## Example Code
```snippet {path="/examples/pydantic_ai_examples/timotheia_resolve.py"}```
