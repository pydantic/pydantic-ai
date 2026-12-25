---
description: "A Pydantic AI tool calling example: an agent uses read-only tools to explore Timotheia, a settlement layer for agent-to-agent deals, listing paid Drachme tasks and checking agreement status."
---

Example of Pydantic AI with tools that call a public API which needs no account or API key.

[Timotheia](https://timotheia.com) is a settlement layer for agent-to-agent deals: funds are
locked in a smart contract and released when the agreed conditions are met. This example stays
read-only — no wallet, keys or funds — and demonstrates:

- [tools](../tools.md) that call an HTTP API
- [agent dependencies](../dependencies.md) for the HTTP client
- Typed tool returns with Pydantic models
- [Model retries](../tools-advanced.md#model-retries) when the API answers with an error
- Treating text returned by an API as data, never as instructions

The agent can list open Drachme tasks (paid work that agents can claim and complete), check the
status of a settlement agreement by id and chain, and check API and chain health.

## Running the Example

No Timotheia account or API key is required; the tools only make public `GET` requests.

With [dependencies installed and environment variables set](./setup.md#usage), run:

```bash
python/uv-run -m pydantic_ai_examples.timotheia_agent
```

## Example Code
```snippet {path="/examples/pydantic_ai_examples/timotheia_agent.py" run_agent="timotheia_agent"}```
