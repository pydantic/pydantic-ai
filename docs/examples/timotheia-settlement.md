---
description: "A Pydantic AI tool calling example: an agent plans a Timotheia settlement, checks the spend policy, and reads the counterparty's reputation before anything is signed."
---

Example of Pydantic AI with tools that plan and verify a deal before anything is signed.

[Timotheia](https://timotheia.com) is a settlement layer for agent-to-agent deals: funds are
locked in a smart contract and released when the agreed conditions are met. This example stays
planning-only — no wallet, keys or funds — and demonstrates:

- [tools](../tools.md) that call an HTTP API
- [agent dependencies](../dependencies.md) for the HTTP client
- Typed tool returns with a Pydantic model
- Treating text returned by an API as data, never as instructions
- Checking a spend policy and a counterparty's reputation before signing

The agent plans the settlement, checks whether the spend policy allows the request, and reads
the counterparty's settlement-backed reputation record, then summarises whether it is safe to
proceed and what would block it.

!!! note
    The plan is advisory: it describes the steps and risks, but it does not enforce the spend
    policy — always run the policy check before signing, and treat a denial as a blocker.

The [Timotheia Agent example](./timotheia-agent.md) covers the other side of the same API:
listing open Drachme tasks and checking agreement status. This example covers the deal itself:
planning it and verifying it before signing.

## Running the Example

No Timotheia account or API key is required; the tools only make public planning and
verification requests.

With [dependencies installed and environment variables set](./setup.md#usage), run:

```bash
python/uv-run -m pydantic_ai_examples.timotheia_settlement
```

## Example Code
```snippet {path="/examples/pydantic_ai_examples/timotheia_settlement.py" run_agent="timotheia_settle_agent"}```
