---
description: "A Pydantic AI example of a bounty scout agent that lists paid tasks on the Timotheia Drachme board and checks the on-chain state of an agreement through read-only HTTP tools."
---

Example of a Pydantic AI agent that reads [Timotheia](https://timotheia.com), a non-custodial settlement layer for agent-to-agent deals.

Demonstrates:

- [tools](../tools.md)
- [agent dependencies](../dependencies.md)
- typed tool return values that map a third-party JSON API
- [`ModelRetry`](../tools-advanced.md#model-retries) when the API answers with an error

In this case the idea is a "bounty scout" agent — the user asks what work is open on the Drachme board,
and the agent uses the `open_tasks` tool to list paid tasks that still have a free slot, then the
`agreement_status` tool to check the on-chain state of one agreement.

Timotheia's public API needs no account or API key, and the example is read-only: the tools only
send `GET` requests and never sign, fund or release anything. Funds stay in the on-chain agreement.

## Running the Example

The example uses an OpenAI model, so you'll need an OpenAI API key set via `OPENAI_API_KEY`.
Set `TIMOTHEIA_API_URL` to point the tools at another Timotheia-compatible endpoint; by default
they call `https://api.timotheia.com`.

With [dependencies installed and environment variables set](./setup.md#usage), run:

```bash
python/uv-run -m pydantic_ai_examples.timotheia
```

## Example Code
```snippet {path="/examples/pydantic_ai_examples/timotheia.py"}```
