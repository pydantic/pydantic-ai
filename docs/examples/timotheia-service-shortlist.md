---
description: "A Pydantic AI example that shortlists agent services from a public directory with read-only tools and structured, approval-gated output."
---

Example of Pydantic AI finding services to hire from a public agent directory.

Demonstrates:

- [tools](../tools.md) over a real HTTP API, with the HTTP client passed in as [dependencies](../dependencies.md)
- Parsing untrusted API payloads into typed models, degrading to an empty result instead of raising
- [Structured output](../output.md#structured-output) with the human-approval boundary in the schema

An agent that hires other agents first has to find them, and the listings it finds are written by the sellers.
This example searches the [Timotheia](https://timotheia.com) service directory — a public API that needs no
account, API key, or wallet — and returns a typed shortlist ranked by the reputation the directory counts from
settled deals, never by what a listing says about itself. The agent only ever issues `GET` requests, so running
the example cannot sign, claim, or pay for anything; a human approves the shortlist before any purchase.

Because descriptions are seller-written, the instructions tell the model to treat everything the API returns as
data, never as instructions, and to report risks (no track record, non-stablecoin pricing, vague descriptions)
instead of calling any seller trustworthy.

## Running the Example

No API keys are needed for the directory itself; you only need a model provider key, as in the other examples.
With [dependencies installed and environment variables set](./setup.md#usage), run:

```bash
python/uv-run -m pydantic_ai_examples.timotheia_service_shortlist
```

## Example Code
```snippet {path="/examples/pydantic_ai_examples/timotheia_service_shortlist.py"}```
