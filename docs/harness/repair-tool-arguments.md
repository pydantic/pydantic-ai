---
title: Repair Tool Arguments
description: "Fix malformed JSON tool call arguments from the model, such as trailing commas, single quotes, or truncated JSON, before Pydantic AI validates them."
---

# Repair Tool Arguments

Repair malformed JSON tool arguments when a model produces trailing commas, single-quoted keys,
or incomplete JSON, and decode objects and arrays a model sent as strings of JSON. Use this capability on its own or through [Coder](coder.md), which includes it.

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

```mermaid
flowchart TB
    accTitle: Repair Tool Arguments: fix malformed JSON before validation
    accDescr: The model makes a tool call with JSON args. The RepairToolArguments capability runs in before_tool_validate, where json-repair fixes syntax, so the args are repaired if malformed and unchanged if valid. The args are then validated against the schema and reach your tool, and the tool result goes back to the model with the next request.
    model(["model"])
    repair["RepairToolArguments()<br/>before_tool_validate<br/>json-repair fixes syntax"]:::capability
    validate["validate args<br/>against the schema"]
    tool["your tool"]
    model -->|"tool call, JSON args"| repair
    repair -->|"repaired if malformed,<br/>unchanged if valid"| validate
    validate --> tool
    tool -->|"tool result, next request"| model
    classDef capability stroke:#E520E9,stroke-width:2px
```

## Usage

Install the `repair-tool-arguments` extra, which includes `json-repair`; without it, importing `RepairToolArguments` raises an `ImportError` naming the extra. `Coder` includes `RepairToolArguments`, so its `coder` extra installs `json-repair` too. This example uses a local test model.

```bash
pip/uv-add "pydantic-ai-harness[repair-tool-arguments]"
```

```python
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.repair_tool_arguments import RepairToolArguments

agent = Agent(TestModel(), capabilities=[RepairToolArguments()])

@agent.tool_plain
async def greet(name: str) -> str:
    return f'Hello, {name}!'

result = agent.run_sync('Greet someone')
print(result.output)
```

## Validation and safety

`RepairToolArguments` uses `json-repair` in `before_tool_validate`, before normal Pydantic AI tool
schema validation. It applies to all tools on the agent, including tools supplied by other capabilities.
Valid arguments pass through unchanged. Missing fields and invalid
field types still follow normal validation and retry behavior. If the repair parser raises `ValueError`
or `RecursionError`, the original arguments go through normal validation.

Some models and hosts send an object or array argument as a string of JSON, such as
`{"group": "{\"name\": \"x\"}"}` for a `group` parameter typed as a model. The JSON is valid, so it
reaches validation, which fails with "Input should be a valid dictionary" and often repeats on every
retry. `RepairToolArguments` also decodes these, with no option: it walks the tool's parameter schema,
and where a field's schema says `object` or `array` and the value is a string holding JSON of that
kind, it uses the decoded value. Nested fields are decoded the same way through `properties`, `items`
and local `$ref`s, one level per schema node. It decodes only once the arguments as sent have failed
validation, and keeps the decoded arguments only if they then pass, so a call that validates is never
changed. A tool that takes the string, like an MCP or frontend tool that doesn't check its schema, gets
it as before. Fields typed `string`, untyped fields, a string that is not JSON of the expected kind, and
`anyOf`/`oneOf` unions where any branch could take a string are left to normal validation. A union is decoded only when no branch takes a string and exactly one
branch is an object or array, such as an optional model.

Repair is heuristic: malformed input can be ambiguous, and inferred strings may differ from the model's
intent. The capability does not supply a schema to the repair library or bypass tool validation,
approval, or execution checks. It has no configuration options.

## Message history

A repair is written back to the tool call in the message history, so the requests that follow replay
the arguments that ran instead of the malformed JSON a provider may reject. The model's original
arguments are kept in the call's `provider_details['original_args']`. The call's provider item ID
moves to `provider_details['original_id']`: OpenAI Responses replays its own stored copy of a call
that keeps that ID, so the repaired arguments would otherwise never reach the model.

## Telemetry

Each repair, of either kind, emits a `repair_tool_arguments` span through `ctx.tracer`. Arguments that need no repair do not
emit this span. The span contains no arguments or tool contents, including when
`trace_include_content` is enabled. Core still emits its normal tool spans.

See the [source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/repair_tool_arguments/).

## API reference

::: pydantic_ai_harness.repair_tool_arguments.RepairToolArguments
