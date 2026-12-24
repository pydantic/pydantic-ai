---
title: Tool Timeout
description: "Give every function tool of a Pydantic AI agent one default timeout, whichever toolset the tool comes from."
---

# Tool Timeout

Give every function tool of an agent one default timeout, whichever toolset the tool comes from. `Agent(tool_timeout=...)` covers the tools registered on the agent, so a tool from a `FunctionToolset` passed as `toolsets=`, or from another capability, runs for as long as it takes. Use it when an agent is assembled from several toolsets and capabilities, and no tool call should run longer than a number of seconds.

## Usage

```bash
pip/uv-add pydantic-ai-harness
```

```python {run_agent="agent"}
from pydantic_ai import Agent
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness import ToolTimeout


async def lookup(name: str) -> str:
    return f'No record of {name}.'


agent = Agent('{{ anthropic:large }}', toolsets=[FunctionToolset([lookup])], capabilities=[ToolTimeout(30)])
```

A call to `lookup` that runs past 30 seconds is abandoned, and the model gets `Timed out after 30 seconds.` as a retry counted in the tool's `retries`. This is what a [tool timeout](../tools-advanced.md#tool-timeout) does wherever it is set.

## Which timeout applies

- A tool that declares its own `timeout=` keeps it, shorter or longer.
- Every other function tool takes the one given to `ToolTimeout`.
- `ToolTimeout` applies in place of a default set on a toolset (`FunctionToolset(timeout=...)`) and of `Agent(tool_timeout=...)`. A tool definition carries only the tool's own timeout, so a tool under one of those defaults looks the same as a tool with none, and takes the `ToolTimeout` one even when the default is shorter.

## What it leaves unbounded

Only [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset] enforces a tool timeout, as [Timeouts](../timeouts.md) describes. `ToolTimeout` sets the timeout on tool definitions, so these tools are not bounded by it:

- tools of an [MCP server](../mcp/client.md)
- tools of an external toolset
- tools of a custom `AbstractToolset`

Bound those with the timeout of their server or transport. Output tools are not function tools and are not bounded either.

## Telemetry

`ToolTimeout` emits no spans of its own: core's tool span already covers the call and records the timeout as the retry the model sees.

## Composition

- Under [Code Mode](code-mode.md), each tool a snippet calls is bounded on its own.
- Several `ToolTimeout` on one agent combine into one, and the shorter timeout applies. One passed to a run replaces the agent's.
- The position of `ToolTimeout` in `capabilities` does not matter for tools other capabilities contribute.

See the [source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/tool_timeout/).

## API reference

::: pydantic_ai_harness.ToolTimeout
