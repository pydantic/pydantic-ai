---
description: "Hide, filter or modify the tools the model sees on each step of a Pydantic AI run with the PrepareTools and PrepareOutputTools capabilities."
---

# Prepare Tools

[`PrepareTools`][pydantic_ai.capabilities.PrepareTools] and [`PrepareOutputTools`][pydantic_ai.capabilities.PrepareOutputTools] wrap a [`ToolsPrepareFunc`][pydantic_ai.tools.ToolsPrepareFunc] as a [capability](overview.md), for filtering or modifying [tool definitions](../tools.md) per step. `PrepareTools` handles function tools; `PrepareOutputTools` handles [output tools][pydantic_ai.output.ToolOutput].

```python {title="prepare_tools_native.py"}
from pydantic_ai import Agent, RunContext, ToolDefinition
from pydantic_ai.capabilities import PrepareTools


async def hide_dangerous(ctx: RunContext, tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
    return [td for td in tool_defs if not td.name.startswith('delete_')]


agent = Agent('{{ openai:medium }}', capabilities=[PrepareTools(hide_dangerous)])


@agent.tool_plain
def delete_file(path: str) -> str:
    """Delete a file."""
    return f'deleted {path}'


@agent.tool_plain
def read_file(path: str) -> str:
    """Read a file."""
    return f'contents of {path}'


result = agent.run_sync('hello')
# The model only sees `read_file`, not `delete_file`
```

!!! tip "Prefer annotations over name-matching"
    The example above keys off the tool _name_ (`delete_`) for brevity, but names are a brittle signal: they
    vary by author, break on rename, and don't survive being pulled in from an MCP server. When a capability
    needs to reason about what a tool _does_ — read-only vs. mutating, destructive, open-world — read the
    tool's [behavior annotations](../tools.md#behavior-annotations) via
    [`ToolDefinition.annotations`][pydantic_ai.tools.ToolDefinition.annotations] instead. Tool authors declare
    these once, and tools from an MCP server carry whatever the server declares, so
    `td.annotations and td.annotations.read_only` is more robust and more portable than matching on names. Only
    rely on an MCP server's annotations if you trust that server.

For more complex tool preparation logic, see [Tool preparation](custom.md#tool-preparation) under lifecycle hooks.
